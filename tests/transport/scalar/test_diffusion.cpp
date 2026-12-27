#include <harness/runner.hpp>
#include <transport/mesh_fixture.hpp>

#include <krona/transport/scalar/diffusion/operator.hpp>
#include <krona/transport/assembly/adapter.hpp>
#include <krona/transport/balance/source.hpp>
#include <krona/mpi/collectives.hpp>
#include <krona/linalg/csr_matrix.hpp>
#include <krona/linalg/face_assembly.hpp>
#include <krona/linalg/runtime.hpp>
#include <krona/linalg/solver.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/halo/exchange.hpp>
#include <krona/linalg/bsr_matrix.hpp>
#include <krona/numerics/gradient/gradient_operator.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <string_view>

namespace {
using namespace krona;
namespace ts = transport::scalar;
namespace td = transport::scalar::diffusion;
namespace bc = boundary::scalar;
using Exec = execution::ExecutionSpace;
using Real = ComputeReal;
using Space = typename Exec::memory_space;
using krona::test::check;

using test::transport_mesh::Fixture;
using test::transport_mesh::bar;
using test::transport_mesh::skew_grid;
 
/// @brief Owns shared mesh/auxiliary allocations, diffusion geometry and native assembly maps.
struct Attached {
    mesh::device::MeshStorage<Exec> mesh;
    mesh::device::AuxConnectivityStorage<Exec> connectivity;
    mesh::device::AuxGeometryStorage<Exec> geometry;
    td::DiffusionPlan<Exec, Real> plan;
    linalg::FaceAssemblyPlan<Exec> assembly;
    Attached(const Fixture& f, mpi::CommView comm, Exec exec, td::DiffusionOptions options = {})
        : mesh(f.host, {}, exec), connectivity(f.connectivity, exec), geometry(f.geometry, exec),
          plan(mesh.view(), connectivity.view(), geometry.view(), comm, exec, options), assembly(f.host, comm, exec) {}
};

/// @brief Supplies a configurable affine value/normal-gradient boundary relation.
struct Robin {
    Real a = 1, b = 1, value = 0;
    KOKKOS_INLINE_FUNCTION bc::Relation<Real> operator()(const boundary::FaceContext<Real>& c, Real increment = 0) const {
        const Real denominator = b+a*c.distance;
        return {b/denominator, (c.distance*value+b*increment)/denominator,
                -a/denominator, (value-a*increment)/denominator};
    }
};

/// @brief Produces a deliberately invalid owner-gradient relation for system validation.
struct NegativeRelation {
    KOKKOS_INLINE_FUNCTION bc::Relation<Real> operator()(const boundary::FaceContext<Real>&, Real = 0) const
    { return {1, 0, 1, 0}; }
};
using Boundary = bc::Manager<Exec, Real, Robin, NegativeRelation>;

/// @brief Creates solver settings with an optional zero iteration budget for nonpublication checks.
linalg::SolverOptions settings(bool no_iterations = false) {
    linalg::SolverOptions o;
    o.method = "FGMRES"; o.relative_tolerance = 1e-10;
    o.preconditioner = "RELAXATION";
    if (no_iterations) o.maximum_iterations = 0;
    return o;
}

#include "diffusion/solve.hpp"

/// @brief Completes an independent host snapshot of the full multi-component field.
template<class Storage, class Layout>
auto snapshot(const fields::FieldStorage<Storage, 3, Exec, Layout>& field, Exec exec) {
    auto result = field.create_host_buffer(); Kokkos::deep_copy(exec, result, field.view().kokkos_view()); exec.fence("test snapshot"); return result;
}

/// @brief Solves a known linear diffusion problem and checks publication, halo and boundary values.
template<class Storage = double, class Layout = Kokkos::LayoutLeft, class Prec = double, class Scalar = double>
void linear_case(const Exec& exec, int kind = 0, bool duplicate = false, bool empty_last = false, bool all_empty = false)
{
    const auto comm = mpi::CommView::world();
    const auto f = bar(comm, duplicate, empty_last, all_empty);
    Attached a(f, comm, exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);
    boundary.set(0, bc::FixedValue<Real>{1});
    const Real total = static_cast<Real>(f.total);
    if (kind == 1) boundary.set(1, bc::NormalGradient<Real>{2});
    else if (kind == 2) boundary.set(1, bc::FixedFlux<Real>{-4});
    else if (kind == 3) boundary.set(1, Robin{1, 1, Real{3}+Real{2}*total});
    else boundary.set(1, bc::FixedValue<Real>{Real{1}+Real{2}*total});
    fields::FieldStorage<Storage, 3, Exec, Layout> field("test/temperature", boundary.required_field_size(), fields::FieldLocation::Custom, exec);
    field.fill_async(exec, Storage{-77});
    auto options = settings();
    if constexpr (std::is_same_v<Scalar, float>) options.relative_tolerance = 1e-5;
    const auto law = transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{2}};
    boundary.finalize();
    const auto result = solve_field<Scalar, Prec>(a, field.view().component(1), boundary, options, law);
    check(result.converged, "linear bar did not converge");
    auto h = snapshot(field, exec);

    // Verify only the selected owned component changed before halo and boundary publication.
    const double tolerance = (std::is_same_v<Scalar, float> || std::is_same_v<Real, float>) ? 2e-4
                           : (std::is_same_v<Storage, float> ? 2e-5 : 1e-8);
    for (std::size_t i = 0; i < field.size(); ++i) {
        test::near(static_cast<double>(h(i, 0)), -77.0, 0.0, "another component was overwritten");
        test::near(static_cast<double>(h(i, 2)), -77.0, 0.0, "another component was overwritten");
        if (i < static_cast<std::size_t>(f.host.n_own))
            test::near(static_cast<double>(h(i, 1)), 1+2*static_cast<double>(f.host.cell_centroid_x[i]), tolerance, "owned linear solution is incorrect");
        else test::near(static_cast<double>(h(i, 1)), -77.0, 0.0, "solution publication wrote a ghost/boundary slot");
    }

    // Solving publishes owned values; ghost and physical-boundary publication are explicit later stages.
    halo::Exchange<Storage, Exec> exchange(a.mesh.view(), a.mesh.halo_plan(), comm, 17, exec);
    exchange.add_component(field.view().component(1)); exchange.prepare(); exchange.exchange();
    krona::boundary::scalar::Status<Exec> boundary_status_0(exec);
    boundary_status_0.begin_async();
    boundary.apply_component_async(field.view().component(1), boundary_status_0, law); boundary.execution_space().fence("test BC complete");
    boundary_status_0.check();
    h = snapshot(field, exec);
    for (std::size_t i = 0; i < static_cast<std::size_t>(f.host.n_cells); ++i)
        test::near(static_cast<double>(h(i, 1)), 1+2*static_cast<double>(f.host.cell_centroid_x[i]), tolerance, "halo publication is incorrect");
    for (LocalIndex face = f.host.n_inner_faces; face < f.host.n_faces; ++face) {
        const auto index = static_cast<std::size_t>(f.host.n_cells+face-f.host.n_inner_faces);
        test::near(static_cast<double>(h(index, 1)), 1+2*static_cast<double>(f.host.face_centroid_x[static_cast<std::size_t>(face)]), tolerance, "boundary publication is incorrect");
    }
    const auto balance = td::DiffusionOperator(a.plan).balance(field.view().component(1), boundary, law);
    test::near(balance.defect, 0.0, tolerance*10, "linear bar violates global balance");
}

/// @brief Checks volume-integrated sources and the analytic discrete boundary stencil.
void source_case(const Exec& exec) {
    const auto comm = mpi::CommView::world(); auto f = bar(comm);

    // Cross-section two checks both volume integration and face-area scaling.
    for (auto& volume : f.host.cell_volume) volume *= 2;
    for (auto& area : f.host.face_area) area *= 2;
    for (auto& metric : f.geometry.face_area_over_normal_dist) metric *= 2;
    Attached a(f, comm, exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout); boundary.set(0, bc::FixedValue<Real>{0}); boundary.set(1, bc::FixedValue<Real>{0});
    fields::FieldStorage<double, 3, Exec> field("source", boundary.required_field_size(), fields::FieldLocation::Custom, exec); field.fill_async(exec, 0);
    const auto law = transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{2}};
    Kokkos::View<Real*, Space> source("source density", static_cast<std::size_t>(f.host.n_own)); Kokkos::deep_copy(exec, source, Real{3});
    const transport::balance::CellSource provider{source};
    boundary.finalize();
    check(solve_field(a, field.view().component(0), boundary, settings(), law, provider).converged, "source solve failed");
    const auto h = snapshot(field, exec);
    const double sol_tol = std::is_same_v<Real, float> ? 2e-4 : 1e-8;
    const double src_tol = std::is_same_v<Real, float> ? 2e-4 : 1e-10;
    const double bal_tol = std::is_same_v<Real, float> ? 2e-3 : 1e-7;
    for (LocalIndex i = 0; i < f.host.n_own; ++i) {
        const double x = static_cast<double>(f.host.cell_centroid_x[static_cast<std::size_t>(i)]);

        // Exact discrete TPFA solution: the half-cell boundary stencil adds this 1/4 term.
        test::near(h(static_cast<std::size_t>(i), 0), 0.75*(x*(f.total-x)+0.25), sol_tol, "wrong integrated source or boundary stencil");
    }
    const auto balance = td::DiffusionOperator(a.plan).balance(field.view().component(0), boundary, law, provider);
    test::near(balance.source_integral, 6.0*f.total, src_tol, "source density was not volume integrated");
    test::near(balance.defect, 0.0, bal_tol, "source/boundary flux signs disagree");
}

/// @brief Checks harmonic distance-weighted coefficients against series resistance and global balance.
void variable_case(const Exec& exec) {
    const auto comm = mpi::CommView::world(); auto f = bar(comm);

    // Unequal cell widths exercise distance-weighted interpolation, including MPI-cut orientation.
    const auto width = [](int gid) { return gid%2 == 0 ? 1.0 : 2.0; };
    const auto position = [](int gid) { return static_cast<double>(gid+gid/2); };
    std::vector<int> gids;
    for (const auto x : f.host.cell_centroid_x) gids.push_back(static_cast<int>(x-GeometryReal{0.5}));
    for (std::size_t i = 0; i < gids.size(); ++i) {
        f.host.cell_centroid_x[i] = static_cast<GeometryReal>(position(gids[i])+width(gids[i])/2);
        f.host.cell_volume[i] = static_cast<GeometryReal>(width(gids[i]));
    }
    for (std::size_t face = 0; face < f.host.face_owner.size(); ++face) {
        const auto ordinal = static_cast<int>(f.host.face_centroid_x[face]);
        f.host.face_centroid_x[face] = static_cast<GeometryReal>(position(ordinal));
        const auto owner = static_cast<std::size_t>(f.host.face_owner[face]);
        const auto neighbour = f.host.face_neigh[face];
        const double d = neighbour < 0 ? width(gids[owner])/2 : (width(gids[owner])+width(gids[static_cast<std::size_t>(neighbour)]))/2;
        f.geometry.face_normal_dist[face] = static_cast<GeometryReal>(d);
        f.geometry.face_area_over_normal_dist[face] = static_cast<GeometryReal>(1/d);
        f.geometry.face_interp_weight[face] = neighbour < 0 ? 0 : static_cast<GeometryReal>(width(gids[static_cast<std::size_t>(neighbour)])/(2*d));
    }
    Attached a(f, comm, exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout); boundary.set(0, bc::FixedValue<Real>{0}); boundary.set(1, bc::FixedValue<Real>{1});
    fields::FieldStorage<double, 3, Exec> field("variable", boundary.required_field_size(), fields::FieldLocation::Custom, exec); field.fill_async(exec, 0);
    Kokkos::View<Real*, Space> coefficient("cell D", static_cast<std::size_t>(f.host.n_cells));
    auto hD = Kokkos::create_mirror(coefficient);
    for (std::size_t i = 0; i < hD.extent(0); ++i) {
        hD(i) = gids[i]%2 == 0 ? Real{1} : Real{4};
    }
    Kokkos::deep_copy(exec, coefficient, hD);
    const auto law = transport::IsotropicDiffusion{transport::InterpolatedCellCoefficient{coefficient}};
    boundary.finalize();
    check(solve_field(a, field.view().component(0), boundary, settings(), law).converged, "variable coefficient solve failed");
    double resistance = 0; for (int i = 0; i < f.total; ++i) resistance += width(i)*(i%2 == 0 ? 1.0 : 0.25);
    const auto h = snapshot(field, exec);
    const double var_tol = std::is_same_v<Real, float> ? 2e-4 : 1e-9;
    const double var_bal_tol = std::is_same_v<Real, float> ? 2e-4 : 1e-8;
    for (LocalIndex i = 0; i < f.host.n_own; ++i) {
        const int gid = f.first+i; double prefix = 0; for (int j = 0; j < gid; ++j) prefix += width(j)*(j%2 == 0 ? 1.0 : 0.25);
        const double expected = (prefix+0.5*width(gid)*(gid%2 == 0 ? 1.0 : 0.25))/resistance;
        test::near(h(static_cast<std::size_t>(i), 0), expected, var_tol, "harmonic cell coefficient violates series resistance");
    }
    test::near(td::DiffusionOperator(a.plan).balance(field.view().component(0), boundary, law).defect, 0.0, var_bal_tol, "variable coefficient violates balance across MPI cuts");

    // Explicit arithmetic interpolation is a distinct, supported numerical policy.
    const auto arithmetic = transport::IsotropicDiffusion{transport::InterpolatedCellCoefficient<decltype(coefficient), transport::ArithmeticCoefficient>{coefficient}};
    check(solve_field(a, field.view().component(0), boundary, settings(), arithmetic).converged, "arithmetic coefficient solve failed");
    test::near(td::DiffusionOperator(a.plan).balance(field.view().component(0), boundary, arithmetic).defect, 0.0, var_bal_tol, "arithmetic coefficient is not conservative");
}

/// @brief Checks two scalar equations share topology while retaining separate fields and revisions.
void shared_case(const Exec& exec) {
    const auto comm = mpi::CommView::world(); const auto f = bar(comm); Attached a(f, comm, exec);
    krona::boundary::BoundaryLayout<Exec, Real> shared_layout(f.host, a.mesh.view(), exec);
    Boundary left(shared_layout), right(shared_layout);
    left.set(0, bc::FixedValue<Real>{1}); left.set(1, bc::FixedValue<Real>{1+2*static_cast<Real>(f.total)});
    right.set(0, bc::FixedValue<Real>{3}); right.set(1, bc::FixedValue<Real>{3-static_cast<Real>(f.total)/2});
    fields::FieldStorage<double, 3, Exec, Kokkos::LayoutRight> field("two scalars", left.required_field_size(), fields::FieldLocation::Custom, exec); field.fill_async(exec, -77);
    const auto first_assembly = a.assembly, second_assembly = a.assembly;
    linalg::CsrMatrix<SolverReal, Exec> first(first_assembly.pattern()), second(second_assembly.pattern());
    linalg::Vector<SolverReal, Exec> first_rhs(first.distribution()), first_x(first.distribution()),
        second_rhs(second.distribution()), second_x(second.distribution());
    linalg::Solver<decltype(first)> first_linear(first, settings()), second_linear(second, settings());
    check(first.pattern().native().getRawPtr() == second.pattern().native().getRawPtr(), "shared plan duplicated the graph");
    check(first_assembly.entry_map().owner_entries.data() == second_assembly.entry_map().owner_entries.data(), "shared plan duplicated entry maps");
    const td::DiffusionOperator first_operation(a.plan), second_operation(a.plan);
    check(first_operation.plan().geometry_view().face_normal_dist.data() == second_operation.plan().geometry_view().face_normal_dist.data(), "shared geometry was copied");
    const auto law = transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{2}};
    left.finalize();
    right.finalize();
    assemble_equation(a, first, first_rhs, left, law);
    assemble_equation(a, second, second_rhs, right, law);
    const auto first_result = solve_and_publish(first_linear, first_rhs, first_x, field.view().component(0), exec);
    const auto second_result = solve_and_publish(second_linear, second_rhs, second_x, field.view().component(1), exec);
    check(first_result.converged && second_result.converged, "shared scalar solve failed");
    halo::Exchange<double, Exec> exchange(a.mesh.view(), a.mesh.halo_plan(), comm, 19, exec);
    exchange.add_component(field.view().component(0)); exchange.add_component(field.view().component(1)); exchange.prepare(); exchange.exchange();
    krona::boundary::scalar::Status<Exec> boundary_status_1(exec);
    boundary_status_1.begin_async();
    krona::boundary::scalar::Status<Exec> boundary_status_2(exec);
    boundary_status_2.begin_async();
    left.apply_component_async(field.view().component(0), boundary_status_1, law); right.apply_component_async(field.view().component(1), boundary_status_2, law); exec.fence("two scalars published");
    boundary_status_1.check();
    boundary_status_2.check();
    const auto h = snapshot(field, exec);
    const double shared_tol = (std::is_same_v<Real, float> || std::is_same_v<SolverReal, float>) ? 2e-4 : 1e-8;
    for (LocalIndex i = 0; i < f.host.n_cells; ++i) {
        const auto j = static_cast<std::size_t>(i); const double x = static_cast<double>(f.host.cell_centroid_x[j]);
        test::near(h(j, 0), 1+2*x, shared_tol, "first scalar publication failed");
        test::near(h(j, 1), 3-0.5*x, shared_tol, "second scalar publication failed");
        test::near(h(j, 2), -77.0, 0.0, "group exchange touched another component");
    }

    // A coefficient revision refreshes only the first equation, preserving the shared topology.
    const auto revision = first.revision();
    assemble_equation(a, first, first_rhs, left, transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{5}});
    check(solve_and_publish(first_linear, first_rhs, first_x, field.view().component(0), exec).converged, "coefficient reassembly failed");
    check(first.revision() > revision, "reassembly did not update matrix revision");
}

/// @brief Adds a reference contribution to a scalar entry or one dense block component.
template<class Values>
KOKKOS_INLINE_FUNCTION void add_coefficient(Values values, std::size_t entry, int equation, int variable,
                                           typename Values::non_const_value_type value)
{
    if constexpr (Values::rank == 3) values(entry, equation, variable) += value;
    else values(entry) += value;
}

/// @brief Checks CSR/BSR entry maps against independently evaluated local matrix products.
template<class Matrix>
void assembly_product(Matrix& matrix, const Fixture& f, mesh::device::MeshView<Space> mesh,
    mesh::device::AuxConnectivityView<Space> connectivity, linalg::FaceAssemblyMap<Space> entries, const Exec& exec)
{
    using Scalar = typename Matrix::scalar_type;
    const int width = matrix.block_size();
    const auto values = [&] {
        if constexpr (Matrix::block_storage) return matrix.overwrite_blocks(exec);
        else return matrix.overwrite_values(exec);
    }();
    Kokkos::deep_copy(exec, values, Scalar{0});
    const auto offsets = connectivity.cell_faces_offsets;
    const auto faces = connectivity.cell_faces;
    const auto owners = mesh.connectivity.face_owner;
    const auto inner = mesh.sizes.n_inner_faces;
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    Kokkos::parallel_for("test/shared_face_assembly", Policy(exec, 0, mesh.sizes.n_own), KOKKOS_LAMBDA(LocalIndex cell) {
        const auto i = static_cast<std::size_t>(cell);
        for (int equation = 0; equation < width; ++equation) {
            add_coefficient(values, entries.diagonal(i), equation, equation, Scalar{2});
            for (auto k = offsets(i); k < offsets(i+1); ++k) {
                const auto face = faces(k);
                if (face >= inner) continue;
                const auto face_index = static_cast<std::size_t>(face);
                const auto entry = owners(face_index) == cell ? entries.owner_entries(face_index) : entries.neighbour_entries(face_index);
                for (int variable = 0; variable < width; ++variable) {
                    const auto value = static_cast<Scalar>((equation+1)*4+variable+1);
                    add_coefficient(values, entry, equation, variable, -value);
                    add_coefficient(values, entries.diagonal(i), equation, variable, value);
                }
            }
        }
    });
    matrix.commit();
    linalg::Vector<Scalar, Exec> x(matrix.distribution()), y(matrix.distribution());
    const auto local = x.overwrite(exec);
    const int first = f.first;
    Kokkos::parallel_for("test/shared_face_input", Policy(exec, 0, f.host.n_own), KOKKOS_LAMBDA(LocalIndex cell) {
        for (int c = 0; c < width; ++c)
            local(static_cast<std::size_t>(cell)*static_cast<std::size_t>(width)+static_cast<std::size_t>(c), 0) =
                static_cast<Scalar>(10*(first+cell+1)+c+1);
    });
    x.commit(); matrix.apply(x, y);
    const auto result = y.read(exec);
    auto host = Kokkos::create_mirror(result);
    Kokkos::deep_copy(exec, host, result); y.commit();
    for (LocalIndex cell = 0; cell < f.host.n_own; ++cell) {
        const auto i = static_cast<std::size_t>(cell);
        for (int equation = 0; equation < width; ++equation) {
            double expected = 2*(10*(f.first+cell+1)+equation+1);
            for (auto k = f.connectivity.cell_faces_offsets[i]; k < f.connectivity.cell_faces_offsets[i+1]; ++k) {
                const auto face = static_cast<std::size_t>(f.connectivity.cell_faces[k]);
                if (face >= static_cast<std::size_t>(f.host.n_inner_faces)) continue;
                const auto other = f.host.face_owner[face] == cell ? f.host.face_neigh[face] : f.host.face_owner[face];
                const double delta = 10*(static_cast<double>(f.host.cell_centroid_x[i])-
                                         static_cast<double>(f.host.cell_centroid_x[static_cast<std::size_t>(other)]));
                for (int variable = 0; variable < width; ++variable)
                    expected += ((equation+1)*4+variable+1)*delta;
            }
            const auto dof = i*static_cast<std::size_t>(width)+static_cast<std::size_t>(equation);
            test::near(static_cast<double>(host(dof, 0)), expected, 1e-5, "shared CSR/BSR map assembled the wrong entry or block");
        }
    }
}

/// @brief Checks copied assembly-plan lifetimes, shared entry maps and CSR/BSR graph reuse.
void assembly_case(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    for (int scenario = 0; scenario < 4; ++scenario) {
        const auto f = bar(comm, scenario == 1, scenario == 2, scenario == 3);

        // Returning a copy exercises allocation lifetime after the original plan is destroyed.
        auto assembly = [&] {
            const linalg::FaceAssemblyPlan<Exec> original(f.host, comm, exec);
            auto copy = original;
            check(copy.pattern().native().getRawPtr() == original.pattern().native().getRawPtr(), "assembly copy duplicated the graph");
            check(copy.entry_map().owner_entries.data() == original.entry_map().owner_entries.data() &&
                  copy.entry_map().neighbour_entries.data() == original.entry_map().neighbour_entries.data() &&
                  copy.entry_map().diagonal.data() == original.entry_map().diagonal.data(), "assembly copy duplicated the entry map");
            return copy;
        }();
        check(!assembly.pattern().has_input_mapping(), "assembly retained an unused input permutation");
        mesh::device::MeshStorage<Exec> mesh(f.host, {}, exec);
        mesh::device::AuxConnectivityStorage<Exec> connectivity(f.connectivity, exec);
        mesh::device::AuxGeometryStorage<Exec> geometry(f.geometry, exec);
        td::DiffusionPlan<Exec, Real> first(mesh.view(), connectivity.view(), geometry.view(), comm, exec);
        td::DiffusionPlan<Exec, float> second(mesh.view(), connectivity.view(), geometry.view(), comm, exec);
        check(first.mesh_view().connectivity.face_owner.data() == second.mesh_view().connectivity.face_owner.data(),
              "diffusion copied mesh connectivity");
        linalg::CsrMatrix<double, Exec> scalar(assembly.pattern());
        linalg::CsrMatrix<float, Exec> scalar_float(assembly.pattern());
        linalg::BsrPattern<Exec> pairs(assembly.pattern(), 2), triples(assembly.pattern(), 3);
        linalg::BsrMatrix<double, Exec> block2(pairs);
        linalg::BsrMatrix<float, Exec> block3(triples);
        check(scalar.pattern().native().getRawPtr() == pairs.native().getRawPtr() &&
              pairs.native().getRawPtr() == triples.native().getRawPtr(), "CSR/BSR patterns duplicated the graph");
        assembly_product(scalar, f, mesh.view(), connectivity.view(), assembly.entry_map(), exec);
        assembly_product(scalar_float, f, mesh.view(), connectivity.view(), assembly.entry_map(), exec);
        assembly_product(block2, f, mesh.view(), connectivity.view(), assembly.entry_map(), exec);
        assembly_product(block3, f, mesh.view(), connectivity.view(), assembly.entry_map(), exec);
        krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, mesh.view(), exec);
        Boundary boundary(boundary_layout);
        boundary.set(0, bc::FixedValue<Real>{0}); boundary.set(1, bc::FixedValue<Real>{1});
        td::DiffusionOperator<> diffusion(first);
        ts::AssemblyStatus<Exec> status(exec);
        linalg::Vector<double, Exec> rhs(scalar.distribution());
        const auto target = transport::assembly::make_system_view(scalar, rhs, assembly, exec);
        status.begin_async();
        boundary.finalize();
        diffusion.add_system_async(target, boundary, status);
        (void)status.check(); scalar.commit(); rhs.commit();
    }
}

/// @brief Checks that a zero iteration budget leaves application field storage unchanged.
void nonconvergence(const Exec& exec) {
    const auto comm = mpi::CommView::world(); const auto f = bar(comm); Attached a(f, comm, exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout); boundary.set(0, bc::FixedValue<Real>{0}); boundary.set(1, bc::FixedValue<Real>{1});
    fields::FieldStorage<double, 3, Exec> field("unchanged", boundary.required_field_size(), fields::FieldLocation::Custom, exec); field.fill_async(exec, -77);
    boundary.finalize();
    const auto result = solve_field(a, field.view().component(1), boundary, settings(true));
    check(!result.converged && !result.iterations_started, "zero iteration solve started Krylov iterations");
    const auto h = snapshot(field, exec);
    for (std::size_t i = 0; i < field.size(); ++i) for (int c = 0; c < 3; ++c)
        test::near(h(i, c), -77.0, 0.0, "nonconvergence modified application storage");
}

/// @brief Checks a fixed-value linear diffusion solution.
void linear(const Exec& e) { linear_case(e); }

/// @brief Checks a prescribed normal-gradient boundary against the linear solution.
void gradient(const Exec& e) { linear_case(e, 1); }

/// @brief Checks outward diffusive-flux boundary signs against the linear solution.
void flux(const Exec& e) { linear_case(e, 2); }

/// @brief Checks a Robin boundary against the linear manufactured solution.
void robin(const Exec& e) { linear_case(e, 3); }

/// @brief Checks duplicate faces accumulate into the same scalar system entries.
void duplicates(const Exec& e) { linear_case(e, 0, true); }

/// @brief Checks float/AoS field publication with mixed-precision algebra.
void strided_float(const Exec& e) { linear_case<float, Kokkos::LayoutRight, float>(e); }

/// @brief Checks the manufactured diffusion solve with float algebra and field storage.
void float_solver(const Exec& e) { linear_case<float, Kokkos::LayoutLeft, float, float>(e); }

/// @brief Checks both an empty final MPI rank and a globally empty solve.
void empty(const Exec& e) { linear_case(e, 0, false, true); linear_case(e, 0, false, false, true); }


/// @brief Returns a completed host snapshot of an arbitrary test view.
template<class View>
auto copy_view(View view, const Exec& exec) {
    auto host = Kokkos::create_mirror(Kokkos::WithoutInitializing, view);
    Kokkos::deep_copy(exec, host, view); exec.fence("test component snapshot"); return host;
}

/// @brief Checks diffusion and source additions retain previous system contributions.
void additive_case(const Exec& exec) {
    const auto comm = mpi::CommView::world(); auto f = bar(comm, true);
    for (auto& volume : f.host.cell_volume) volume *= 3;
    Attached a(f, comm, exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);
    boundary.set(0, bc::FixedValue<Real>{1}); boundary.set(1, bc::FixedValue<Real>{2});
    linalg::CsrMatrix<double, Exec> matrix(a.assembly.pattern());
    linalg::Vector<double, Exec> rhs(matrix.distribution());
    const auto target = transport::assembly::make_system_view(matrix, rhs, a.assembly, exec);
    Kokkos::deep_copy(exec, target.values, 7.0); Kokkos::deep_copy(exec, target.rhs, 11.0);
    td::DiffusionOperator<> diffusion(a.plan);
    transport::balance::SourceOperator<> source(a.mesh.view(), exec);
    ts::AssemblyStatus<Exec> status(exec); status.begin_async();
    boundary.finalize();
    diffusion.add_system_async(target, boundary, status, transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{2}});
    source.add_async(target.rhs, status, transport::balance::UniformSource<Real>{4});
    diffusion.add_system_async(target, boundary, status, transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{3}});
    (void)status.check(); matrix.commit(); rhs.commit();
    const auto hv = copy_view(matrix.read_values(exec), exec);
    const auto hb = copy_view(rhs.read(exec), exec);
    matrix.commit(); rhs.commit();
    const auto map = a.assembly.entry_map();
    const auto diagonal = copy_view(map.diagonal, exec), owner = copy_view(map.owner_entries, exec), neighbour = copy_view(map.neighbour_entries, exec);
    std::vector<double> expected(hv.extent(0), 7.0);
    for (LocalIndex cell=0; cell<f.host.n_own; ++cell) {
        const auto i=static_cast<std::size_t>(cell); double expected_rhs=11+4*f.host.cell_volume[i];
        for (auto k=f.connectivity.cell_faces_offsets[i]; k<f.connectivity.cell_faces_offsets[i+1]; ++k) {
            const auto face=static_cast<std::size_t>(f.connectivity.cell_faces[k]);
            const double conductance=5*f.geometry.face_area_over_normal_dist[face];
            expected[diagonal(i)] += conductance;
            if (face<static_cast<std::size_t>(f.host.n_inner_faces))
                expected[f.host.face_owner[face]==cell?owner(face):neighbour(face)] -= conductance;
            else expected_rhs += conductance*(f.host.face_patch[face]==0?1:2);
        }
        test::near(hb(i,0),expected_rhs,1e-12,"additive RHS/source overwrote an existing contribution");
    }
    for(std::size_t k=0;k<expected.size();++k)
        test::near(hv(k),expected[k],1e-12,"additive diffusion overwrote an existing matrix coefficient");
}

/// @brief Checks direct residuals against b-A*phi while preserving inputs and unselected entries.
template<class Storage, class Layout>
void residual_case_impl(const Exec& exec) {
    const auto comm=mpi::CommView::world(); auto f=bar(comm,true);
    for(auto& v:f.host.cell_volume)v*=2;
    for(auto& v:f.host.face_area)v*=2;
    for(auto& v:f.geometry.face_area_over_normal_dist)v*=2;
    Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);
    boundary.set(0,bc::FixedValue<Real>{2}); boundary.set(1,Robin{1,2,3});
    fields::FieldStorage<Storage,3,Exec,Layout> field("residual/input",boundary.required_field_size(),fields::FieldLocation::Custom,exec);
    fields::FieldStorage<Storage,3,Exec,Layout> residual("residual/output",boundary.required_field_size(),fields::FieldLocation::Custom,exec);
    field.fill_async(exec,Storage{-77}); residual.fill_async(exec,Storage{13});
    const auto values=field.view().component(1);
    const auto centres=a.mesh.view().geometry.cell_centroid_x;
    using Policy=Kokkos::RangePolicy<Exec,Kokkos::IndexType<LocalIndex>>;
    Kokkos::parallel_for("test/residual_values",Policy(exec,0,f.host.n_cells),KOKKOS_LAMBDA(LocalIndex cell){
        const auto i=static_cast<std::size_t>(cell); const auto x=static_cast<Real>(centres(i));
        values(i)=static_cast<Storage>(1+x*x+Real{0.3}*x);
    });
    const auto law=transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{2}};
    linalg::CsrMatrix<double,Exec> matrix(a.assembly.pattern());
    linalg::Vector<double,Exec> rhs(matrix.distribution()),x(matrix.distribution()),y(matrix.distribution());
    const auto target=transport::assembly::make_system_view(matrix,rhs,a.assembly,exec);
    Kokkos::deep_copy(exec,target.values,0.0); Kokkos::deep_copy(exec,target.rhs,0.0);
    td::DiffusionOperator<> diffusion(a.plan); transport::balance::SourceOperator<> source(a.mesh.view(),exec);
    ts::AssemblyStatus<Exec> status(exec); status.begin_async();
    boundary.finalize();
    diffusion.add_system_async(target,boundary,status,law);
    source.add_async(target.rhs,status,transport::balance::UniformSource<Real>{3});
    diffusion.add_residual_async(values,residual.view().component(1),boundary,status,law);
    source.add_async(residual.view().component(1),status,transport::balance::UniformSource<Real>{3});
    (void)status.check(); matrix.commit();rhs.commit();
    x.copy_from_component_async(values,exec);x.commit();matrix.apply(x,y);
    const auto hb=copy_view(rhs.read(exec),exec),hy=copy_view(y.read(exec),exec);
    rhs.commit();y.commit();
    const auto hr=snapshot(residual,exec),hq=snapshot(field,exec);
    for(std::size_t i=0;i<residual.size();++i){
        test::near(static_cast<double>(hr(i,0)),13.0,0.0,"residual touched another component");
        test::near(static_cast<double>(hr(i,2)),13.0,0.0,"residual touched another component");
        if(i < static_cast<std::size_t>(f.host.n_own))
            test::near(static_cast<double>(hr(i,1)), 13 + hb(i,0) - hy(i,0),
                    ((sizeof(Storage) == sizeof(float) || sizeof(Real) == sizeof(float)) ? 2e-3 : 1e-10),
                    "matrix-free residual differs from b-A*phi or has incorrect volume/flux signs");
        else 
            test::near(static_cast<double>(hr(i,1)), 13.0, 0.0, "residual wrote a ghost/boundary slot");
        if(i<static_cast<std::size_t>(f.host.n_cells)){
            const double cx=f.host.cell_centroid_x[i];
            test::near(static_cast<double>(hq(i,1)),static_cast<double>(static_cast<Storage>(1+cx*cx+0.3*cx)),1e-5,"residual modified its input");
        }
    }
}

/// @brief Exercises residual comparisons in double/SoA and float/AoS layouts.
void residual_case(const Exec& e){residual_case_impl<double,Kokkos::LayoutLeft>(e);residual_case_impl<float,Kokkos::LayoutRight>(e);}

/// @brief Checks constant-field Neumann residuals without constructing an algebra system.
void matrix_free_case(const Exec& exec) {
    const auto comm=mpi::CommView::world(); const auto f=bar(comm);
    mesh::device::MeshStorage<Exec> mesh(f.host,{},exec);
    mesh::device::AuxConnectivityStorage<Exec> connectivity(f.connectivity,exec);
    mesh::device::AuxGeometryStorage<Exec> geometry(f.geometry,exec);
    td::DiffusionPlan<Exec,Real> plan(mesh.view(),connectivity.view(),geometry.view(),comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, mesh.view(), exec);
    Boundary boundary(boundary_layout);
    boundary.set(0,bc::NormalGradient<Real>{0});boundary.set(1,bc::FixedFlux<Real>{0});
    Kokkos::View<Real*,Space> field("matrix-free values",static_cast<std::size_t>(f.host.n_cells));
    Kokkos::View<Real*,Space> residual("matrix-free residual",static_cast<std::size_t>(f.host.n_own));
    Kokkos::deep_copy(exec,field,Real{3});Kokkos::deep_copy(exec,residual,Real{7});
    td::DiffusionOperator<> diffusion(plan);ts::AssemblyStatus<Exec> status(exec);status.begin_async();
    boundary.finalize();
    diffusion.add_residual_async(field,residual,boundary,status);

    // Pure Neumann residual evaluation must not fabricate a value-boundary anchor.
    const auto report=status.check();
    check(!ts::has_local_diffusion_anchor(report),"pure Neumann contribution acquired a value anchor");
    const auto host=copy_view(residual,exec);
    for(std::size_t i=0;i<host.extent(0);++i)test::near(host(i),Real{7},Real{0},"constant field is not preserved");

    // Matrix-free passes use the operator directly, before any algebra runtime is initialized.
}

/// @brief Checks scalar diffusion assembled into one BSR equation and matching AoS RHS entries.
void bsr_slice_case(const Exec& exec) {
    const auto comm=mpi::CommView::world();const auto f=bar(comm);Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);boundary.set(0,bc::FixedValue<Real>{1});boundary.set(1,bc::FixedValue<Real>{2});
    linalg::CsrMatrix<double,Exec> scalar(a.assembly.pattern());
    linalg::BsrPattern<Exec> pattern(a.assembly.pattern(),3);linalg::BsrMatrix<double,Exec> block(pattern);
    linalg::Vector<double,Exec> b(scalar.distribution()),bb(block.distribution());
    Kokkos::deep_copy(exec,block.overwrite_blocks(exec),7.0);bb.fill_async(11.0,exec);
    const auto scalar_target=transport::assembly::make_system_view(scalar,b,a.assembly,exec);
    Kokkos::deep_copy(exec,scalar_target.values,7.0);Kokkos::deep_copy(exec,scalar_target.rhs,11.0);
    const auto block_target=transport::assembly::make_system_view(block,bb,a.assembly,exec,1);
    ts::AssemblyStatus<Exec> status(exec);status.begin_async();td::DiffusionOperator<> diffusion(a.plan);
    boundary.finalize();
    diffusion.add_system_async(scalar_target,boundary,status);diffusion.add_system_async(block_target,boundary,status);
    (void)status.check();scalar.commit();block.commit();b.commit();bb.commit();
    const auto sv=copy_view(scalar.read_values(exec),exec);
    const auto bv=copy_view(block.read_blocks(exec),exec);
    const auto sb=copy_view(b.read(exec),exec),br=copy_view(bb.read(exec),exec);
    scalar.commit();block.commit();b.commit();bb.commit();
    for(std::size_t k=0;k<sv.extent(0);++k)for(int row=0;row<3;++row)for(int col=0;col<3;++col)
        test::near(bv(k,row,col),row==1&&col==1?sv(k):7.0,1e-12,"BSR slice touched the wrong equation/variable");
    for(std::size_t i=0;i<sb.extent(0);++i)for(std::size_t c=0;c<3;++c)
        test::near(br(3*i+c,0),c==1?sb(i,0):11.0,1e-12,"BSR RHS is not in cell-major order");
}

/// @brief Triggers one invalid diffusion configuration, system or assembly state.
template<int Which>
void rejected(const Exec& exec) {
    const auto comm = mpi::CommView::world(); auto f = bar(comm);
    if constexpr (Which == 4) f.geometry.face_area_over_normal_dist[0] *= 2;
    if constexpr (Which == 5) f.geometry.face_interp_weight[0] = GeometryReal{-1};
    if constexpr (Which == 6) f.host.face_centroid_y[static_cast<std::size_t>(f.host.n_inner_faces)] = GeometryReal{0.25};
    Attached a(f, comm, exec); krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);
    boundary.set(0, bc::FixedValue<Real>{0}); boundary.set(1, bc::FixedValue<Real>{1});
    if constexpr (Which == 1) { boundary.set(0, bc::NormalGradient<Real>{0}); boundary.set(1, bc::NormalGradient<Real>{0}); }
    if constexpr (Which == 7) boundary.set(1, NegativeRelation{});
    boundary.finalize();
    if constexpr (Which == 1) {
        fields::FieldStorage<double, 1, Exec> field("neumann", static_cast<std::size_t>(f.host.n_own), fields::FieldLocation::Custom, exec);
        field.fill_async(exec, 0);
        (void)solve_field(a, field.view().component(0), boundary, settings());
    } else {
        td::DiffusionOperator<> op(a.plan);
        linalg::CsrMatrix<double, Exec> matrix(a.assembly.pattern());
        linalg::Vector<double, Exec> rhs(matrix.distribution());
        ts::AssemblyStatus<Exec> status(exec);
        const auto target = transport::assembly::make_system_view(matrix, rhs, a.assembly, exec);
        Kokkos::deep_copy(exec, target.values, 0.0); Kokkos::deep_copy(exec, target.rhs, 0.0);
        status.begin_async();
        if constexpr (Which == 0) status.begin_async();
        if constexpr (Which == 8) {
            op.add_system_async(target, boundary, status, transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{0}});
            op.add_system_async(target, boundary, status);
        } else if constexpr (Which == 9) {
            Kokkos::View<Real*, Space> values("in-place", static_cast<std::size_t>(f.host.n_cells));
            Kokkos::deep_copy(exec, values, Real{1});
            op.add_residual_async(values, values, boundary, status);
        } else if constexpr (Which == 10) {
            linalg::FaceAssemblyPlan<Exec> different_graph(f.host, comm, exec);
            const auto invalid = transport::assembly::make_system_view(matrix, rhs, different_graph, exec);
            (void)invalid;
        } else if constexpr (Which == 2)
            op.add_system_async(target, boundary, status, transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{0}});
        else op.add_system_async(target, boundary, status);
        if constexpr (Which == 3)
            transport::balance::SourceOperator<Exec, Real>(a.mesh.view(), exec).add_async(target.rhs, status,
                transport::balance::UniformSource<Real>{std::numeric_limits<Real>::quiet_NaN()});
        (void)status.check(); matrix.commit(); rhs.commit();
    }
    check(false, "invalid system unexpectedly accepted");
}

#include "test_nonorthogonal.hpp"

/// @brief Runs one algebra-dependent case with Tpetra borrowing harness-owned runtimes.
template<auto Function>
void with_tpetra(const Exec& exec) {
    mpi::guarded([&] {
        const linalg::Runtime runtime(mpi::CommView::world());
        test::complete(exec, [&] { Function(exec); });
    });
}
} // namespace

/// @brief Dispatches standalone residual checks, native solves and expected failures.
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::array positive{
        test::Case{"nonorthogonal_linear", with_tpetra<corrected_linear>},
        test::Case{"nonorthogonal_mixed", with_tpetra<corrected_mixed>},
        test::Case{"nonorthogonal_float", with_tpetra<corrected_float>},
        test::Case{"nonorthogonal_orthogonal", with_tpetra<corrected_orthogonal>},
        test::Case{"nonorthogonal_iterations", with_tpetra<corrected_iterations>},
        test::Case{"nonorthogonal_weights", with_tpetra<corrected_weights>},
        test::Case{"nonorthogonal_empty", with_tpetra<corrected_empty>},
        test::Case{"matrix_free", matrix_free_case},
        test::Case{"additive", with_tpetra<additive_case>},
        test::Case{"residual", with_tpetra<residual_case>},
        test::Case{"bsr_slice", with_tpetra<bsr_slice_case>},
        test::Case{"linear", with_tpetra<linear>}, test::Case{"normal_gradient", with_tpetra<gradient>},
        test::Case{"fixed_flux", with_tpetra<flux>}, test::Case{"robin", with_tpetra<robin>},
        test::Case{"source", with_tpetra<source_case>}, test::Case{"variable", with_tpetra<variable_case>},
        test::Case{"shared", with_tpetra<shared_case>}, test::Case{"shared_assembly", with_tpetra<assembly_case>}, test::Case{"nonconvergence", with_tpetra<nonconvergence>},
        test::Case{"duplicate_faces", with_tpetra<duplicates>}, test::Case{"strided_float", with_tpetra<strided_float>},
        test::Case{"empty", with_tpetra<empty>}, test::Case{"float_solver", with_tpetra<float_solver>}};
    const std::array negative{ 
        test::Case{"correction_short_vector", with_tpetra<rejected_correction<0>>},
        test::Case{"correction_bad_weight", with_tpetra<rejected_correction<1>>},
        test::Case{"correction_nan", with_tpetra<rejected_correction<2>>},
        test::Case{"correction_stale", with_tpetra<rejected_correction<3>>},
        test::Case{"correction_short", with_tpetra<rejected_correction<4>>},
        test::Case{"correction_slope", with_tpetra<rejected_correction<5>>},
        test::Case{"pending", with_tpetra<rejected<0>>}, test::Case{"pure_neumann", with_tpetra<rejected<1>>},
        test::Case{"bad_coefficient", with_tpetra<rejected<2>>}, test::Case{"bad_source", with_tpetra<rejected<3>>},
        test::Case{"bad_metric", with_tpetra<rejected<4>>}, test::Case{"stale_weight", with_tpetra<rejected<5>>},
        test::Case{"nonorthogonal", with_tpetra<rejected<6>>}, test::Case{"bad_boundary", with_tpetra<rejected<7>>},
        test::Case{"bad_batch", with_tpetra<rejected<8>>}, test::Case{"in_place", with_tpetra<rejected<9>>},
        test::Case{"wrong_graph", with_tpetra<rejected<10>>}};
    if (argc == 2) for (const auto& c : negative) if (std::string_view(argv[1]) == c.name)
        return test::run(argc, argv, "transport.scalar", negative);
    return test::run(argc, argv, "transport.scalar", positive);
}
