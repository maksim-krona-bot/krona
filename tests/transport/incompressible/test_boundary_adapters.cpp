#include <krona/transport/incompressible/boundary_adapters.hpp>

#include <harness/runner.hpp>
#include <harness/snapshot.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/numerics/face_quadrature/rule.hpp>
#include <krona/transport/scalar/convection/operator.hpp>
#include <krona/transport/scalar/diffusion/operator.hpp>

#include <Kokkos_NumericTraits.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace krona;
namespace inc = transport::incompressible;
namespace bp = boundary::physical;
namespace ts = transport::scalar;
namespace td = transport::scalar::diffusion;
namespace tc = transport::scalar::convection;
namespace gr = numerics::gradient;
using Exec = execution::ExecutionSpace;
using Space = typename Exec::memory_space;
using Real = ComputeReal;
using Vec = math::Vector3<Real>;
using Model = bp::Incompressible<thermodynamics::ConstantDensity<Real>, false>;
using test::check;
using test::host_snapshot;

/// @brief Computes an absolute tolerance keeping strict FP64 checks while scaling with FP32 precision and magnitude.
template<class A = Real, class B = Real>
double scaled_tol(double fp64_tol, double scale = 1.0, double factor = 64.0) {
    const double eps = std::max({static_cast<double>(Kokkos::epsilon_v<A>),
                                 static_cast<double>(Kokkos::epsilon_v<B>),
                                 static_cast<double>(Kokkos::epsilon_v<GeometryReal>)});
    const double mag = std::max(1.0, std::abs(scale));
    return std::max(fp64_tol, factor * eps * mag);
}

// Compile-time lifetime guards: projection views accept lvalues and reject both mutable and const rvalues.
using LifetimeTestManager = bp::Manager<Model, Exec, Real>;
using PressureView = inc::PressureProjectionView<LifetimeTestManager, inc::PressureField::Pressure>;
using CorrectionView = inc::PressureProjectionView<LifetimeTestManager, inc::PressureField::Correction>;
static_assert(std::is_constructible_v<PressureView, LifetimeTestManager&>);
static_assert(std::is_constructible_v<PressureView, const LifetimeTestManager&>);
static_assert(!std::is_constructible_v<PressureView, LifetimeTestManager&&>);
static_assert(!std::is_constructible_v<PressureView, const LifetimeTestManager&&>);
static_assert(std::is_constructible_v<CorrectionView, LifetimeTestManager&>);
static_assert(std::is_constructible_v<CorrectionView, const LifetimeTestManager&>);
static_assert(!std::is_constructible_v<CorrectionView, LifetimeTestManager&&>);
static_assert(!std::is_constructible_v<CorrectionView, const LifetimeTestManager&&>);
template<class M>
concept CanPressureView = requires(M&& m) { inc::pressure_boundary_view(static_cast<M&&>(m)); };
template<class M>
concept CanCorrectionView = requires(M&& m) { inc::pressure_correction_boundary_view(static_cast<M&&>(m)); };

static_assert(CanPressureView<LifetimeTestManager&>);
static_assert(CanPressureView<const LifetimeTestManager&>);
static_assert(!CanPressureView<LifetimeTestManager&&>);
static_assert(!CanPressureView<const LifetimeTestManager&&>);
static_assert(CanCorrectionView<LifetimeTestManager&>);
static_assert(CanCorrectionView<const LifetimeTestManager&>);
static_assert(!CanCorrectionView<LifetimeTestManager&&>);
static_assert(!CanCorrectionView<const LifetimeTestManager&&>);

/// @brief Minimal host mesh fixture holding primary arrays and auxiliary views.
struct Fixture {
    mesh::host::MeshPart host;
    mesh::host::MeshAuxConnectivity connectivity;
    mesh::host::MeshAuxGeometry geometry;
};

/// @brief Appends one cell-to-face CSR table covering all owned cells.
void build_cell_faces(Fixture& f) {
    auto& m = f.host;
    auto& c = f.connectivity;
    c.active_mask = mesh::AuxConnType::CellFaces;
    c.n_faces = m.n_faces;
    c.n_cells_own = m.n_own;
    c.cell_faces_offsets = {0};
    for (LocalIndex cell = 0; cell < m.n_own; ++cell) {
        for (LocalIndex face = 0; face < m.n_faces; ++face) {
            const auto k = static_cast<std::size_t>(face);
            if (m.face_owner[k] == cell || m.face_neigh[k] == cell) c.cell_faces.push_back(face);
        }
        c.cell_faces_offsets.push_back(c.cell_faces.size());
    }
}

/// @brief Builds a single cell with six labelled boundary faces (one optionally tilted by 45 degrees).
Fixture unit_cell(bool tilt_px = false) {
    Fixture f;
    auto& m = f.host;
    m.rank = 0;
    m.nprocs = 1;
    m.n_own = 1;
    m.n_cells = 1;
    m.n_cells_g = 1;
    m.faces_grouped = true;
    m.cell_centroid_x = {GeometryReal{0.5}};
    m.cell_centroid_y = {GeometryReal{0.5}};
    m.cell_centroid_z = {GeometryReal{0.5}};
    m.cell_volume = {GeometryReal{1}};
    m.patches.resize(6);
    const char* names[6]{"xm", "xp", "ym", "yp", "zm", "zp"};
    for (std::size_t p = 0; p < 6; ++p) m.patches[p].name = names[p];

    const auto add_face = [&](GeometryReal x, GeometryReal y, GeometryReal z,
                              GeometryReal nx, GeometryReal ny, GeometryReal nz,
                              GeometryReal area, mesh::PatchId patch) {
        m.face_owner.push_back(0);
        m.face_neigh.push_back(-1);
        m.face_patch.push_back(patch);
        m.face_centroid_x.push_back(x);
        m.face_centroid_y.push_back(y);
        m.face_centroid_z.push_back(z);
        m.face_normal_x.push_back(nx);
        m.face_normal_y.push_back(ny);
        m.face_normal_z.push_back(nz);
        m.face_area.push_back(area);
        const GeometryReal h = (x - GeometryReal{0.5}) * nx + (y - GeometryReal{0.5}) * ny +
                               (z - GeometryReal{0.5}) * nz;
        const GeometryReal dx = x - GeometryReal{0.5};
        const GeometryReal dy = y - GeometryReal{0.5};
        const GeometryReal dz = z - GeometryReal{0.5};
        const GeometryReal n2 = nx * nx + ny * ny + nz * nz;
        f.geometry.face_normal_dist.push_back(h);
        f.geometry.face_area_over_normal_dist.push_back(area / h);
        f.geometry.face_interp_weight.push_back(GeometryReal{0});
        f.geometry.face_non_ortho_x.push_back(area * (nx - dx * (n2 / h)));
        f.geometry.face_non_ortho_y.push_back(area * (ny - dy * (n2 / h)));
        f.geometry.face_non_ortho_z.push_back(area * (nz - dz * (n2 / h)));
    };

    const GeometryReal s = static_cast<GeometryReal>(1.0 / std::sqrt(2.0));
    add_face(0, GeometryReal{0.5}, GeometryReal{0.5}, -1, 0, 0, 1, 0);
    if (tilt_px)
        add_face(GeometryReal{1.0}, GeometryReal{0.7}, GeometryReal{0.5}, s, s, 0, GeometryReal{1.4}, 1);
    else
        add_face(GeometryReal{1.0}, GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, GeometryReal{1.2}, 1);
    add_face(GeometryReal{0.5}, 0, GeometryReal{0.5}, 0, -1, 0, 1, 2);
    add_face(GeometryReal{0.5}, 1, GeometryReal{0.5}, 0, 1, 0, 1, 3);
    add_face(GeometryReal{0.5}, GeometryReal{0.5}, 0, 0, 0, -1, 1, 4);
    add_face(GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, 1, 5);

    m.n_internal_faces = 0;
    m.n_inner_faces = 0;
    m.n_faces = static_cast<LocalIndex>(m.face_owner.size());
    m.n_bfaces_g = static_cast<std::uint64_t>(m.n_faces);
    m.n_labeled_bfaces_g = m.n_bfaces_g;
    f.geometry.n_faces = m.n_faces;
    f.geometry.n_cells = m.n_cells;
    f.geometry.active_mask = mesh::AuxGeomType::FaceNormalDistance | mesh::AuxGeomType::FaceAreaOverNormalDistance |
                             mesh::AuxGeomType::FaceInterpolationWeights | mesh::AuxGeomType::FaceNonOrthogonalityVector;
    build_cell_faces(f);
    return f;
}

/// @brief Builds a distributed 1D line mesh with 3 cells per rank (middle rank has zero boundary faces on 3 ranks).
Fixture line_mesh(mpi::CommView comm) {
    Fixture f;
    auto& m = f.host;
    constexpr int local_count = 3;
    const int first = comm.rank() * local_count;
    const int total = comm.size() * local_count;
    m.rank = comm.rank();
    m.nprocs = comm.size();
    m.n_own = local_count;
    m.n_cells_g = static_cast<std::uint64_t>(total);
    m.faces_grouped = true;
    m.patches.resize(2);
    m.patches[0].name = "inlet";
    m.patches[1].name = "outlet";
    m.n_bfaces_g = 2;
    m.n_labeled_bfaces_g = 2;
    for (int i = 0; i < local_count; ++i)
        m.cell_centroid_x.push_back(static_cast<GeometryReal>(first + i) + GeometryReal{0.5});

    for (int peer : {comm.rank() - 1, comm.rank() + 1}) {
        if (peer < 0 || peer >= comm.size()) continue;
        m.nb_ranks.push_back(peer);
        m.send_owned_local.push_back(peer < comm.rank() ? 0 : local_count - 1);
        m.recv_ghost_local.push_back(static_cast<LocalIndex>(m.cell_centroid_x.size()));
        m.cell_centroid_x.push_back(
            static_cast<GeometryReal>(peer < comm.rank() ? first - 1 : first + local_count) + GeometryReal{0.5});
        m.send_offsets.push_back(m.send_owned_local.size());
        m.recv_offsets.push_back(m.recv_ghost_local.size());
    }
    m.n_cells = static_cast<LocalIndex>(m.cell_centroid_x.size());
    m.cell_centroid_y.assign(m.cell_centroid_x.size(), 0);
    m.cell_centroid_z.assign(m.cell_centroid_x.size(), 0);
    m.cell_volume.assign(m.cell_centroid_x.size(), 1);

    const auto add_face = [&](LocalIndex owner, LocalIndex neigh, GeometryReal x, GeometryReal nx, mesh::PatchId patch) {
        m.face_owner.push_back(owner);
        m.face_neigh.push_back(neigh);
        m.face_patch.push_back(patch);
        m.face_centroid_x.push_back(x);
        m.face_centroid_y.push_back(0);
        m.face_centroid_z.push_back(0);
        m.face_normal_x.push_back(nx);
        m.face_normal_y.push_back(0);
        m.face_normal_z.push_back(0);
        m.face_area.push_back(1);
        const GeometryReal h = neigh < 0 ? GeometryReal{0.5} : GeometryReal{1};
        f.geometry.face_normal_dist.push_back(h);
        f.geometry.face_area_over_normal_dist.push_back(GeometryReal{1} / h);
        f.geometry.face_interp_weight.push_back(neigh < 0 ? GeometryReal{0} : GeometryReal{0.5});
    };
    for (LocalIndex c = 0; c + 1 < local_count; ++c)
        add_face(c, c + 1, static_cast<GeometryReal>(first + c + 1), 1, -1);
    m.n_internal_faces = static_cast<LocalIndex>(m.face_owner.size());
    for (std::size_t p = 0; p < m.nb_ranks.size(); ++p) {
        const bool left = m.nb_ranks[p] < comm.rank();
        add_face(left ? 0 : local_count - 1, m.recv_ghost_local[p],
                 static_cast<GeometryReal>(left ? first : first + local_count), left ? -1 : 1, -1);
    }
    m.n_inner_faces = static_cast<LocalIndex>(m.face_owner.size());
    if (comm.rank() == 0) add_face(0, -1, 0, -1, 0);
    if (comm.rank() == comm.size() - 1) add_face(local_count - 1, -1, static_cast<GeometryReal>(total), 1, 1);
    m.n_faces = static_cast<LocalIndex>(m.face_owner.size());
    f.geometry.n_faces = m.n_faces;
    f.geometry.n_cells = m.n_cells;
    f.geometry.active_mask = mesh::AuxGeomType::FaceNormalDistance | mesh::AuxGeomType::FaceAreaOverNormalDistance |
                             mesh::AuxGeomType::FaceInterpolationWeights;
    build_cell_faces(f);
    return f;
}

/// @brief Owns device mesh, auxiliary buffers, and boundary layout for a fixture.
struct Attached {
    mesh::device::MeshStorage<Exec> mesh;
    mesh::device::AuxConnectivityStorage<Exec> connectivity;
    mesh::device::AuxGeometryStorage<Exec> geometry;
    boundary::BoundaryLayout<Exec, Real> layout;

    Attached(const Fixture& f, const Exec& exec)
        : mesh(f.host, {}, exec),
          connectivity(f.connectivity, exec),
          geometry(f.geometry, exec),
          layout(f.host, mesh.view(), exec) {}
};

/// @brief Provides a minimal diagonal-only native entry map and strided RHS storage with sentinels.
template<class Storage>
struct MomentumTarget {
    struct Entries {
        Kokkos::View<std::size_t*, Space> diagonal;
    } entries;
    Kokkos::View<Storage*, Space> values;
    Kokkos::View<Storage**, Kokkos::LayoutRight, Space> rhs_storage;
    std::size_t owned = 0;

    MomentumTarget(std::size_t n_own, const Exec& exec)
        : entries{Kokkos::View<std::size_t*, Space>("diagonal", n_own)},
          values("values", n_own),
          rhs_storage("rhs_strided", n_own + 1, 4),
          owned(n_own) {
        const auto d_h = Kokkos::create_mirror(entries.diagonal);
        for (std::size_t i = 0; i < n_own; ++i) d_h(i) = i;
        Kokkos::deep_copy(exec, entries.diagonal, d_h);
        reset(exec);
    }

    auto view() const {
        const auto rows = std::pair<std::size_t, std::size_t>{0, owned};
        return inc::MomentumSystemView{
            values,
            Kokkos::subview(rhs_storage, rows, 0),
            Kokkos::subview(rhs_storage, rows, 1),
            Kokkos::subview(rhs_storage, rows, 2),
            entries};
    }

    void reset(const Exec& exec) {
        Kokkos::deep_copy(exec, values, Storage{0});
        Kokkos::deep_copy(exec, rhs_storage, Storage{9});
        const auto v = view();
        Kokkos::deep_copy(exec, v.rhs_x, Storage{0});
        Kokkos::deep_copy(exec, v.rhs_y, Storage{0});
        Kokkos::deep_copy(exec, v.rhs_z, Storage{0});
    }

    void check_sentinels(const Exec& exec) const {
        const auto host = host_snapshot(exec, rhs_storage);
        for (std::size_t r = 0; r <= owned; ++r)
            for (std::size_t c = 0; c < 4; ++c)
                if (r == owned || c == 3) test::equal(host(r, c), Storage{9}, "untouched RHS sentinel changed");
    }
};

/// @brief Provides a minimal diagonal-plus-face native system view for `DiffusionOperator` and `ConvectionOperator`.
struct ScalarTarget {
    struct Entries {
        Kokkos::View<std::size_t*, Space> diagonal, owner_entries, neighbour_entries;
    } entries;
    Kokkos::View<double*, Space> values, rhs;

    ScalarTarget(const Fixture& f, const Exec& exec)
        : entries{Kokkos::View<std::size_t*, Space>("diag", static_cast<std::size_t>(f.host.n_own)),
                  Kokkos::View<std::size_t*, Space>("own", static_cast<std::size_t>(f.host.n_inner_faces)),
                  Kokkos::View<std::size_t*, Space>("neigh", static_cast<std::size_t>(f.host.n_internal_faces))},
          values("vals", static_cast<std::size_t>(f.host.n_own + 2 * f.host.n_inner_faces)),
          rhs("rhs", static_cast<std::size_t>(f.host.n_own)) {
        const auto d_h = Kokkos::create_mirror(entries.diagonal);
        const auto o_h = Kokkos::create_mirror(entries.owner_entries);
        const auto n_h = Kokkos::create_mirror(entries.neighbour_entries);
        for (LocalIndex i = 0; i < f.host.n_own; ++i) d_h(i) = static_cast<std::size_t>(i);
        std::size_t next = static_cast<std::size_t>(f.host.n_own);
        for (LocalIndex k = 0; k < f.host.n_inner_faces; ++k) {
            o_h(k) = next++;
            if (k < f.host.n_internal_faces) n_h(k) = next++;
        }
        Kokkos::deep_copy(exec, entries.diagonal, d_h);
        Kokkos::deep_copy(exec, entries.owner_entries, o_h);
        Kokkos::deep_copy(exec, entries.neighbour_entries, n_h);
        Kokkos::deep_copy(exec, values, 0.0);
        Kokkos::deep_copy(exec, rhs, 0.0);
    }

    auto view() const { return transport::assembly::SystemView{values, rhs, entries}; }
};

/// @brief Device reader returning a constant velocity vector for every cell.
struct ConstantVelocityReader {
    Vec value{};
    KOKKOS_INLINE_FUNCTION Vec operator()(std::size_t) const { return value; }
};

/// @brief Device provider returning a constant scalar value at every face.
struct ConstantFaceScalar {
    Real value = 0;
    template<class Context>
    KOKKOS_INLINE_FUNCTION Real operator()(const Context&) const { return value; }
};

/// @brief Device provider returning a constant velocity correction vector.
struct ConstantCorrection {
    Vec value{};
    template<class Context>
    KOKKOS_INLINE_FUNCTION Vec operator()(const Context&) const { return value; }
};

/// @brief Linear pressure profile used to test profiled `PressureOutlet` projection.
struct LinearPressureProfile {
    template<class Context>
    KOKKOS_INLINE_FUNCTION Real operator()(const Context& c) const {
        return Real{2} + Real(0.7) * c.x - Real(1.1) * c.y + Real(0.6) * c.z + c.time;
    }
};

/// @brief Spatially varying velocity profile used to test profiled `VelocityInlet`.
struct LinearVelocityProfile {
    template<class Context>
    KOKKOS_INLINE_FUNCTION Vec operator()(const Context& c) const {
        return {Real{1} + c.x, Real{-2} + c.y, Real{3} + c.z + c.time};
    }
};

/// @brief Verifies `PressureProjectionView` for `p` and `p'`, anchor detection, and profiled outlets.
void pressure_projection(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    const auto f = unit_cell(true);
    Attached a(f, exec);
    const Model model{{Real{1}}};
    const auto profiled_outlet = bp::pressure_outlet<Real>(LinearPressureProfile{});
    using Mgr = bp::Manager<Model, Exec, Real, decltype(profiled_outlet)>;
    Mgr mgr(a.layout, model);

    // Pure-Neumann configuration must not report a diffusion anchor.
    mgr.set(0, bp::VelocityInlet<Real>{{Real{1}, 0, 0}, 0});
    mgr.set(1, bp::Symmetry{});
    mgr.set(2, bp::AdiabaticWall<Real>{});
    mgr.set(3, bp::SlipWall<Real>{{Real{0.5}, 0, 0}});
    mgr.set(4, bp::AdiabaticWall<Real>{});
    mgr.set(5, bp::Symmetry{});
    mgr.finalize();

    const td::DiffusionPlan<Exec, Real> plan(a.mesh.view(), a.connectivity.view(), a.geometry.view(),
                                             comm, exec, {false, 1e-6});
    const td::DiffusionOperator op(plan);
    const auto law = transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{Real{1.5}}};
    ScalarTarget target(f, exec);
    ts::AssemblyStatus<Exec> status(exec);

    const auto p_corr_neumann = inc::pressure_correction_boundary_view(mgr);
    status.begin_async();
    op.add_boundary_system_async(target.view(), p_corr_neumann, status, law);
    const auto neumann_report = status.check();
    check(!ts::has_local_diffusion_anchor(neumann_report), "pure-Neumann projection must not set HasAnchor");
    const auto neumann_vals = host_snapshot(exec, target.values);
    const auto neumann_rhs = host_snapshot(exec, target.rhs);
    test::near(neumann_vals(0), 0.0, 0.0, "pure-Neumann diagonal");
    test::near(neumann_rhs(0), 0.0, 0.0, "pure-Neumann RHS");

    // Profiled PressureOutlet projects to FixedValue{p_out} for p and FixedValue{0} for p'.
    mgr.set(1, profiled_outlet);
    mgr.finalize();

    Kokkos::deep_copy(exec, target.values, 0.0);
    Kokkos::deep_copy(exec, target.rhs, 0.0);
    const auto p_corr_view = inc::pressure_correction_boundary_view(mgr);
    status.begin_async();
    op.add_boundary_system_async(target.view(), p_corr_view, status, law);
    const auto corr_report = status.check();
    check(ts::has_local_diffusion_anchor(corr_report), "PressureOutlet correction projection must set HasAnchor");

    const Real h1 = static_cast<Real>(f.geometry.face_normal_dist[1]);
    const Real a1 = static_cast<Real>(f.host.face_area[1]);
    const double expected_diag = static_cast<double>(Real{1.5} * a1 / h1);
    test::near(host_snapshot(exec, target.values)(0), expected_diag,
               scaled_tol(1e-12, expected_diag), "p' Dirichlet diagonal");
    test::near(host_snapshot(exec, target.rhs)(0), 0.0, scaled_tol(1e-12), "p' Dirichlet zero RHS");

    // Pressure view evaluates the profiled outlet pressure at time t = 0.25 with tangential correction.
    constexpr Real time = Real(0.25);
    Kokkos::View<Real*, Space> gx("gx", 1), gy("gy", 1), gz("gz", 1);
    Kokkos::deep_copy(exec, gx, Real(0.7));
    Kokkos::deep_copy(exec, gy, Real(-1.1));
    Kokkos::deep_copy(exec, gz, Real(0.6));
    const auto corr = gr::GradientCorrection{gr::cell_gradients(gx, gy, gz)};
    const auto p_view = inc::pressure_boundary_view(mgr);
    Kokkos::deep_copy(exec, target.values, 0.0);
    Kokkos::deep_copy(exec, target.rhs, 0.0);
    status.begin_async();
    op.add_boundary_system_async(target.view(), p_view, status, law, corr, time);
    const auto p_report = status.check();
    check(ts::has_local_diffusion_anchor(p_report), "PressureOutlet pressure projection must set HasAnchor");

    const Real p_owner = LinearPressureProfile{}(boundary::FaceContext<Real>{0, 0, 0, 0, Real{0.5}, Real{0.5}, Real{0.5}, 0, 0, 0, 0, 0, time});
    const Real n_dot_grad = static_cast<Real>(f.host.face_normal_x[1]) * Real(0.7) +
                            static_cast<Real>(f.host.face_normal_y[1]) * Real(-1.1);
    const double expected_flux = static_cast<double>(Real{1.5} * a1 * n_dot_grad);
    const double residual = host_snapshot(exec, target.rhs)(0) -
                            host_snapshot(exec, target.values)(0) * static_cast<double>(p_owner);
    const double flux_scale = std::max({1.0, std::abs(expected_flux),
                                        std::abs(expected_diag * static_cast<double>(p_owner))});
    test::near(residual, expected_flux, scaled_tol(1e-12, flux_scale),
               "profiled PressureOutlet exact linear flux");
}

/// @brief Verifies momentum boundary assembly for no-slip, velocity inlet, slip/symmetry (axis & skewed), outlet, and mu=0.
template<class Storage = double>
void run_momentum_boundary(const Exec& exec) {
    const auto f = unit_cell(true);
    Attached a(f, exec);
    const Model model{{Real{1}}};
    const auto profiled_vel = bp::velocity_inlet<Real>(LinearVelocityProfile{});
    const auto profiled_out = bp::pressure_outlet<Real>(Real{5}, bp::directional_backflow<Real>(Vec{-0.5, 0.25, -1}));
    using Mgr = bp::Manager<Model, Exec, Real, decltype(profiled_vel), decltype(profiled_out)>;
    Mgr mgr(a.layout, model);

    const Vec u_prev{Real(1.2), Real(-0.7), Real(0.4)};
    const Vec delta{Real(0.05), Real(-0.08), Real(0.03)};
    const Vec u_wall_slip{Real(0.3), Real(0.2), Real(-0.1)};
    const Vec u_wall_noslip{Real(0.0), Real(1.0), Real(-0.5)};
    const Real mu = Real(0.25);

    mgr.set(0, profiled_vel);
    mgr.set(1, bp::SlipWall<Real>{u_wall_slip});
    mgr.set(2, bp::AdiabaticWall<Real>{u_wall_noslip});
    mgr.set(3, bp::Symmetry{});
    mgr.set(4, bp::PressureOutlet<Real>{Real{0}, {}}); // outflow -> 0
    mgr.set(5, profiled_out);                      // backflow -> DirectionTemperature
    mgr.finalize();

    // Verify face 4 (zm) is outflow and face 5 (zp) is backflow using a face-dependent normal speed provider.
    const auto normal_speed = KOKKOS_LAMBDA(const boundary::FaceContext<Real>& c) -> Real {
        return c.face == 5 ? Real(-0.6) : Real(0.8);
    };
    MomentumTarget<Storage> target(1, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::add_momentum_boundary_async(
        target.view(), mgr, status, ConstantFaceScalar{mu},
        ConstantVelocityReader{u_prev}, normal_speed, ConstantCorrection{delta}, Real(0.5));
    (void)status.check();
    target.check_sentinels(exec);

    // Independently accumulate expected shared diagonal and 3 component RHSs from relations.hpp.
    double exp_diag = 0.0;
    Vec exp_rhs{};
    double exp_slip_residual_diff = 0.0;
    for (std::size_t face = 0; face < static_cast<std::size_t>(f.host.n_faces); ++face) {
        boundary::FaceContext<Real> c{};
        c.face = static_cast<LocalIndex>(face);
        c.x = static_cast<Real>(f.host.face_centroid_x[face]);
        c.y = static_cast<Real>(f.host.face_centroid_y[face]);
        c.z = static_cast<Real>(f.host.face_centroid_z[face]);
        c.nx = static_cast<Real>(f.host.face_normal_x[face]);
        c.ny = static_cast<Real>(f.host.face_normal_y[face]);
        c.nz = static_cast<Real>(f.host.face_normal_z[face]);
        c.area = static_cast<Real>(f.host.face_area[face]);
        c.distance = static_cast<Real>(f.geometry.face_normal_dist[face]);
        c.time = Real(0.5);
        const Real coeff = mu * c.area / c.distance;
        const Vec n = bp::normal(c);

        if (face == 0) {
            const Vec u_in = LinearVelocityProfile{}(c);
            exp_diag += static_cast<double>(coeff);
            exp_rhs = exp_rhs + (u_in - delta) * coeff;
        } else if (face == 1) {
            const auto rel = bp::slip_relation(c, u_wall_slip, delta);
            const Vec rhs = (u_prev - n * n.dot(u_prev + delta - u_wall_slip)) * coeff;
            exp_diag += static_cast<double>(coeff);
            exp_rhs = exp_rhs + rhs;
            // Verify agreement with slip_relation at convergence (u == u_prev) and PSD property of I - n*n^T.
            const Vec diff = (rhs - u_prev * coeff) - rel.normal_gradient(u_prev) * (mu * c.area);
            exp_slip_residual_diff += static_cast<double>(diff.norm2());
            const Real q_n = n.dot(n - n * n.dot(n));
            const Vec probe{Real{1}, Real{-2}, Real{3}};
            const Real q_p = probe.dot(probe - n * n.dot(probe));
            test::near(static_cast<double>(q_n), 0.0, scaled_tol(1e-14, 1.0, 16.0),
                       "slip projection annihilates normal");
            check(q_p >= Real{0}, "slip projection I - n*n^T must be positive semidefinite");
        } else if (face == 2) {
            exp_diag += static_cast<double>(coeff);
            exp_rhs = exp_rhs + (u_wall_noslip - delta) * coeff;
        } else if (face == 3) {
            // Axis-aligned symmetry plane (ny = 1): y-RHS must be 0 to enforce un = 0 in 1 step.
            const Vec rhs = (u_prev - n * n.dot(u_prev + delta)) * coeff;
            const double sym_scale = std::max(1.0, static_cast<double>(coeff) * std::abs(static_cast<double>(u_prev.y)));
            test::near(static_cast<double>(rhs.y), static_cast<double>(-coeff * delta.y),
                       scaled_tol(1e-14, sym_scale, 32.0), "axis-aligned symmetry normal RHS");
            exp_diag += static_cast<double>(coeff);
            exp_rhs = exp_rhs + rhs;
        } else if (face == 5) {
            const Vec dir = Vec{-0.5, 0.25, -1};
            const Real mu_n = dir.dot(n);
            const Vec u_bf = dir * (Real(-0.6) / mu_n);
            test::near(static_cast<double>(u_bf.dot(n)), -0.6, scaled_tol(1e-14, 1.0, 16.0),
                       "backflow normal speed matches un");
            exp_diag += static_cast<double>(coeff);
            exp_rhs = exp_rhs + (u_bf - delta) * coeff;
        }
    }
    const double slip_res_tol = scaled_tol(1e-12, std::max(1.0, static_cast<double>(u_prev.y)), 32.0);
    test::near(exp_slip_residual_diff, 0.0, slip_res_tol * slip_res_tol,
               "slip deferred RHS matches slip_relation at convergence");

    const auto vals = host_snapshot(exec, target.values);
    const auto v = target.view();
    const auto rx = host_snapshot(exec, v.rhs_x);
    const auto ry = host_snapshot(exec, v.rhs_y);
    const auto rz = host_snapshot(exec, v.rhs_z);
    test::near(static_cast<double>(vals(0)), exp_diag,
               scaled_tol<Real, Storage>(1e-12, exp_diag), "shared momentum diagonal");
    test::near(static_cast<double>(rx(0)), static_cast<double>(exp_rhs.x),
               scaled_tol<Real, Storage>(1e-12, static_cast<double>(exp_rhs.x)), "momentum rhs_x");
    test::near(static_cast<double>(ry(0)), static_cast<double>(exp_rhs.y),
               scaled_tol<Real, Storage>(1e-12, static_cast<double>(exp_rhs.y)), "momentum rhs_y");
    test::near(static_cast<double>(rz(0)), static_cast<double>(exp_rhs.z),
               scaled_tol<Real, Storage>(1e-12, static_cast<double>(exp_rhs.z)), "momentum rhs_z");

    // Zero viscosity (inviscid limit) must succeed with zero contribution.
    target.reset(exec);
    status.begin_async();
    inc::add_momentum_boundary_async(
        target.view(), mgr, status, ConstantFaceScalar{0},
        ConstantVelocityReader{u_prev}, normal_speed, ConstantCorrection{delta}, Real(0.5));
    (void)status.check();
    test::near(static_cast<double>(host_snapshot(exec, target.values)(0)), 0.0, 0.0, "mu=0 diagonal");
    test::near(static_cast<double>(host_snapshot(exec, v.rhs_x)(0)), 0.0, 0.0, "mu=0 rhs_x");
}

void momentum_boundary(const Exec& exec) { run_momentum_boundary<double>(exec); }
void float_storage(const Exec& exec) { run_momentum_boundary<float>(exec); }

/// @brief Verifies `VelocityInflow`, `TemperatureInflow`, `flux_normal_speed`, and `cell_normal_speed` with `ConvectionOperator`.
void convection_inflow(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    const auto f = unit_cell(false);
    Attached a(f, exec);
    using ThermalModel = bp::Incompressible<thermodynamics::ConstantDensity<Real>, true>;
    const ThermalModel model{{Real{2}}};
    const auto profiled_inlet = bp::velocity_inlet<Real>(LinearVelocityProfile{}, Real{310});
    using Mgr = bp::Manager<ThermalModel, Exec, Real, decltype(profiled_inlet)>;
    Mgr mgr(a.layout, model);

    mgr.set(0, profiled_inlet);
    mgr.set(1, bp::PressureOutlet<Real>{Real{0}, {bp::BackflowMode::DirectionTemperature, {}, Vec{-1, 0.25, 0}, Real{295}}});
    mgr.set(2, bp::AdiabaticWall<Real>{{Real{0.2}, Real{0.4}, Real{0.6}}});
    mgr.set(3, bp::IsothermalWall<Real>{Real{320}, {Real{-0.1}, Real{0.3}, Real{0.5}}});
    mgr.set(4, bp::HeatFluxWall<Real>{Real{5}, {Real{0.7}, Real{-0.2}, Real{0.1}}});
    mgr.set(5, bp::VelocityInlet<Real>{{Real{0}, Real{0}, Real{0}}, Real{300}});
    mgr.finalize();

    const tc::ConvectionPlan<Exec, Real> plan(a.mesh.view(), a.connectivity.view(), comm, exec);
    const tc::ConvectionOperator op(plan);
    const Real rho = Real{2};
    Kokkos::View<Real*, Space> mflux("mflux", static_cast<std::size_t>(f.host.n_faces));
    const auto mf_h = Kokkos::create_mirror(mflux);
    mf_h(0) = Real(-1.0); // inlet inflow
    mf_h(1) = Real(-2.4); // outlet backflow: area=1.2, rho=2 => un = -1.0
    mf_h(2) = Real(-0.5); // adiabatic wall inflow (velocity only)
    mf_h(3) = Real(-0.5); // isothermal wall inflow (velocity & T)
    mf_h(4) = Real(-0.5); // heat-flux wall inflow (velocity only)
    mf_h(5) = Real(0.4);  // outflow (inflow callback not invoked)
    Kokkos::deep_copy(exec, mflux, mf_h);

    const auto speed = inc::flux_normal_speed(tc::FaceMassFlux{mf_h}, ConstantFaceScalar{rho});
    const auto cell_speed = inc::cell_normal_speed(ConstantVelocityReader{Vec{Real{3}, Real{-4}, Real{5}}});
    boundary::FaceContext<Real> sample_ctx{};
    sample_ctx.nx = Real{1};
    sample_ctx.face = 1;
    sample_ctx.area = static_cast<Real>(f.host.face_area[1]);
    test::near(static_cast<double>(cell_speed(sample_ctx)), 3.0, scaled_tol(1e-14, 3.0, 16.0),
               "cell_normal_speed projection");
    test::near(static_cast<double>(speed(sample_ctx)), -1.0, scaled_tol(1e-14, 1.0, 16.0),
               "flux_normal_speed centroid projection");

    double expected_rhs[3]{0.0, 0.0, 0.0};
    for (std::size_t face = 0; face < 5; ++face) {
        Vec u{};
        if (face == 0) u = Vec{Real{1} + Real(0.0), Real{-2} + Real(0.5), Real{3} + Real(0.5)};
        else if (face == 1) {
            const Vec d{-1, 0.25, 0};
            const Real un = Real(-2.4) / (rho * static_cast<Real>(f.host.face_area[1]));
            u = d * (un / d.dot(Vec{1, 0, 0}));
            test::near(static_cast<double>(u.x), static_cast<double>(un), scaled_tol(1e-14, 1.0, 16.0),
                       "backflow normal component");
        } else if (face == 2) u = Vec{Real(0.2), Real(0.4), Real(0.6)};
        else if (face == 3) u = Vec{Real(-0.1), Real(0.3), Real(0.5)};
        else if (face == 4) u = Vec{Real(0.7), Real(-0.2), Real(0.1)};
        for (std::size_t c = 0; c < 3; ++c)
            expected_rhs[c] += static_cast<double>(-mf_h(face) * u[c]);
    }

    ts::AssemblyStatus<Exec> status(exec);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        ScalarTarget target(f, exec);
        status.begin_async();
        op.add_boundary_system_async(target.view(), mgr, status, tc::FaceMassFlux{mflux},
                                     tc::NoReconstruction{}, inc::velocity_inflow(axis, ConstantFaceScalar{rho}));
        (void)status.check();
        test::near(host_snapshot(exec, target.values)(0), static_cast<double>(mf_h(5)),
                   scaled_tol(1e-12, static_cast<double>(mf_h(5))), "outflow diagonal contribution");
        test::near(host_snapshot(exec, target.rhs)(0), expected_rhs[axis],
                   scaled_tol(1e-12, expected_rhs[axis]),
                   "VelocityInflow RHS matches physical boundary conditions");
    }

    // Check TemperatureInflow on patches that define temperature (0, 1, 3) plus outflow (5).
    mf_h(2) = Real{0};
    mf_h(4) = Real{0};
    Kokkos::deep_copy(exec, mflux, mf_h);
    ScalarTarget t_target(f, exec);
    status.begin_async();
    op.add_boundary_system_async(t_target.view(), mgr, status, tc::FaceMassFlux{mflux},
                                 tc::NoReconstruction{}, inc::TemperatureInflow{});
    (void)status.check();
    const double exp_t_rhs = static_cast<double>(-mf_h(0) * Real{310} - mf_h(1) * Real{295} - mf_h(3) * Real{320});
    test::near(host_snapshot(exec, t_target.rhs)(0), exp_t_rhs,
               scaled_tol(1e-12, exp_t_rhs), "TemperatureInflow RHS");
}

/// @brief Two-point face quadrature rule with asymmetric weights `0.25` and `0.75` for unit-area faces.
struct AsymmetricFacePoints {
    mesh::device::MeshView<Space> mesh;
    std::size_t size() const { return static_cast<std::size_t>(mesh.sizes.n_faces); }
    KOKKOS_INLINE_FUNCTION std::size_t point_count(std::size_t) const { return 2; }
    KOKKOS_INLINE_FUNCTION numerics::face_quadrature::Point point(std::size_t face, std::size_t slot) const {
        return {{0, slot == 0 ? GeometryReal{-0.25} : GeometryReal{0.25}, 0},
                {mesh.geometry.face_normal_x(face), mesh.geometry.face_normal_y(face), mesh.geometry.face_normal_z(face)},
                slot == 0 ? GeometryReal{0.25} : GeometryReal{0.75}};
    }
};

/// @brief Supplies distinct quadrature-point fluxes on face 1 (`-0.5` at weight `0.25`, `-0.75` at weight `0.75`).
struct SplitOutletMassFlux {
    template<class Context>
    KOKKOS_INLINE_FUNCTION Real operator()(const Context& c) const {
        return c.face == 1 ? Real(-1.25) : Real{0};
    }

    template<class Context>
    KOKKOS_INLINE_FUNCTION Real at_point(const Context& c, std::size_t slot) const {
        if (c.face != 1) return Real{0};
        return slot == 0 ? Real(-0.5) : Real(-0.75);
    }
};

/// @brief Regression test for `PressureOutlet` backflow velocity and RHS under asymmetric Gauss quadrature.
void convection_inflow_quadrature(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    auto f = unit_cell(false);
    // Keep face 1 (xp) at unit area so weights 0.25 and 0.75 sum to the full face area.
    f.host.face_area[1] = GeometryReal{1};
    f.geometry.face_area_over_normal_dist[1] = GeometryReal{1} / f.geometry.face_normal_dist[1];
    Attached a(f, exec);
    const Model model{{Real{1}}};
    bp::Manager<Model, Exec, Real> mgr(a.layout, model);
    const bp::PressureOutlet<Real> outlet{
        Real{0}, {bp::BackflowMode::DirectionTemperature, {}, Vec{Real{-1}, Real(0.25), Real{0}}, Real{0}}};
    for (mesh::PatchId p = 0; p < 6; ++p)
        mgr.set(p, bp::AdiabaticWall<Real>{});
    mgr.set(1, outlet);
    mgr.finalize();

    // Direct check: total face rate -1 split by weights 0.25 and 0.75 gives un = -1 at both points (not -4 / -1.333).
    const auto ux_inflow = inc::velocity_inflow(0, ConstantFaceScalar{Real{1}});
    const auto uy_inflow = inc::velocity_inflow(1, ConstantFaceScalar{Real{1}});
    boundary::FaceContext<Real> q0{};
    q0.face = 1; q0.nx = Real{1}; q0.area = Real(0.25);
    boundary::FaceContext<Real> q1{};
    q1.face = 1; q1.nx = Real{1}; q1.area = Real(0.75);
    test::near(static_cast<double>(ux_inflow(q0, outlet, Real(-0.25))), -1.0,
               scaled_tol(1e-14), "quadrature point 0 backflow normal speed");
    test::near(static_cast<double>(ux_inflow(q1, outlet, Real(-0.75))), -1.0,
               scaled_tol(1e-14), "quadrature point 1 backflow normal speed");
    test::near(static_cast<double>(uy_inflow(q0, outlet, Real(-0.25))), 0.25,
               scaled_tol(1e-14), "quadrature point 0 backflow tangential velocity");
    test::near(static_cast<double>(uy_inflow(q1, outlet, Real(-0.75))), 0.25,
               scaled_tol(1e-14), "quadrature point 1 backflow tangential velocity");

    // Full ConvectionOperator with asymmetric Gauss weights and UniformMassFlux{-1} (only face 1 active).
    const tc::ConvectionPlan<Exec, Real> plan(a.mesh.view(), a.connectivity.view(), comm, exec);
    const AsymmetricFacePoints rule{a.mesh.view()};
    const tc::ConvectionOperator<Exec, Real, AsymmetricFacePoints> op(plan, rule);
    Kokkos::View<Real*, Space> mflux("quad_mflux", static_cast<std::size_t>(f.host.n_faces));
    const auto mf_h = Kokkos::create_mirror(mflux);
    for (LocalIndex k = 0; k < f.host.n_faces; ++k) mf_h(k) = k == 1 ? Real{-1} : Real{0};
    Kokkos::deep_copy(exec, mflux, mf_h);

    const std::array<double, 3> expected_uniform{-1.0, 0.25, 0.0};
    ts::AssemblyStatus<Exec> status(exec);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        ScalarTarget target(f, exec);
        status.begin_async();
        op.add_boundary_system_async(target.view(), mgr, status, tc::FaceMassFlux{mflux},
                                     tc::NoReconstruction{}, inc::velocity_inflow(axis, ConstantFaceScalar{Real{1}}));
        (void)status.check();
        test::near(host_snapshot(exec, target.rhs)(0), expected_uniform[axis],
                   scaled_tol(1e-12, expected_uniform[axis]),
                   "asymmetric Gauss quadrature backflow RHS");

        Kokkos::View<Real*, Space> field("field", 1), residual("residual", 1);
        Kokkos::deep_copy(exec, field, static_cast<Real>(expected_uniform[axis]));
        Kokkos::deep_copy(exec, residual, Real{0});
        status.begin_async();
        op.add_residual_async(field, residual, mgr, status, tc::FaceMassFlux{mflux},
                              tc::NoReconstruction{}, inc::velocity_inflow(axis, ConstantFaceScalar{Real{1}}));
        (void)status.check();
        test::near(static_cast<double>(host_snapshot(exec, residual)(0)), expected_uniform[axis],
                   scaled_tol(1e-12, expected_uniform[axis]),
                   "asymmetric Gauss quadrature backflow residual");
    }

    // Point-flux provider (at_point): m0=-0.5 on w0=0.25 (un=-2) and m1=-0.75 on w1=0.75 (un=-1).
    const std::array<double, 3> expected_split{-1.75, 0.4375, 0.0};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        ScalarTarget target(f, exec);
        status.begin_async();
        op.add_boundary_system_async(target.view(), mgr, status, SplitOutletMassFlux{},
                                     tc::NoReconstruction{}, inc::velocity_inflow(axis, ConstantFaceScalar{Real{1}}));
        (void)status.check();
        test::near(host_snapshot(exec, target.rhs)(0), expected_split[axis],
                   scaled_tol(1e-12, expected_split[axis]),
                   "point-flux quadrature backflow RHS");
    }
}

/// @brief Verifies distributed MPI ranks including interior ranks with zero boundary faces.
void distributed(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    const auto f = line_mesh(comm);
    Attached a(f, exec);
    const Model model{{Real{1}}};
    bp::Manager<Model, Exec, Real> mgr(a.layout, model);
    mgr.set(0, bp::VelocityInlet<Real>{{Real{2}, Real{0}, Real{0}}, Real{0}});
    mgr.set(1, bp::PressureOutlet<Real>{Real{0}, {}});
    mgr.finalize();

    const td::DiffusionPlan<Exec, Real> plan(a.mesh.view(), a.connectivity.view(), a.geometry.view(),
                                             comm, exec, {true, 1e-6});
    const td::DiffusionOperator op(plan);
    const auto law = transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{Real{1}}};
    ScalarTarget p_target(f, exec);
    ts::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    op.add_boundary_system_async(p_target.view(), inc::pressure_correction_boundary_view(mgr), status, law);
    const auto report = status.check();
    const bool local_anchor = ts::has_local_diffusion_anchor(report);
    check(local_anchor == (comm.rank() == comm.size() - 1), "only outlet rank should report local anchor");

    const int local_flag = local_anchor ? 1 : 0;
    int global_flag = 0;
    mpi::require(MPI_Allreduce(&local_flag, &global_flag, 1, MPI_INT, MPI_LOR, comm.native()) == MPI_SUCCESS,
                 "MPI_Allreduce failed");
    check(global_flag == 1, "global domain must be anchored by PressureOutlet");

    MomentumTarget<double> m_target(static_cast<std::size_t>(f.host.n_own), exec);
    inc::AssemblyStatus<Exec> inc_status(exec);
    inc_status.begin_async();
    inc::add_momentum_boundary_async(
        m_target.view(), mgr, inc_status, ConstantFaceScalar{Real{0.5}},
        ConstantVelocityReader{Vec{}}, ConstantFaceScalar{Real{1}});
    (void)inc_status.check();

    const auto vals = host_snapshot(exec, m_target.values);
    const auto rx = host_snapshot(exec, m_target.view().rhs_x);
    for (std::size_t i = 0; i < static_cast<std::size_t>(f.host.n_own); ++i) {
        const bool is_inlet_cell = (comm.rank() == 0 && i == 0);
        test::near(vals(i), is_inlet_cell ? 1.0 : 0.0,
                   scaled_tol<Real, double>(1e-12, is_inlet_cell ? 1.0 : 0.0), "distributed momentum diagonal");
        test::near(rx(i), is_inlet_cell ? 2.0 : 0.0,
                   scaled_tol<Real, double>(1e-12, is_inlet_cell ? 2.0 : 0.0), "distributed momentum rhs_x");
    }
}

/// @brief Custom condition registered only to verify unsupported-condition guards in adapters.
struct UnsupportedCondition {};

/// @brief Triggers one contract-violation diagnostic to verify rejection paths.
void rejection(const Exec& exec, std::string_view which) {
    if (which == "reject_bad_component") {
        (void)inc::velocity_inflow(3, ConstantFaceScalar{Real{1}});
        check(false, "invalid component index was accepted");
    }

    const auto comm = mpi::CommView::world();
    const auto f = unit_cell(false);
    Attached a(f, exec);
    const Model model{{Real{1}}};
    bp::Manager<Model, Exec, Real, UnsupportedCondition> mgr(a.layout, model);
    for (mesh::PatchId p = 0; p < 6; ++p)
        mgr.set(p, bp::AdiabaticWall<Real>{});

    if (which == "reject_pressure_unsupported" || which == "reject_momentum_unsupported")
        mgr.set(0, UnsupportedCondition{});
    else if (which == "reject_momentum_bad_backflow_reject" || which == "reject_inflow_backflow_reject")
        mgr.set(0, bp::PressureOutlet<Real>{Real{0}, {}});
    else if (which == "reject_momentum_bad_backflow_dir")
        mgr.set(0, bp::PressureOutlet<Real>{Real{0}, {bp::BackflowMode::DirectionTemperature, {}, Vec{-1, 0, 0}, Real{0}}});
    else if (which == "reject_inflow_symmetry")
        mgr.set(0, bp::Symmetry{});
    mgr.finalize();

    if (which == "reject_pressure_unsupported") {
        const auto view = inc::pressure_correction_boundary_view(mgr);
        view.for_each_patch([](auto, const auto&) {});
        check(false, "unsupported pressure projection condition was accepted");
    }

    if (which.starts_with("reject_momentum_")) {
        MomentumTarget<double> target(1, exec);
        inc::AssemblyStatus<Exec> status(exec);
        status.begin_async();
        const Real mu = which == "reject_momentum_bad_viscosity" ? Real{-1} : Real{1};
        const Vec delta = which == "reject_momentum_bad_correction"
            ? Vec{std::numeric_limits<Real>::quiet_NaN(), 0, 0}
            : Vec{};
        inc::add_momentum_boundary_async(
            target.view(), mgr, status, ConstantFaceScalar{mu},
            ConstantVelocityReader{Vec{}}, ConstantFaceScalar{Real{-1}}, ConstantCorrection{delta});
        (void)status.check();
        check(false, "invalid momentum boundary input was accepted");
    }

    const tc::ConvectionPlan<Exec, Real> plan(a.mesh.view(), a.connectivity.view(), comm, exec);
    const tc::ConvectionOperator op(plan);
    ScalarTarget target(f, exec);
    ts::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    if (which == "reject_temp_inflow_adiabatic")
        op.add_boundary_system_async(target.view(), mgr, status, tc::UniformMassFlux<Real>{Real{-1}},
                                     tc::NoReconstruction{}, inc::TemperatureInflow{});
    else
        op.add_boundary_system_async(target.view(), mgr, status, tc::UniformMassFlux<Real>{Real{-1}},
                                     tc::NoReconstruction{}, inc::velocity_inflow(0, ConstantFaceScalar{Real{1}}));
    (void)status.check();
    check(false, "invalid convection inflow input was accepted");
}

void reject_pressure_unsupported(const Exec& e) { rejection(e, "reject_pressure_unsupported"); }
void reject_momentum_bad_viscosity(const Exec& e) { rejection(e, "reject_momentum_bad_viscosity"); }
void reject_momentum_bad_correction(const Exec& e) { rejection(e, "reject_momentum_bad_correction"); }
void reject_momentum_bad_backflow_reject(const Exec& e) { rejection(e, "reject_momentum_bad_backflow_reject"); }
void reject_momentum_bad_backflow_dir(const Exec& e) { rejection(e, "reject_momentum_bad_backflow_dir"); }
void reject_momentum_unsupported(const Exec& e) { rejection(e, "reject_momentum_unsupported"); }
void reject_inflow_backflow_reject(const Exec& e) { rejection(e, "reject_inflow_backflow_reject"); }
void reject_inflow_symmetry(const Exec& e) { rejection(e, "reject_inflow_symmetry"); }
void reject_temp_inflow_adiabatic(const Exec& e) { rejection(e, "reject_temp_inflow_adiabatic"); }
void reject_bad_component(const Exec& e) { rejection(e, "reject_bad_component"); }

} // namespace

/// @brief Runs incompressible boundary adapter unit, MPI, or isolated rejection tests.
int main(int argc, char** argv) {
    const std::array cases{
        test::Case{"pressure_projection", pressure_projection},
        test::Case{"momentum_boundary", momentum_boundary},
        test::Case{"convection_inflow", convection_inflow},
        test::Case{"convection_inflow_quadrature", convection_inflow_quadrature},
        test::Case{"float_storage", float_storage},
        test::Case{"distributed", distributed}};
    const std::array rejected{
        test::Case{"reject_pressure_unsupported", reject_pressure_unsupported},
        test::Case{"reject_momentum_bad_viscosity", reject_momentum_bad_viscosity},
        test::Case{"reject_momentum_bad_correction", reject_momentum_bad_correction},
        test::Case{"reject_momentum_bad_backflow_reject", reject_momentum_bad_backflow_reject},
        test::Case{"reject_momentum_bad_backflow_dir", reject_momentum_bad_backflow_dir},
        test::Case{"reject_momentum_unsupported", reject_momentum_unsupported},
        test::Case{"reject_inflow_backflow_reject", reject_inflow_backflow_reject},
        test::Case{"reject_inflow_symmetry", reject_inflow_symmetry},
        test::Case{"reject_temp_inflow_adiabatic", reject_temp_inflow_adiabatic},
        test::Case{"reject_bad_component", reject_bad_component}};
    if (argc == 2)
        for (const auto& c : rejected)
            if (c.name == argv[1]) return test::run(argc, argv, "transport.incompressible", rejected);
    return test::run(argc, argv, "transport.incompressible", cases);
}
