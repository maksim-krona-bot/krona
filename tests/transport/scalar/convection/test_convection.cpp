#include <harness/runner.hpp>

#include <krona/transport/scalar/convection/operator.hpp>
#include <krona/numerics/reconstruction/reconstruction.hpp>
#include <harness/fixtures/reconstruction.hpp>
#include <krona/transport/assembly/adapter.hpp>
#include <krona/transport/scalar/diffusion/operator.hpp>
#include <krona/transport/balance/source.hpp>
#include <krona/mpi/collectives.hpp>
#include <krona/linalg/bsr_matrix.hpp>
#include <krona/linalg/csr_matrix.hpp>
#include <krona/linalg/face_assembly.hpp>
#include <krona/linalg/runtime.hpp>
#include <krona/linalg/solver.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/halo/exchange.hpp>

#include <Kokkos_NumericTraits.hpp>

#include <algorithm>
#include <array>
#include <string_view>

namespace { 
using namespace krona;
namespace ts = transport::scalar;
namespace cv = transport::scalar::convection;
namespace df = transport::scalar::diffusion;
namespace rec = numerics::reconstruction;
namespace bc = boundary::scalar;
using Exec = execution::ExecutionSpace;
using Real = ComputeReal;
using Space = typename Exec::memory_space;
using FloatPatch = bc::FixedValue<Real, boundary::profile::PatchValues<float, Space>>;
using DoublePatch = bc::FixedValue<Real, boundary::profile::PatchValues<double, Space>>;
using Boundary = bc::Manager<Exec, Real, FloatPatch, DoublePatch>;

/// @brief Binds a borrowed fixed-value profile to one labelled patch.
template<class View>
void set_profile(Boundary& manager, mesh::PatchId id, View values)
{
    mpi::require(id >= 0 && static_cast<std::size_t>(id) < manager.catalog().patches().size(), "Scalar boundary: unknown patch ID");
    manager.set(id, bc::fixed_value<Real>(boundary::profile::patch_values(manager.catalog().patches()[static_cast<std::size_t>(id)].range, values)));
}

/// @brief Binds borrowed inflow values to the unlabelled boundary range.
template<class View>
void set_unlabelled_profile(Boundary& manager, View values)
{ manager.set_unlabelled(bc::fixed_value<Real>(boundary::profile::patch_values(manager.catalog().unlabelled(), values))); }
using krona::test::check;

// References are evaluated in double; account for configured compute/geometry rounding.
/// @brief Compares double references while accounting for configured computation and geometry precision.
void near(double actual,double expected,double tolerance,std::string_view message,
    std::source_location where=std::source_location::current())
{
    if(tolerance>0){
        const double epsilon=static_cast<double>(Kokkos::epsilon_v<Real>)+static_cast<double>(Kokkos::epsilon_v<GeometryReal>);
        tolerance=std::max(tolerance,32.0*epsilon*(1.0+std::abs(expected)));
    }
    test::near(actual,expected,tolerance,message,where);
}

#include "core/fixture.hpp"

/// @brief Owns mesh/auxiliary storage, convection geometry and native algebra entry maps.
struct Attached {
    mesh::device::MeshStorage<Exec> mesh;
    mesh::device::AuxConnectivityStorage<Exec> connectivity;
    cv::ConvectionPlan<Exec> plan;
    linalg::FaceAssemblyPlan<Exec> assembly;
    Attached(const Fixture& f, mpi::CommView comm, const Exec& exec)
        : mesh(f.host, {}, exec), connectivity(f.connectivity, exec),
          plan(mesh.view(), connectivity.view(), comm, exec), assembly(f.host, comm, exec) {}
};

/// @brief Supplies the oriented integrated face flux for a constant x velocity.
struct VelocityFlux {
    Real velocity = 1;
    template<class C>
    KOKKOS_INLINE_FUNCTION Real operator()(const C& c) const
    { return velocity*c.nx*c.area; }
};

/// @brief Supplies a spatially varying mass flux to test conservative divergence.
struct DivergentFlux {
    template<class C>
    KOKKOS_INLINE_FUNCTION Real operator()(const C& c) const { return (Real{1}+c.x)*c.nx*c.area; }
};

/// @brief Returns a completed independent host snapshot on the selected execution instance.
template<class View>
auto snapshot(View view, const Exec& exec)
{
    auto host = Kokkos::create_mirror(Kokkos::WithoutInitializing, view);
    Kokkos::deep_copy(exec, host, view);
    exec.fence("Convection test snapshot ready");
    return host;
}

/// @brief Assigns fixed scalar values to the two physical end patches.
void conditions(Boundary& boundary, Real left = 2, Real right = 7)
{ boundary.set(0, bc::FixedValue<Real>{left}); boundary.set(1, bc::FixedValue<Real>{right}); }

// NVCC extended lambdas cannot be defined in constructors; use a named kernel here.
/// @brief Initializes manufactured values, gradients and factors through a named device functor.
template<class R, class Mesh, class Values, class Gradients, class Factors>
struct InitializeInputs {
    Mesh mesh;
    Values values;
    Gradients gradients;
    Factors factors;
    bool owned_only = false;

    KOKKOS_INLINE_FUNCTION void operator()(LocalIndex cell) const
    {
        const auto i = static_cast<std::size_t>(cell);
        const R x = static_cast<R>(mesh.geometry.cell_centroid_x(i));
        const R y = static_cast<R>(mesh.geometry.cell_centroid_y(i));
        if (owned_only && cell >= mesh.sizes.n_own) {
            for (int c = 0; c < 2; ++c) {
                values(i,c) = Kokkos::quiet_NaN_v<R>;
                factors(i,c) = Kokkos::quiet_NaN_v<R>;
            }
            for (int c = 0; c < 6; ++c) gradients(i,c) = Kokkos::quiet_NaN_v<R>;
        } else {
            values(i,0) = R{0.5}+x;
            values(i,1) = R{2}+R{2}*x+static_cast<R>(0.3)*y;
            gradients(i,0) = R{1}; gradients(i,1) = gradients(i,2) = R{0};
            gradients(i,3) = R{2}; gradients(i,4) = static_cast<R>(0.3); gradients(i,5) = R{0};
            factors(i,0) = factors(i,1) = R{1};
        }
    }
};

/// @brief Owns multi-component manufactured state, gradient and limiter field storage.
template<class R = double, class Layout = Kokkos::LayoutLeft>
struct Inputs {
    fields::FieldStorage<R, 2, Exec, Layout> values, factors;
    fields::FieldStorage<R, 6, Exec, Layout> gradients;
    Inputs(const Attached& a, const Exec& exec, bool owned_only = false)
        : values("convection values", static_cast<std::size_t>(a.mesh.view().sizes.n_cells), fields::FieldLocation::Custom, exec),
          factors("convection factors", values.view().size(), fields::FieldLocation::Custom, exec),
          gradients("convection gradients", values.view().size(), fields::FieldLocation::Custom, exec)
    {
        auto m = a.mesh.view();
        auto q = values.view(); auto g = gradients.view(); auto t = factors.view();
        using Kernel = InitializeInputs<R, decltype(m), decltype(q), decltype(g), decltype(t)>;
        Kokkos::parallel_for("test/convection_inputs", Kokkos::RangePolicy<Exec>(exec, 0, m.sizes.n_cells),
            Kernel{m,q,g,t,owned_only});
    }
    auto packed_values() const { return krona::fields::pack(values.view()); }
    auto slopes() const { return rec::gradient_pack(gradients.view()); }
    auto limiter() const { return krona::fields::pack(factors.view()); }
};

/// @brief Computes b-A*phi through native algebra and compares with the direct residual.
template<class Matrix, class Field, class Output>
void compare_system_residual(Matrix& matrix, linalg::Vector<typename Matrix::scalar_type, Exec>& rhs,
    Field field, Output residual, const Exec& exec, double tolerance = 1e-11, int component = 0)
{
    using S = typename Matrix::scalar_type;
    linalg::Vector<S, Exec> x(matrix.distribution()), ax(matrix.distribution());
    const auto local_x = x.overwrite(exec);
    Kokkos::deep_copy(exec, local_x, S{0});
    const auto n = field.extent(0);
    const auto width = matrix.block_size();
    const auto rows = matrix.distribution().local_size()/static_cast<std::size_t>(width);
    check(n >= rows, "Test field is shorter than owned rows");
    Kokkos::parallel_for("test/convection_algebra_input", Kokkos::RangePolicy<Exec>(exec, 0, rows),
        KOKKOS_LAMBDA(std::size_t i) { local_x(i*static_cast<std::size_t>(width)+static_cast<std::size_t>(component),0) = static_cast<S>(field(i)); });
    x.commit();
    matrix.apply(x, ax);
    const auto hax = snapshot(Kokkos::subview(ax.read(exec), Kokkos::ALL(), 0), exec); ax.commit();
    const auto hb = snapshot(Kokkos::subview(rhs.read(exec), Kokkos::ALL(), 0), exec); rhs.commit();
    const auto hr = snapshot(residual, exec);
    for (std::size_t i = 0; i < rows; ++i) {
        const auto k = i*static_cast<std::size_t>(width)+static_cast<std::size_t>(component);
        near(static_cast<double>(hr(i)), static_cast<double>(hb(k)-hax(k)), tolerance,
            "Convection matrix-free residual differs from b-A*phi");
    }
}

/// @brief Checks donor selection, coefficient signs and inflow RHS for both flow directions.
void upwind(const Exec& exec)
{
    const auto comm = mpi::CommView::world(); const auto f = bar(comm); Attached a(f, comm, exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout); conditions(boundary, 2, 7);
    cv::ConvectionOperator convection(a.plan); ts::AssemblyStatus<Exec> status(exec);
    Inputs input(a, exec);
    const auto entries = a.assembly.entry_map();
    const auto diagonal = snapshot(entries.diagonal, exec);
    const auto owner = snapshot(entries.owner_entries, exec), neighbour = snapshot(entries.neighbour_entries, exec);
    for (const Real velocity : {Real{3}, Real{-3}}) {
        linalg::CsrMatrix<double, Exec> matrix(a.assembly.pattern()); linalg::Vector<double, Exec> rhs(matrix.distribution());
        const auto target = transport::assembly::make_system_view(matrix, rhs, a.assembly, exec);
        Kokkos::deep_copy(exec, target.values, 0.0); Kokkos::deep_copy(exec, target.rhs, 0.0);
        boundary.finalize();
        status.begin_async(); convection.add_system_async(target, boundary, status, VelocityFlux{velocity});
        (void)status.check(); matrix.commit(); rhs.commit();
        const auto values = snapshot(matrix.read_values(exec), exec); matrix.commit();
        const auto b = snapshot(Kokkos::subview(rhs.read(exec), Kokkos::ALL(), 0), exec); rhs.commit();
        for (std::size_t i = 0; i < diagonal.extent(0); ++i) {
            near(values(diagonal(i)), 3.0, 0.0, "Upwind diagonal sign");
            const bool inflow = velocity > 0 ? f.first+static_cast<int>(i) == 0 : f.first+static_cast<int>(i)+1 == f.total;
            near(b(i), inflow ? (velocity > 0 ? 6.0 : 21.0) : 0.0, 0.0, "Inflow RHS");
        }
        for (LocalIndex face = 0; face < f.host.n_inner_faces; ++face) {
            const auto k = static_cast<std::size_t>(face);
            const double m = static_cast<double>(velocity*f.host.face_normal_x[k]);
            near(values(owner(k)), m < 0 ? m : 0.0, 0.0, "Owner off-diagonal sign");
            if (face < f.host.n_internal_faces)
                near(values(neighbour(k)), m > 0 ? -m : 0.0, 0.0, "Neighbour off-diagonal sign");
        }
        Kokkos::View<double*, Space> residual("upwind residual", f.host.n_own);
        Kokkos::deep_copy(exec, residual, 0.0);
        status.begin_async(); convection.add_residual_async(input.values.view().component(1), residual, boundary, status, VelocityFlux{velocity});
        (void)status.check();
        compare_system_residual(matrix, rhs, input.values.view().component(1), residual, exec);
    }
}

/// @brief Checks affine deferred correction, matrix invariance and correction-only RHS updates.
template<class R = double, class Layout = Kokkos::LayoutLeft, class Scheme>
void affine_scheme(const Exec& exec, Scheme scheme)
{
    const auto comm = mpi::CommView::world(); auto f = bar(comm);
    f.host.face_centroid_y.assign(static_cast<std::size_t>(f.host.n_faces), static_cast<GeometryReal>(0.2));
    Attached a(f, comm, exec); krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);
    cv::ConvectionOperator convection(a.plan); ts::AssemblyStatus<Exec> status(exec); Inputs<R,Layout> input(a, exec);
    const rec::StencilData<Space, Real> stencil(a.plan.mesh_view());
    const auto slopes = input.slopes();
    const auto reconstruction = cv::make_reconstruction(
        test::mesh_traces(stencil, scheme(slopes), rec::Linear{slopes}), input.packed_values(), 1);
    const double tolerance = std::is_same_v<R,float> ? 3e-6 : 2e-11;
    for (const Real velocity : {Real{3}, Real{-3}}) {
        // Deliberately wrong outflow values expose accidental use of a non-inflow boundary.
        conditions(boundary, velocity > 0 ? static_cast<Real>(2.06) : Real{900},
            velocity < 0 ? static_cast<Real>(2.06)+Real{2}*static_cast<Real>(f.total) : Real{-900});
        linalg::CsrMatrix<double,Exec> base(a.assembly.pattern()), matrix(a.assembly.pattern());
        linalg::Vector<double,Exec> base_rhs(base.distribution()), rhs(matrix.distribution());
        const auto plain = transport::assembly::make_system_view(base, base_rhs, a.assembly, exec);
        const auto target = transport::assembly::make_system_view(matrix, rhs, a.assembly, exec);
        Kokkos::deep_copy(exec, plain.values, 0.0); Kokkos::deep_copy(exec, plain.rhs, 0.0);
        Kokkos::deep_copy(exec, target.values, 0.0); Kokkos::deep_copy(exec, target.rhs, 0.0);
        status.begin_async();
        boundary.finalize();
        convection.add_system_async(plain, boundary, status, VelocityFlux{velocity});
        convection.add_system_async(target, boundary, status, VelocityFlux{velocity}, reconstruction);
        (void)status.check(); base.commit(); base_rhs.commit(); matrix.commit(); rhs.commit();

        // Reconstruction changes only the explicit RHS; compare all implicit coefficients directly.
        const auto a0 = snapshot(base.read_values(exec), exec); base.commit();
        const auto a1 = snapshot(matrix.read_values(exec), exec); matrix.commit();
        for (std::size_t i = 0; i < a0.extent(0); ++i) near(a0(i), a1(i), 0.0, "Reconstruction changed the upwind matrix");
        Kokkos::View<double*,Space> residual("affine residual", f.host.n_own);
        Kokkos::deep_copy(exec, residual, 0.0); status.begin_async();
        convection.add_residual_async(input.values.view().component(1), residual, boundary, status, VelocityFlux{velocity}, reconstruction);
        (void)status.check();
        compare_system_residual(matrix, rhs, input.values.view().component(1), residual, exec, tolerance);
        const auto h = snapshot(residual, exec);
        for (LocalIndex i = 0; i < f.host.n_own; ++i)
            near(h(static_cast<std::size_t>(i)), -2.0*static_cast<double>(velocity), tolerance, "Skew affine convective divergence");

        // Reapply only the deferred correction and check both the matrix revision and output tail.
        const auto revision = matrix.revision();
        Kokkos::View<double*,Space> corrected("correction only", f.host.n_own+2);
        Kokkos::deep_copy(exec, corrected, 17.0);
        const auto prefix = Kokkos::subview(corrected, std::pair<std::size_t,std::size_t>{0,static_cast<std::size_t>(f.host.n_own)});
        Kokkos::deep_copy(exec, prefix, Kokkos::subview(base_rhs.read(exec), Kokkos::ALL(), 0)); base_rhs.commit();
        status.begin_async(); convection.add_correction_async(prefix, boundary, status, VelocityFlux{velocity}, reconstruction); (void)status.check();
        const auto hc = snapshot(corrected, exec);
        const auto hb = snapshot(Kokkos::subview(rhs.read(exec), Kokkos::ALL(), 0), exec); rhs.commit();
        for (std::size_t i = 0; i < hb.extent(0); ++i) near(hc(i), hb(i), tolerance, "Correction-only RHS differs from full assembly");
        near(hc(static_cast<std::size_t>(f.host.n_own)), 17.0, 0.0, "Correction overwrote output tail");
        check(matrix.revision() == revision, "Correction-only update touched matrix revision");
    }
}

/// @brief Checks linear upwind reconstruction in the native algebra path.
void linear(const Exec& e) { affine_scheme(e, [](auto slopes) { return rec::Linear{slopes}; }); }

/// @brief Checks TVD reconstruction in the native algebra path.
void tvd(const Exec& e) { affine_scheme(e, [](auto slopes) { return rec::Tvd{slopes}; }); }

/// @brief Checks MUSCL-kappa reconstruction in the native algebra path.
void muscl(const Exec& e) { affine_scheme(e, [](auto slopes) { return rec::MusclKappa{slopes}; }); }

/// @brief Checks float/AoS fields and strided components with TVD reconstruction.
void strided_float(const Exec& e) { affine_scheme<float, Kokkos::LayoutRight>(e, [](auto slopes) { return rec::Tvd{slopes}; }); }

/// @brief Checks zero limiter factors recover first order without reading invalid gradients.
void limiting(const Exec& exec)
{
    const auto comm = mpi::CommView::world(); const auto f = bar(comm); Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout); conditions(boundary);
    cv::ConvectionOperator convection(a.plan); ts::AssemblyStatus<Exec> status(exec); Inputs input(a,exec);
    input.factors.fill_async(exec,0.0); input.gradients.fill_async(exec,Kokkos::quiet_NaN_v<double>);
    const rec::StencilData<Space, Real> stencil(a.plan.mesh_view());
    const auto traces = test::mesh_traces(stencil, rec::Tvd{input.slopes()}, rec::Linear{input.slopes()});
    const auto reconstruction = cv::make_reconstruction(rec::limited(traces, input.limiter()), input.packed_values(), 1);
    Kokkos::View<double*,Space> plain("plain",f.host.n_own),limited("limited",f.host.n_own);
    Kokkos::deep_copy(exec,plain,0.0);Kokkos::deep_copy(exec,limited,0.0);
    status.begin_async();
    boundary.finalize();
    convection.add_residual_async(input.values.view().component(1),plain,boundary,status,VelocityFlux{});
    convection.add_residual_async(input.values.view().component(1),limited,boundary,status,VelocityFlux{},reconstruction);
    (void)status.check();
    const auto hp=snapshot(plain,exec),hl=snapshot(limited,exec);
    for(std::size_t i=0;i<hp.extent(0);++i)near(hp(i),hl(i),0.0,"Zero limiter did not recover upwind without gradient reads");
}

/// @brief Poisons reconstructed increments to expose unintended reads.
struct InvalidReconstruction {
    template<class R> KOKKOS_INLINE_FUNCTION R interior(const cv::InteriorFaceContext<R>&,bool) const { return Kokkos::quiet_NaN_v<R>; }
    template<class R> KOKKOS_INLINE_FUNCTION R boundary(const boundary::FaceContext<R>&) const { return Kokkos::quiet_NaN_v<R>; }
};

/// @brief Checks zero flux leaves residuals unchanged and ignores poisoned unused data.
void zero_flux(const Exec& exec)
{
    const auto comm=mpi::CommView::world();const auto f=bar(comm);Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);boundary.set(0,bc::FixedFlux<Real>{1});boundary.set(1,bc::NormalGradient<Real>{1});
    cv::ConvectionOperator convection(a.plan);ts::AssemblyStatus<Exec> status(exec);
    Kokkos::View<double*,Space> field("poisoned field",f.host.n_cells),out("unchanged output",f.host.n_own);
    Kokkos::deep_copy(exec,field,Kokkos::quiet_NaN_v<double>);Kokkos::deep_copy(exec,out,7.0);
    linalg::CsrMatrix<double,Exec> matrix(a.assembly.pattern());linalg::Vector<double,Exec> rhs(matrix.distribution());
    const auto target=transport::assembly::make_system_view(matrix,rhs,a.assembly,exec);
    Kokkos::deep_copy(exec,target.values,0.0);Kokkos::deep_copy(exec,target.rhs,0.0);
    status.begin_async();
    boundary.finalize();
    convection.add_system_async(target,boundary,status,cv::UniformMassFlux<>{0},InvalidReconstruction{});
    convection.add_residual_async(field,out,boundary,status,cv::UniformMassFlux<>{0},InvalidReconstruction{});
    convection.add_correction_async(out,boundary,status,cv::UniformMassFlux<>{0},InvalidReconstruction{});
    (void)status.check();matrix.commit();rhs.commit();
    const auto h=snapshot(out,exec);for(std::size_t i=0;i<h.extent(0);++i)near(h(i),7.0,0.0,"Zero flux read unused data or modified residual");
}

/// @brief Supplies a face mass flux depending on evaluation time.
struct TimedFlux {
    template<class C>KOKKOS_INLINE_FUNCTION Real operator()(const C& c)const{return (Real{1}+c.time)*c.nx*c.area;}
};

/// @brief Supplies an analytic inflow value depending on evaluation time.
struct TimedInflow {
    template<class C,class Condition>KOKKOS_INLINE_FUNCTION Real operator()(const C& c,const Condition&)const{return Real{2}+c.time+c.x;}
};

/// @brief Uses a prescribed profile where available and a time-dependent fallback otherwise.
struct ProfileOrTimedInflow {
    template<class C, class Condition>
    KOKKOS_INLINE_FUNCTION Real operator()(const C& c, const Condition& condition) const
    {
        if constexpr (bc::is_fixed_value<Condition>) return cv::FixedValueInflow{}(c, condition);
        else return TimedInflow{}(c, condition);
    }
};

/// @brief Checks time-dependent mass-flux and inflow callbacks against system/residual agreement.
void inflow(const Exec& exec)
{
    const auto comm=mpi::CommView::world();const auto f=bar(comm);Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);boundary.set(0,bc::FixedFlux<Real>{10});boundary.set(1,bc::NormalGradient<Real>{20});
    cv::ConvectionOperator convection(a.plan);ts::AssemblyStatus<Exec> status(exec);Inputs input(a,exec);
    linalg::CsrMatrix<double,Exec> matrix(a.assembly.pattern());linalg::Vector<double,Exec> rhs(matrix.distribution());
    const auto target=transport::assembly::make_system_view(matrix,rhs,a.assembly,exec);
    Kokkos::deep_copy(exec,target.values,0.0);Kokkos::deep_copy(exec,target.rhs,0.0);status.begin_async();
    boundary.finalize();
    convection.add_system_async(target,boundary,status,TimedFlux{},cv::NoReconstruction{},TimedInflow{},Real{2});
    (void)status.check();matrix.commit();rhs.commit();
    Kokkos::View<double*,Space> residual("custom inflow residual",f.host.n_own);Kokkos::deep_copy(exec,residual,0.0);status.begin_async();
    convection.add_residual_async(input.values.view().component(1),residual,boundary,status,TimedFlux{},cv::NoReconstruction{},TimedInflow{},Real{2});
    (void)status.check();compare_system_residual(matrix,rhs,input.values.view().component(1),residual,exec);
    const auto hb=snapshot(Kokkos::subview(rhs.read(exec),Kokkos::ALL(),0),exec);rhs.commit();
    if(f.host.n_own>0&&f.first==0)near(hb(0),12.0,0.0,"Time-dependent inflow callback was not used");
}

/// @brief Checks strided per-face flux/inflow arrays and reversed flow direction.
void face_inputs(const Exec& exec)
{
    const auto comm=mpi::CommView::world();const auto f=bar(comm);Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);
    boundary.set(0,bc::FixedFlux<Real>{10});boundary.set(1,bc::NormalGradient<Real>{20});
    cv::ConvectionOperator convection(a.plan);ts::AssemblyStatus<Exec> status(exec);Inputs input(a,exec);
    Kokkos::View<double**,Kokkos::LayoutRight,Space> storage("strided face inputs",f.host.n_faces,3);
    const auto mesh=a.mesh.view();

    Kokkos::View<double*,Space> left("left profile",1),right("right profile",1);
    set_profile(boundary,0,left);set_profile(boundary,1,right);
    for(const Real velocity:{Real{3},Real{-3}}){
        Kokkos::deep_copy(exec,left,velocity>0?4.0:Kokkos::quiet_NaN_v<double>);
        Kokkos::deep_copy(exec,right,velocity<0?4.0:Kokkos::quiet_NaN_v<double>);
        Kokkos::parallel_for("test/face_input_values",Kokkos::RangePolicy<Exec>(exec,0,f.host.n_faces),
            KOKKOS_LAMBDA(LocalIndex face){
                const auto k=static_cast<std::size_t>(face);
                const double mass=static_cast<double>(velocity*mesh.geometry.face_normal_x(k));
                storage(k,0)=mass;
                storage(k,1)=23.0;
                storage(k,2)=19.0;
            });
        const auto flux=cv::FaceMassFlux{Kokkos::subview(storage,Kokkos::ALL(),0)};
        linalg::CsrMatrix<double,Exec> matrix(a.assembly.pattern());linalg::Vector<double,Exec> rhs(matrix.distribution());
        const auto target=transport::assembly::make_system_view(matrix,rhs,a.assembly,exec);
        Kokkos::deep_copy(exec,target.values,0.0);Kokkos::deep_copy(exec,target.rhs,0.0);status.begin_async();
        boundary.finalize();
        convection.add_system_async(target,boundary,status,flux,cv::NoReconstruction{},cv::FixedValueInflow{});
        (void)status.check();matrix.commit();rhs.commit();
        Kokkos::View<double*,Space> residual("face input residual",f.host.n_own);
        Kokkos::deep_copy(exec,residual,0.0);status.begin_async();
        convection.add_residual_async(input.values.view().component(1),residual,boundary,status,flux,cv::NoReconstruction{},cv::FixedValueInflow{});
        (void)status.check();compare_system_residual(matrix,rhs,input.values.view().component(1),residual,exec);
        const auto hb=snapshot(Kokkos::subview(rhs.read(exec),Kokkos::ALL(),0),exec);rhs.commit();
        for(std::size_t i=0;i<hb.extent(0);++i){
            const bool inlet=velocity>0 ? f.first+static_cast<int>(i)==0 : f.first+static_cast<int>(i)+1==f.total;
            near(hb(i),inlet?12.0:0.0,0.0,"Strided inflow input or flow reversal failed");
        }
    }
}

/// @brief Forces inward physical-boundary flux to test each inflow value path.
struct BoundaryInwardFlux {
    template<class C>
    KOKKOS_INLINE_FUNCTION Real operator()(const C& c) const
    {
        if constexpr (requires { c.neighbour; }) return Real{0};
        else return Real{-2}*c.area;
    }
};

/// @brief Checks prescribed patch-profile assembly against explicit RHS values and direct residuals.
template<class Inflow,class Flux>
void profile_system(const Attached& a,Boundary& boundary,const Inflow& inflows,Flux flux,
    std::array<double,3> expected,const Exec& exec,Real time=0)
{
    const auto comm=mpi::CommView::world();
    check(comm.size()==1,"Patch-profile fixture requires one rank");
    cv::ConvectionOperator convection(a.plan);ts::AssemblyStatus<Exec> status(exec);
    linalg::CsrMatrix<double,Exec> matrix(a.assembly.pattern());linalg::Vector<double,Exec> rhs(matrix.distribution());
    const auto target=transport::assembly::make_system_view(matrix,rhs,a.assembly,exec);
    Kokkos::deep_copy(exec,target.values,0.0);Kokkos::deep_copy(exec,target.rhs,0.0);status.begin_async();
    boundary.finalize();
    convection.add_system_async(target,boundary,status,flux,cv::NoReconstruction{},inflows,time);
    (void)status.check();matrix.commit();rhs.commit();
    const auto b=snapshot(Kokkos::subview(rhs.read(exec),Kokkos::ALL(),0),exec);rhs.commit();
    for(std::size_t i=0;i<expected.size();++i)near(b(i),expected[i],2e-11,"Boundary profile selected the wrong patch, index, stride or callback");
    Kokkos::View<double*,Space> field("profile field",a.mesh.view().sizes.n_cells),residual("profile residual",3);
    Kokkos::deep_copy(exec,field,3.0);Kokkos::deep_copy(exec,residual,0.0);status.begin_async();
    convection.add_residual_async(field,residual,boundary,status,flux,cv::NoReconstruction{},inflows,time);
    (void)status.check();compare_system_residual(matrix,rhs,field,residual,exec);
}

/// @brief Checks patch-local indexing, strides and updates to borrowed inflow arrays.
void patch_profiles(const Exec& exec)
{
    const auto comm=mpi::CommView::world();const auto f=bar(comm,false,false,false,4);Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);conditions(boundary,2,7);
    Kokkos::View<float**,Kokkos::LayoutRight,Space> storage("strided patch profile",4,2);
    Kokkos::View<double*,Space> right("right patch profile",4),replacement("replacement profile",4);
    auto hl=Kokkos::create_mirror(storage);auto hr=Kokkos::create_mirror(right);
    for(std::size_t i=0;i<4;++i){hl(i,0)=999;hl(i,1)=static_cast<float>(i+1);hr(i)=10.0*static_cast<double>(i+1);}
    Kokkos::deep_copy(exec,storage,hl);Kokkos::deep_copy(exec,right,hr);Kokkos::deep_copy(exec,replacement,6.0);
    using Left=Kokkos::View<const float*,Kokkos::LayoutStride,Space,Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const Left left=Kokkos::subview(storage,Kokkos::ALL(),1);
    const Kokkos::View<const double*,Space> readonly_right=right;
    set_profile(boundary,0,left);set_profile(boundary,1,readonly_right);
    profile_system(a,boundary,cv::FixedValueInflow{},VelocityFlux{3},{7.5,0,0},exec);
    profile_system(a,boundary,cv::FixedValueInflow{},VelocityFlux{-3},{0,0,75},exec);
    profile_system(a,boundary,cv::FixedValueInflow{},BoundaryInwardFlux{},{5,0,50},exec);

    // Registered views are borrowed: changes to their data are visible without set().
    Kokkos::deep_copy(exec,right,30.0);
    profile_system(a,boundary,cv::FixedValueInflow{},BoundaryInwardFlux{},{5,0,60},exec);
    set_profile(boundary,0,replacement);
    profile_system(a,boundary,cv::FixedValueInflow{},BoundaryInwardFlux{},{12,0,60},exec);
    boundary.set(0,bc::FixedValue<Real>{2});
    profile_system(a,boundary,cv::FixedValueInflow{},BoundaryInwardFlux{},{4,0,60},exec);
    boundary.set(1,bc::FixedValue<Real>{7});
    profile_system(a,boundary,cv::FixedValueInflow{},BoundaryInwardFlux{},{4,0,14},exec);
}

/// @brief Checks callback fallback when a boundary condition supplies no fixed inflow value.
void profile_fallback(const Exec& exec)
{
    const auto comm=mpi::CommView::world();const auto f=bar(comm,false,false,false,4);Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);
    boundary.set(0,bc::NormalGradient<Real>{0});boundary.set(1,bc::FixedFlux<Real>{0});
    Kokkos::View<double*,Space> left("profile with analytic fallback",4);Kokkos::deep_copy(exec,left,10.0);
    set_profile(boundary,0,left);
    profile_system(a,boundary,ProfileOrTimedInflow{},BoundaryInwardFlux{},{20,0,14},exec,Real{2});
    boundary.set(0,bc::NormalGradient<Real>{0});
    profile_system(a,boundary,ProfileOrTimedInflow{},BoundaryInwardFlux{},{8,0,14},exec,Real{2});
}

/// @brief Checks inflow profile routing for unlabelled physical faces.
void profile_unlabelled(const Exec& exec)
{
    const auto comm=mpi::CommView::world();auto f=bar(comm,false,false,false,4);
    for(auto& id:f.host.face_patch)if(id==1)id=-1;
    f.host.n_labeled_bfaces_g=4;
    Attached a(f,comm,exec);krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);conditions(boundary,2,7);
    boundary.set_unlabelled(bc::NormalGradient<Real>{0});
    Kokkos::View<double*,Space> values("unlabelled patch profile",4);auto h=Kokkos::create_mirror(values);
    for(std::size_t i=0;i<4;++i)h(i)=10.0*static_cast<double>(i+1);
    Kokkos::deep_copy(exec,values,h);
    set_unlabelled_profile(boundary,values);
    profile_system(a,boundary,cv::FixedValueInflow{},BoundaryInwardFlux{},{4,0,50},exec);
    boundary.set_unlabelled(bc::FixedValue<Real>{9});
    profile_system(a,boundary,cv::FixedValueInflow{},BoundaryInwardFlux{},{4,0,18},exec);
}

/// @brief Checks conservative transport retains the constant-field mass-flux divergence term.
void divergent(const Exec& exec)
{
    const auto comm=mpi::CommView::world();const auto f=bar(comm);Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);conditions(boundary,3,3);
    cv::ConvectionOperator convection(a.plan);ts::AssemblyStatus<Exec> status(exec);
    Kokkos::View<double*,Space> field("constant",f.host.n_cells),out("divergent residual",f.host.n_own);
    Kokkos::deep_copy(exec,field,3.0);Kokkos::deep_copy(exec,out,0.0);status.begin_async();
    boundary.finalize();
    convection.add_residual_async(field,out,boundary,status,DivergentFlux{});(void)status.check();
    const auto h=snapshot(out,exec);for(std::size_t i=0;i<h.extent(0);++i)near(h(i),-3.0,1e-12,"Conservative transport incorrectly removed phi*div(mass flux)");
    Kokkos::deep_copy(exec,out,0.0);status.begin_async();convection.add_residual_async(field,out,boundary,status,VelocityFlux{3});(void)status.check();
    const auto hc=snapshot(out,exec);for(std::size_t i=0;i<hc.extent(0);++i)near(hc(i),0.0,0.0,"Constant field changed under divergence-free mass flux");
}

/// @brief Checks convection assembly into one selected block-matrix equation.
void bsr(const Exec& exec)
{
    const auto comm=mpi::CommView::world();const auto f=bar(comm);Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);conditions(boundary,2,Real{-999});
    cv::ConvectionOperator convection(a.plan);ts::AssemblyStatus<Exec> status(exec);Inputs<float,Kokkos::LayoutRight> input(a,exec);
    const rec::StencilData<Space, Real> stencil(a.plan.mesh_view());
    const auto reconstruction = cv::make_reconstruction(test::mesh_traces(stencil, rec::Linear{input.slopes()}), input.packed_values(), 1);
    linalg::BsrMatrix<double,Exec> matrix(a.assembly.pattern(),3);linalg::Vector<double,Exec> rhs(matrix.distribution());
    Kokkos::deep_copy(exec,matrix.overwrite_blocks(exec),0.0);Kokkos::deep_copy(exec,rhs.overwrite(exec),0.0);
    const auto target=transport::assembly::make_system_view(matrix,rhs,a.assembly,exec,1);
    boundary.finalize();
    status.begin_async();convection.add_system_async(target,boundary,status,VelocityFlux{3},reconstruction);(void)status.check();matrix.commit();rhs.commit();
    Kokkos::View<double*,Space> residual("bsr residual",f.host.n_own);Kokkos::deep_copy(exec,residual,0.0);status.begin_async();
    convection.add_residual_async(input.values.view().component(1),residual,boundary,status,VelocityFlux{3},reconstruction);(void)status.check();
    compare_system_residual(matrix,rhs,input.values.view().component(1),residual,exec,3e-6,1);
    const auto values=snapshot(matrix.read_blocks(exec),exec);matrix.commit();
    for(std::size_t i=0;i<values.extent(0);++i)for(int r=0;r<3;++r)for(int c=0;c<3;++c)
        if(r!=1||c!=1)near(values(i,r,c),0.0,0.0,"Convection modified another BSR component");
}

/// @brief Checks repeated convection contributions preserve existing matrix/RHS values.
void additive(const Exec& exec)
{
    const auto comm=mpi::CommView::world();const auto f=bar(comm,true);Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);conditions(boundary);
    cv::ConvectionOperator convection(a.plan);ts::AssemblyStatus<Exec> status(exec);
    linalg::CsrMatrix<double,Exec> matrix(a.assembly.pattern());linalg::Vector<double,Exec> rhs(matrix.distribution());
    const auto target=transport::assembly::make_system_view(matrix,rhs,a.assembly,exec);
    Kokkos::deep_copy(exec,target.values,4.0);Kokkos::deep_copy(exec,target.rhs,5.0);
    boundary.finalize();
    status.begin_async();convection.add_system_async(target,boundary,status,VelocityFlux{3});convection.add_system_async(target,boundary,status,VelocityFlux{3});(void)status.check();
    matrix.commit();rhs.commit();const auto v=snapshot(matrix.read_values(exec),exec);matrix.commit();
    const auto d=snapshot(a.assembly.entry_map().diagonal,exec);
    for(std::size_t i=0;i<d.extent(0);++i)near(v(d(i)),10.0,0.0,"Convection cleared an existing coefficient or miscounted duplicate faces");
    const auto hb=snapshot(Kokkos::subview(rhs.read(exec),Kokkos::ALL(),0),exec);rhs.commit();
    for(std::size_t i=0;i<hb.extent(0);++i)near(hb(i),f.first+static_cast<int>(i)==0?17.0:5.0,0.0,"Convection cleared the existing RHS");
}

/// @brief Supplies explicit polynomial stencils for independent cell-average QUICK checks.
struct QuickStencil {
    mesh::device::MeshView<Space> mesh;
    KOKKOS_INLINE_FUNCTION auto side(std::size_t cell,std::size_t face)const
    {
        const auto other=cell==0?std::size_t{1}:std::size_t{0};
        const auto last=std::size_t{3}-cell-other;
        const Kokkos::Array<std::size_t,3> samples{other,cell,last};
        const auto& g=mesh.geometry;
        return rec::cell_average_quick_stencil(samples,
            Kokkos::Array<double,3>{g.cell_centroid_x(other),g.cell_centroid_x(cell),g.cell_centroid_x(last)},
            Kokkos::Array<double,3>{1.0/12,1.0/12,1.0/12},static_cast<double>(g.face_centroid_x(face)));
    }
    KOKKOS_INLINE_FUNCTION auto inner_side(rec::NoStencilData, rec::FacePoint<> point, rec::FaceSide which) const {
        const auto cell = which == rec::FaceSide::Owner ? mesh.connectivity.face_owner(point.face)
                                                       : mesh.connectivity.face_neigh(point.face);
        return side(static_cast<std::size_t>(cell), point.face);
    }
    KOKKOS_INLINE_FUNCTION auto boundary_side(rec::NoStencilData, rec::FacePoint<> point) const {
        return side(static_cast<std::size_t>(mesh.connectivity.face_owner(point.face)), point.face);
    }
    rec::StencilExtents inner_extents(rec::NoStencilData) const { return {3, 3}; }
    rec::StencilExtents boundary_extents(rec::NoStencilData) const { return {3, 3}; }
};

/// @brief Supplies known polynomial Hessians for exact quadratic advection.
struct Hessians {
    KOKKOS_INLINE_FUNCTION auto operator()(std::size_t,std::size_t)const{return rec::SymmetricTensor<double>{2,0,0,0,0,0};}
};

/// @brief Supplies analytic cell moments for the quadratic cell-average correction.
struct Moments {
    KOKKOS_INLINE_FUNCTION auto operator()(std::size_t)const{return rec::SymmetricTensor<double>{1.0/12,0,0,0,0,0};}
};

/// @brief Checks exact quadratic cell-average advection with QUICK or Hessian reconstruction.
template<bool Quick>
void quadratic_case(const Exec& exec)
{
    const auto comm=mpi::CommView::world();const auto f=bar(comm);Attached a(f,comm,exec);
    check(comm.size()==1,"Explicit three-cell polynomial fixture is a serial case");
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);conditions(boundary,0,static_cast<Real>(f.total*f.total));
    cv::ConvectionOperator convection(a.plan);ts::AssemblyStatus<Exec> status(exec);
    Kokkos::View<double*,Space> phi("quadratic averages",f.host.n_cells),gx("quadratic gradient",f.host.n_cells),zero("zero",f.host.n_cells);
    const auto mesh=a.mesh.view();
    Kokkos::parallel_for("test/quadratic_input",Kokkos::RangePolicy<Exec>(exec,0,f.host.n_cells),KOKKOS_LAMBDA(LocalIndex cell){
        const auto i=static_cast<std::size_t>(cell);const double x=mesh.geometry.cell_centroid_x(i);
        phi(i)=x*x+1.0/12;gx(i)=2*x;zero(i)=0;
    });
    const auto reconstruction=[&]{
        const auto values = krona::fields::pack(phi);
        if constexpr (Quick) {
            const auto trace = rec::Trace{QuickStencil{mesh}, rec::Quick{}};
            return cv::make_reconstruction(rec::FaceTraces{trace, trace}, values);
        } else {
            const rec::StencilData<Space, Real> stencil(mesh);
            const auto slopes = rec::gradients(krona::fields::pack(gx), krona::fields::pack(zero), krona::fields::pack(zero));
            return cv::make_reconstruction(test::mesh_traces(stencil, rec::Quadratic{slopes, Hessians{}, Moments{}}), values);
        }
    }();
    for(const Real velocity:{Real{3},Real{-3}}){
        linalg::CsrMatrix<double,Exec> matrix(a.assembly.pattern());linalg::Vector<double,Exec> rhs(matrix.distribution());
        const auto target=transport::assembly::make_system_view(matrix,rhs,a.assembly,exec);
        Kokkos::deep_copy(exec,target.values,0.0);Kokkos::deep_copy(exec,target.rhs,0.0);status.begin_async();
        boundary.finalize();
        convection.add_system_async(target,boundary,status,VelocityFlux{velocity},reconstruction);(void)status.check();matrix.commit();rhs.commit();
        Kokkos::View<double*,Space> residual("quadratic residual",f.host.n_own);Kokkos::deep_copy(exec,residual,0.0);status.begin_async();
        convection.add_residual_async(phi,residual,boundary,status,VelocityFlux{velocity},reconstruction);(void)status.check();
        compare_system_residual(matrix,rhs,phi,residual,exec);
        const auto h=snapshot(residual,exec);
        for(std::size_t i=0;i<h.extent(0);++i)near(h(i),-2*static_cast<double>(velocity)*(static_cast<double>(i)+0.5),2e-11,"Quadratic cell-average advection is not exact");
    }
}

/// @brief Checks quadratic advection through explicit cell-average QUICK stencils.
void quick(const Exec& e){quadratic_case<true>(e);}

/// @brief Checks quadratic advection through Hessian and cell-moment descriptors.
void quadratic(const Exec& e){quadratic_case<false>(e);}

/// @brief Checks composed convection/diffusion solves while reusing a frozen matrix and linear solver.
void frozen_system(const Exec& exec)
{
    const auto comm=mpi::CommView::world();const auto f=bar(comm);Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);conditions(boundary,0,static_cast<Real>(f.total));
    mesh::device::AuxGeometryStorage<Exec> geometry(f.geometry,exec);
    df::DiffusionPlan<Exec> diffusion_plan(a.mesh.view(),a.connectivity.view(),geometry.view(),comm,exec);
    df::DiffusionOperator diffusion(diffusion_plan);cv::ConvectionOperator convection(a.plan);
    transport::balance::SourceOperator source(a.mesh.view(),exec);ts::AssemblyStatus<Exec> status(exec);
    const auto law=transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{Real{0.5}}};
    Inputs input(a,exec);input.values.fill_async(exec,0.0);input.gradients.fill_async(exec,0.0);
    const rec::StencilData<Space, Real> stencil(a.plan.mesh_view());
    const auto reconstruction = cv::make_reconstruction(test::mesh_traces(stencil, rec::Linear{input.slopes()}), input.packed_values());
    linalg::CsrMatrix<double,Exec> matrix(a.assembly.pattern());linalg::Vector<double,Exec> rhs(matrix.distribution()),x(matrix.distribution());
    const auto target=transport::assembly::make_system_view(matrix,rhs,a.assembly,exec);
    Kokkos::deep_copy(exec,target.values,0.0);Kokkos::deep_copy(exec,target.rhs,0.0);status.begin_async();
    boundary.finalize();
    diffusion.add_system_async(target,boundary,status,law);
    convection.add_system_async(target,boundary,status,VelocityFlux{});
    source.add_async(target.rhs,status,transport::balance::UniformSource<Real>{1});
    const auto report = status.check();
    const bool has_anchor = mpi::allreduce<mpi::Reduction::logical_or>(comm, ts::has_local_diffusion_anchor(report));
    check(has_anchor, "Convection lost the preceding diffusion anchor");
    matrix.commit(); rhs.commit();
    const auto revision=matrix.revision();
    Kokkos::View<double*,Space> base_rhs("base combined RHS",f.host.n_own);
    Kokkos::deep_copy(exec,base_rhs,Kokkos::subview(rhs.read(exec),Kokkos::ALL(),0));rhs.commit();
    linalg::SolverOptions options;options.method="GMRES";options.relative_tolerance=1e-12;options.preconditioner="RELAXATION";

    // This fixture deliberately uses double algebra; vary transport compute precision independently.
    linalg::Solver<decltype(matrix),double> linear_solver(matrix,options);
    for(int iteration=0;iteration<2;++iteration){
        if(iteration==1){
            const auto gradients=input.gradients.view();
            Kokkos::parallel_for("test/frozen_external_gradient",Kokkos::RangePolicy<Exec>(exec,0,f.host.n_cells),
                KOKKOS_LAMBDA(LocalIndex cell){gradients(static_cast<std::size_t>(cell),0)=1;});
        }
        const auto b=Kokkos::subview(rhs.overwrite(exec),Kokkos::ALL(),0);Kokkos::deep_copy(exec,b,base_rhs);
        status.begin_async();convection.add_correction_async(b,boundary,status,VelocityFlux{},reconstruction);(void)status.check();rhs.commit();
        x.copy_from_component(input.values.view().component(0),exec);x.commit();
        check(linear_solver.solve(rhs,x).converged,"Combined convection-diffusion solve failed");
        x.copy_to_component(input.values.view().component(0),exec);x.commit();
        check(matrix.revision()==revision,"Frozen convection correction rebuilt the matrix");
    }
    const auto h=snapshot(input.values.view().component(0),exec);
    for(LocalIndex i=0;i<f.host.n_own;++i)near(h(static_cast<std::size_t>(i)),static_cast<double>(f.first+i)+0.5,2e-10,"Composed scalar equation lost its affine solution");
    Kokkos::View<double*,Space> residual("composed residual",f.host.n_own);Kokkos::deep_copy(exec,residual,0.0);status.begin_async();
    diffusion.add_residual_async(input.values.view().component(0),residual,boundary,status,law);
    convection.add_residual_async(input.values.view().component(0),residual,boundary,status,VelocityFlux{},reconstruction);
    source.add_async(residual,status,transport::balance::UniformSource<Real>{1});(void)status.check();
    const auto r=snapshot(residual,exec);for(std::size_t i=0;i<r.extent(0);++i)near(r(i),0.0,5e-10,"Combined convection-diffusion/source residual is nonzero");
}

/// @brief Checks halo readiness and global conservative balance with optional empty ranks.
void distributed_case(const Exec& exec,bool empty_last=false,bool globally_empty=false)
{
    const auto comm=mpi::CommView::world();const auto f=bar(comm,false,empty_last,globally_empty);Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);conditions(boundary,2,Real{2}+Real{2}*static_cast<Real>(f.total));
    Inputs<double,Kokkos::LayoutRight> input(a,exec,true);
    halo::Exchange<double,Exec> exchange(a.mesh.view(),a.mesh.halo_plan(),comm,53,exec,halo::Transfer::HostStaged);
    exchange.add_field(input.values.view());exchange.add_field(input.gradients.view());exchange.add_field(input.factors.view());exchange.prepare();exchange.exchange();
    const rec::StencilData<Space, Real> stencil(a.plan.mesh_view());
    const auto reconstruction = cv::make_reconstruction(
        test::mesh_traces(stencil, rec::Tvd{input.slopes()}, rec::Linear{input.slopes()}), input.packed_values(), 1);
    cv::ConvectionOperator convection(a.plan);ts::AssemblyStatus<Exec> status(exec);
    const auto left_range=boundary.catalog().patches()[0].range,right_range=boundary.catalog().patches()[1].range;
    Kokkos::View<double*,Space> left("distributed left profile",left_range.end-left_range.begin);
    Kokkos::View<float*,Space> right("distributed right profile",right_range.end-right_range.begin);
    Kokkos::deep_copy(exec,left,2.0);Kokkos::deep_copy(exec,right,static_cast<float>(2+2*f.total));
    set_profile(boundary,0,left);set_profile(boundary,1,right);
    linalg::CsrMatrix<double,Exec> matrix(a.assembly.pattern());linalg::Vector<double,Exec> rhs(matrix.distribution());
    const auto target=transport::assembly::make_system_view(matrix,rhs,a.assembly,exec);
    Kokkos::deep_copy(exec,target.values,0.0);Kokkos::deep_copy(exec,target.rhs,0.0);status.begin_async();
    boundary.finalize();
    convection.add_system_async(target,boundary,status,VelocityFlux{},reconstruction,cv::FixedValueInflow{});(void)status.check();matrix.commit();rhs.commit();
    Kokkos::View<double*,Space> residual("distributed convection residual",f.host.n_own);Kokkos::deep_copy(exec,residual,0.0);status.begin_async();
    convection.add_residual_async(input.values.view().component(1),residual,boundary,status,VelocityFlux{},reconstruction,cv::FixedValueInflow{});(void)status.check();
    compare_system_residual(matrix,rhs,input.values.view().component(1),residual,exec);
    const auto h=snapshot(residual,exec);double local=0,global=0;
    for(std::size_t i=0;i<h.extent(0);++i){near(h(i),-2.0,2e-11,"Incorrect interface donor or stale reconstruction ghosts");local+=h(i);}
    mpi::check(MPI_Allreduce(&local,&global,1,MPI_DOUBLE,MPI_SUM,comm.native()),"Convection conservation sum");
    near(global,-2.0*static_cast<double>(f.total),3e-10,"Internal/interface convective fluxes are not conservative");
}

/// @brief Exercises ordinary, partially empty and globally empty distributed assembly.
void distributed(const Exec& e){distributed_case(e);distributed_case(e,true);distributed_case(e,true,true);}

/// @brief Checks a globally empty distributed convection problem.
void empty(const Exec& e){distributed_case(e,true,true);}

/// @brief Identifies the individual invalid-input scenarios run by the failure wrapper.
enum class Reject { MassFlux,Inflow,ShortFlux,ShortInflow,LongInflow,UnknownPatch,ForeignRange,ProfileNan,ShortGradient,ShortFactors,Component,Reconstruction,InPlace,Pending,Overflow,Underflow,Batch,Time };

/// @brief Triggers one invalid flux, profile, reconstruction, access state or storage conversion.
void rejection(const Exec& exec,Reject which)
{
    const auto comm=mpi::CommView::world();const auto f=bar(comm);Attached a(f,comm,exec);
    krona::boundary::BoundaryLayout<Exec, Real> boundary_layout(f.host, a.mesh.view(), exec);
    Boundary boundary(boundary_layout);conditions(boundary,4,7);
    if(which==Reject::Inflow)boundary.set(0,bc::NormalGradient<Real>{0});
    cv::ConvectionOperator convection(a.plan);ts::AssemblyStatus<Exec> status(exec);Inputs input(a,exec);
    linalg::CsrMatrix<double,Exec> matrix(a.assembly.pattern());linalg::Vector<double,Exec> rhs(matrix.distribution());
    const auto target=transport::assembly::make_system_view(matrix,rhs,a.assembly,exec);
    Kokkos::deep_copy(exec,target.values,0.0);Kokkos::deep_copy(exec,target.rhs,0.0);
    if(which!=Reject::Pending)status.begin_async();
    boundary.finalize();
    if(which==Reject::MassFlux)convection.add_system_async(target,boundary,status,cv::UniformMassFlux<>{Kokkos::quiet_NaN_v<Real>});
    else if(which==Reject::ShortFlux){Kokkos::View<Real*,Space> flux("short flux",f.host.n_faces-1);convection.add_system_async(target,boundary,status,cv::FaceMassFlux{flux});}
    else if(which==Reject::ShortInflow||which==Reject::LongInflow){

        Kokkos::View<Real*,Space> values("wrong profile size",which==Reject::ShortInflow?0:2);set_profile(boundary,0,values);
    }else if(which==Reject::UnknownPatch){
        Kokkos::View<Real*,Space> values("profile",1);set_profile(boundary,2,values);
    }else if(which==Reject::ForeignRange){
        auto range=boundary.catalog().patches()[0].range; ++range.begin; ++range.end;
        Kokkos::View<Real*,Space> values("foreign range",range.end-range.begin);
        boundary.set(0,bc::fixed_value<Real>(boundary::profile::patch_values(range,values)));
    }else if(which==Reject::ProfileNan){
        Kokkos::View<Real*,Space> values("invalid profile",1);
        Kokkos::deep_copy(exec,values,Kokkos::quiet_NaN_v<Real>);set_profile(boundary,0,values);boundary.finalize();
        convection.add_system_async(target,boundary,status,VelocityFlux{},cv::NoReconstruction{},cv::FixedValueInflow{});
    }
    else if(which==Reject::ShortGradient){
        fields::FieldStorage<double,6,Exec> short_g("short gradients",static_cast<std::size_t>(f.host.n_cells-1),fields::FieldLocation::Custom,exec);
        const rec::StencilData<Space, Real> stencil(a.plan.mesh_view());
        const auto r = cv::make_reconstruction(test::mesh_traces(stencil, rec::Linear{rec::gradient_pack(short_g.view())}), input.packed_values());
        convection.add_system_async(target,boundary,status,VelocityFlux{},r);
    }else if(which==Reject::ShortFactors){
        fields::FieldStorage<double,1,Exec> short_f("short factors",static_cast<std::size_t>(f.host.n_cells-1),fields::FieldLocation::Custom,exec);
        const rec::StencilData<Space, Real> stencil(a.plan.mesh_view());
        const auto traces = test::mesh_traces(stencil, rec::Linear{input.slopes()});
        const auto r = cv::make_reconstruction(rec::limited(traces, krona::fields::pack(short_f.view())), input.packed_values());
        convection.add_system_async(target,boundary,status,VelocityFlux{},r);
    } else if (which == Reject::Component) {
        const rec::StencilData<Space, Real> stencil(a.plan.mesh_view());
        const auto r = cv::make_reconstruction(test::mesh_traces(stencil, rec::Linear{input.slopes()}), input.packed_values(), 2);
        convection.add_system_async(target, boundary, status, VelocityFlux{}, r);
    }
    else if(which==Reject::Reconstruction)convection.add_system_async(target,boundary,status,VelocityFlux{},InvalidReconstruction{});
    else if(which==Reject::InPlace)convection.add_residual_async(target.rhs,target.rhs,boundary,status,VelocityFlux{});
    else if(which==Reject::Overflow)convection.add_system_async(target,boundary,status,VelocityFlux{Kokkos::finite_max_v<Real>/Real{2}});
    else if(which==Reject::Underflow){
        cv::ConvectionPlan<Exec,double> wide_plan(a.mesh.view(),a.connectivity.view(),comm,exec);
        cv::ConvectionOperator<Exec,double> wide(wide_plan);
        linalg::CsrMatrix<float,Exec> small(a.assembly.pattern());linalg::Vector<float,Exec> small_rhs(small.distribution());
        const auto t=transport::assembly::make_system_view(small,small_rhs,a.assembly,exec);Kokkos::deep_copy(exec,t.values,0.0F);Kokkos::deep_copy(exec,t.rhs,0.0F);
        wide.add_system_async(t,boundary,status,cv::UniformMassFlux<double>{Kokkos::norm_min_v<double>});(void)status.check();small.commit();small_rhs.commit();
    }else if(which==Reject::Batch){transport::balance::SourceOperator source(a.mesh.view(),exec);source.add_async(target.rhs,status,transport::balance::UniformSource<Real>{Kokkos::quiet_NaN_v<Real>});convection.add_system_async(target,boundary,status,VelocityFlux{});}
    else if(which==Reject::Time)convection.add_system_async(target,boundary,status,VelocityFlux{},cv::NoReconstruction{},cv::FixedValueInflow{},Kokkos::quiet_NaN_v<Real>);
    else convection.add_system_async(target,boundary,status,VelocityFlux{});
    (void)status.check();matrix.commit();rhs.commit();
    check(false,"Invalid convection input was accepted");
}
#define CONVECTION_REJECT_CASE(name,reason) void name(const Exec& exec){rejection(exec,Reject::reason);}
CONVECTION_REJECT_CASE(reject_mass_flux,MassFlux)
CONVECTION_REJECT_CASE(reject_inflow,Inflow)
CONVECTION_REJECT_CASE(reject_short_flux,ShortFlux)
CONVECTION_REJECT_CASE(reject_short_inflow,ShortInflow)
CONVECTION_REJECT_CASE(reject_long_inflow,LongInflow)
CONVECTION_REJECT_CASE(reject_unknown_patch,UnknownPatch)
CONVECTION_REJECT_CASE(reject_foreign_range,ForeignRange)
CONVECTION_REJECT_CASE(reject_profile_nan,ProfileNan)
CONVECTION_REJECT_CASE(reject_short_gradient,ShortGradient)
CONVECTION_REJECT_CASE(reject_short_factors,ShortFactors)
CONVECTION_REJECT_CASE(reject_component,Component)
CONVECTION_REJECT_CASE(reject_reconstruction,Reconstruction)
CONVECTION_REJECT_CASE(reject_in_place,InPlace)
CONVECTION_REJECT_CASE(reject_pending,Pending)
CONVECTION_REJECT_CASE(reject_overflow,Overflow)
CONVECTION_REJECT_CASE(reject_underflow,Underflow)
CONVECTION_REJECT_CASE(reject_batch,Batch)
CONVECTION_REJECT_CASE(reject_time,Time)
#undef CONVECTION_REJECT_CASE

/// @brief Runs one case with scoped Tpetra initialization inside the shared runtime harness.
template<auto Function>
void with_tpetra(const Exec& exec)
{
    mpi::guarded([&] {
        const linalg::Runtime runtime(mpi::CommView::world());
        test::complete(exec,[&] { Function(exec); });
    });
}

/// @brief Dispatches an explicitly selected expected-failure case.
int reject(int argc,char** argv)
{
    const std::array cases{
        test::Case{"reject_mass_flux",with_tpetra<reject_mass_flux>},test::Case{"reject_inflow",with_tpetra<reject_inflow>},
        test::Case{"reject_short_flux",with_tpetra<reject_short_flux>},test::Case{"reject_short_inflow",with_tpetra<reject_short_inflow>},
        test::Case{"reject_long_inflow",with_tpetra<reject_long_inflow>},test::Case{"reject_unknown_patch",with_tpetra<reject_unknown_patch>},
        test::Case{"reject_foreign_range",with_tpetra<reject_foreign_range>},test::Case{"reject_profile_nan",with_tpetra<reject_profile_nan>},

        test::Case{"reject_short_gradient",with_tpetra<reject_short_gradient>},test::Case{"reject_short_factors",with_tpetra<reject_short_factors>},
        test::Case{"reject_component",with_tpetra<reject_component>},test::Case{"reject_reconstruction",with_tpetra<reject_reconstruction>},
        test::Case{"reject_in_place",with_tpetra<reject_in_place>},test::Case{"reject_pending",with_tpetra<reject_pending>},
        test::Case{"reject_overflow",with_tpetra<reject_overflow>},test::Case{"reject_underflow",with_tpetra<reject_underflow>},
        test::Case{"reject_batch",with_tpetra<reject_batch>},test::Case{"reject_time",with_tpetra<reject_time>}};
    return test::run(argc,argv,"transport.scalar.convection",cases);
}

} // namespace

/// @brief Runs successful convection cases or routes a selected contract violation.
int main(int argc,char** argv)
{
    std::setvbuf(stdout,nullptr,_IONBF,0);
    const std::array cases{
        test::Case{"upwind",with_tpetra<upwind>},test::Case{"linear",with_tpetra<linear>},test::Case{"tvd",with_tpetra<tvd>},test::Case{"muscl",with_tpetra<muscl>},
        test::Case{"strided_float",with_tpetra<strided_float>},test::Case{"limiting",with_tpetra<limiting>},test::Case{"zero_flux",with_tpetra<zero_flux>},
        test::Case{"inflow",with_tpetra<inflow>},test::Case{"face_inputs",with_tpetra<face_inputs>},
        test::Case{"patch_profiles",with_tpetra<patch_profiles>},test::Case{"profile_fallback",with_tpetra<profile_fallback>},test::Case{"profile_unlabelled",with_tpetra<profile_unlabelled>},
        test::Case{"divergent",with_tpetra<divergent>},test::Case{"bsr",with_tpetra<bsr>},test::Case{"additive",with_tpetra<additive>},
        test::Case{"quick",with_tpetra<quick>},test::Case{"quadratic",with_tpetra<quadratic>},test::Case{"frozen_system",with_tpetra<frozen_system>},test::Case{"empty",with_tpetra<empty>}};
    const std::array mpi_cases{test::Case{"distributed",with_tpetra<distributed>}};
    if(argc==2&&std::string_view(argv[1])=="distributed")return test::run(argc,argv,"transport.scalar.convection",mpi_cases);
    if(argc==2&&std::string_view(argv[1]).starts_with("reject_"))return reject(argc,argv);
    return test::run(argc,argv,"transport.scalar.convection",cases);
}
