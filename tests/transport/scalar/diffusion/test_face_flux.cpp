#include <krona/transport/scalar/diffusion/face_flux.hpp>

#include <harness/runner.hpp>
#include <transport/mesh_fixture.hpp>
#include <harness/snapshot.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using namespace krona;
namespace td = transport::scalar::diffusion;
namespace ts = transport::scalar;
namespace bc = boundary::scalar;
namespace gr = numerics::gradient;
using Exec = execution::ExecutionSpace;
using Space = typename Exec::memory_space;
using test::check;
using test::host_snapshot;

using test::transport_mesh::Fixture;
using test::transport_mesh::bar;
using test::transport_mesh::skew_grid;

static_assert(!td::needs_geometric_weight<transport::UniformCoefficient<ComputeReal>>);
static_assert(!td::needs_geometric_weight<transport::FaceCoefficient<Kokkos::View<ComputeReal*, Space>>>);
static_assert(!td::needs_geometric_weight<transport::OwnerCellCoefficient<Kokkos::View<ComputeReal*, Space>>>);
static_assert(td::needs_geometric_weight<
              transport::InterpolatedCellCoefficient<Kokkos::View<ComputeReal*, Space>, transport::HarmonicCoefficient>>);
static_assert(td::needs_geometric_weight<
              transport::InterpolatedCellCoefficient<Kokkos::View<ComputeReal*, Space>, transport::ArithmeticCoefficient>>);

/// @brief Evaluates a known affine scalar field used to verify exact flux cancellation.
template<class Real>
KOKKOS_INLINE_FUNCTION Real affine_field(Real x, Real y, Real z) {
    return Real{2} + Real(0.7) * x - Real(1.1) * y + Real(0.6) * z;
}

/// @brief Returns a deliberately negative owner slope to trigger boundary flux validation.
template<class Real>
struct NegativeSlope {
    KOKKOS_INLINE_FUNCTION bc::Relation<Real> operator()(const boundary::FaceContext<Real>&, Real) const {
        return {Real{0}, Real{0}, Real{1}, Real{0}};
    }
};

/// @brief Returns a slope that depends on the correction increment to trigger `CorrectionOnly` validation.
template<class Real>
struct CorrectionDependentSlope {
    KOKKOS_INLINE_FUNCTION bc::Relation<Real> operator()(const boundary::FaceContext<Real>&, Real increment) const {
        return {Real{0}, Real{1}, -(Real{1} + increment), Real{1}};
    }
};

/// @brief Verifies the public owner-weight and nonorthogonal-area geometry helpers.
void geometry_helpers(const Exec&) {
    const math::Vector3<double> owner_to_face{0.3, -0.2, 0.4};
    const math::Vector3<double> normal{0.8, 0.6, 0.0};
    const double height = 1.6;
    const double expected_weight = (height - owner_to_face.dot(normal)) / height;
    test::near(td::geometric_owner_weight(owner_to_face, normal, height), expected_weight, 1e-14,
               "geometric_owner_weight formula");

    const math::Vector3<double> displacement{1.5, 0.4, -0.3};
    const math::Vector3<double> scaled_normal{1.0, 0.2, 0.0};
    const double area = 2.5;
    const double proj = displacement.dot(scaled_normal);
    const auto non_ortho = td::nonorthogonal_area(displacement, scaled_normal, area, proj);
    const math::Vector3<double> expected_area =
        area * (scaled_normal - displacement * (scaled_normal.norm2() / proj));
    for (int axis = 0; axis < 3; ++axis)
        test::near(non_ortho[axis], expected_area[axis], 1e-14, "nonorthogonal_area formula with norm2");
}

/// @brief Verifies `interior_flux` with cached and uncached `StencilData` constructed without connectivity.
template<class Real>
void run_interior_flux(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    const auto f = skew_grid(comm);
    const mesh::device::MeshStorage<Exec> mesh_storage(f.host, {}, exec);
    const mesh::device::AuxGeometryStorage<Exec> geom_storage(f.geometry, exec);
    const auto mesh = mesh_storage.view();
    const auto n_inner = mesh.sizes.n_inner_faces;
    const auto n_cells = static_cast<std::size_t>(mesh.sizes.n_cells);
    const auto count = static_cast<std::size_t>(n_inner);

    Kokkos::View<Real*, Space> phi("phi", n_cells), gamma("gamma", n_cells);
    Kokkos::View<Real*, Space> gx("gx", n_cells), gy("gy", n_cells), gz("gz", n_cells);
    Kokkos::parallel_for("test/face_flux_fields", Kokkos::RangePolicy<Exec>(exec, 0, mesh.sizes.n_cells),
        KOKKOS_LAMBDA(LocalIndex cell) {
            const auto i = static_cast<std::size_t>(cell);
            const Real x = static_cast<Real>(mesh.geometry.cell_centroid_x(i));
            const Real y = static_cast<Real>(mesh.geometry.cell_centroid_y(i));
            const Real z = static_cast<Real>(mesh.geometry.cell_centroid_z(i));
            phi(i) = affine_field(x, y, z);
            gamma(i) = Real{1} + Real(0.25) * static_cast<Real>(cell);
            gx(i) = Real(0.7);
            gy(i) = Real(-1.1);
            gz(i) = Real(0.6);
        });

    const td::StencilData<Space> cached(mesh, {}, geom_storage.view());
    const td::StencilData<Space> uncached(mesh, {}, {});
    const auto correction = gr::GradientCorrection{gr::cell_gradients(gx, gy, gz)};
    const auto uniform_law = transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{Real{2}}};
    const auto harmonic_law = transport::IsotropicDiffusion{
        transport::InterpolatedCellCoefficient<Kokkos::View<Real*, Space>, transport::HarmonicCoefficient>{gamma}};
    const auto arithmetic_law = transport::IsotropicDiffusion{
        transport::InterpolatedCellCoefficient<Kokkos::View<Real*, Space>, transport::ArithmeticCoefficient>{gamma}};

    Kokkos::View<Real*, Space> a_cached("a_cached", count), c_cached("c_cached", count);
    Kokkos::View<Real*, Space> a_uncached("a_uncached", count), c_uncached("c_uncached", count);
    Kokkos::View<Real*, Space> a_harm("a_harm", count), a_arith("a_arith", count);
    Kokkos::View<Real*, Space> linear_residual("linear_residual", count);
    Kokkos::View<Real*, Space> harm_expected("harm_expected", count), arith_expected("arith_expected", count);

    ts::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    const auto flags = status.template device_flags<ts::DiagnosticGroup>(exec);
    Kokkos::parallel_for("test/interior_flux_eval", Kokkos::RangePolicy<Exec>(exec, 0, n_inner),
        KOKKOS_LAMBDA(LocalIndex face) {
            const auto i = static_cast<std::size_t>(face);
            const auto fc = td::interior_flux<Real>(cached, face, uniform_law, correction, flags, Real{0});
            const auto fu = td::interior_flux<Real>(uncached, face, uniform_law, correction, flags, Real{0});
            const auto fh = td::interior_flux<Real>(cached, face, harmonic_law, correction, flags, Real{0});
            const auto fa = td::interior_flux<Real>(uncached, face, arithmetic_law, correction, flags, Real{0});
            a_cached(i) = fc.conductance;
            c_cached(i) = fc.constant;
            a_uncached(i) = fu.conductance;
            c_uncached(i) = fu.constant;
            a_harm(i) = fh.conductance;
            a_arith(i) = fa.conductance;

            const auto metrics = cached.template interior<Real, true>(face, Real{0});
            const auto& ctx = metrics.context;
            const auto owner = static_cast<std::size_t>(ctx.owner);
            const auto neigh = static_cast<std::size_t>(ctx.neighbour);
            const Real n_dot_grad = ctx.nx * Real(0.7) + ctx.ny * Real(-1.1) + ctx.nz * Real(0.6);
            linear_residual(i) = fc.conductance * (phi(owner) - phi(neigh)) + fc.constant +
                                 Real{2} * ctx.area * n_dot_grad;

            const Real w = ctx.owner_weight;
            const Real g_o = gamma(owner), g_n = gamma(neigh);
            const Real g_h = Real{1} / ((Real{1} - w) / g_o + w / g_n);
            const Real g_a = w * g_o + (Real{1} - w) * g_n;
            harm_expected(i) = g_h * metrics.area_over_distance;
            arith_expected(i) = g_a * metrics.area_over_distance;
        });
    const auto report = status.check();
    check(!ts::has_local_diffusion_anchor(report), "interior_flux must not set HasAnchor");

    const auto tol = std::is_same_v<Real, float> ? 2e-4 : 2e-11;
    const auto ac = host_snapshot(exec, a_cached), cc = host_snapshot(exec, c_cached);
    const auto au = host_snapshot(exec, a_uncached), cu = host_snapshot(exec, c_uncached);
    const auto lr = host_snapshot(exec, linear_residual);
    const auto ah = host_snapshot(exec, a_harm), he = host_snapshot(exec, harm_expected);
    const auto aa = host_snapshot(exec, a_arith), ae = host_snapshot(exec, arith_expected);
    for (std::size_t i = 0; i < count; ++i) {
        test::near(static_cast<double>(au(i)), static_cast<double>(ac(i)), tol, "uncached conductance");
        test::near(static_cast<double>(cu(i)), static_cast<double>(cc(i)), tol, "uncached correction constant");
        test::near(static_cast<double>(lr(i)), 0.0, tol, "exact linear-field cancellation");
        test::near(static_cast<double>(ah(i)), static_cast<double>(he(i)), tol, "harmonic conductance");
        test::near(static_cast<double>(aa(i)), static_cast<double>(ae(i)), tol, "arithmetic conductance");
    }
}

/// @brief Exercises `interior_flux` in both `ComputeReal` and `float`.
void interior_flux_linear(const Exec& exec) {
    run_interior_flux<ComputeReal>(exec);
    run_interior_flux<float>(exec);
}

/// @brief Verifies `boundary_flux` relations, `CorrectionOnly`, and `HasAnchor`.
void boundary_flux_relations(const Exec& exec) {
    using Real = ComputeReal;
    const Real ox = Real(0.2), oy = Real(0.3), oz = Real(-0.1);
    const Real nx = Real(0.8), ny = Real(0.6), nz = Real(0.0);
    const Real dist = Real(0.5), area = Real(1.7);
    const Real tx = Real(0.12), ty = Real(-0.16), tz = Real(0.25);
    const Real fx = ox + dist * nx + tx;
    const Real fy = oy + dist * ny + ty;
    const Real fz = oz + dist * nz + tz;
    const Real gamma = Real(2.5);
    const Real n_dot_grad = nx * Real(0.7) + ny * Real(-1.1) + nz * Real(0.6);
    const Real phi_o = affine_field(ox, oy, oz);
    const Real phi_f = affine_field(fx, fy, fz);

    boundary::FaceContext<Real> ctx{};
    ctx.face = 0;
    ctx.owner = 0;
    ctx.x = fx; ctx.y = fy; ctx.z = fz;
    ctx.nx = nx; ctx.ny = ny; ctx.nz = nz;
    ctx.distance = dist;
    ctx.area = area;
    ctx.tx = tx; ctx.ty = ty; ctx.tz = tz;

    Kokkos::View<Real*, Space> gx("gx", 1), gy("gy", 1), gz("gz", 1);
    Kokkos::deep_copy(exec, gx, Real(0.7));
    Kokkos::deep_copy(exec, gy, Real(-1.1));
    Kokkos::deep_copy(exec, gz, Real(0.6));
    const auto correction = gr::GradientCorrection{gr::cell_gradients(gx, gy, gz)};
    const auto law = transport::IsotropicDiffusion{transport::UniformCoefficient<Real>{gamma}};
    const auto fixed_value = bc::FixedValue<Real>{phi_f};
    const auto neumann = bc::NormalGradient<Real>{n_dot_grad};
    const auto fixed_flux = bc::FixedFlux<Real>{-gamma * n_dot_grad};

    Kokkos::View<td::AffineFlux<Real>*, Space> out("boundary_flux_out", 6);
    ts::AssemblyStatus<Exec> status(exec);

    // FixedValue must set HasAnchor and cancel the linear gradient exactly.
    status.begin_async();
    auto flags = status.template device_flags<ts::DiagnosticGroup>(exec);
    Kokkos::parallel_for("test/bf_dirichlet", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(LocalIndex) {
        out(0) = td::boundary_flux(ctx, fixed_value, law, correction, flags);
        out(1) = td::boundary_flux(ctx, fixed_value, law, gr::NoCorrection{}, flags);
    });
    const auto dirichlet_report = status.check();
    check(ts::has_local_diffusion_anchor(dirichlet_report), "FixedValue must set HasAnchor");

    // CorrectionOnly must not set HasAnchor and must isolate the tangential correction delta.
    status.begin_async();
    flags = status.template device_flags<ts::DiagnosticGroup>(exec);
    Kokkos::parallel_for("test/bf_corr_only", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(LocalIndex) {
        out(2) = td::boundary_flux<true>(ctx, fixed_value, law, correction, flags);
    });
    const auto corr_report = status.check();
    check(!ts::has_local_diffusion_anchor(corr_report), "CorrectionOnly must not set HasAnchor");

    // NormalGradient and FixedFlux must not set HasAnchor.
    status.begin_async();
    flags = status.template device_flags<ts::DiagnosticGroup>(exec);
    Kokkos::parallel_for("test/bf_neumann_flux", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(LocalIndex) {
        out(3) = td::boundary_flux(ctx, neumann, law, correction, flags);
        out(4) = td::boundary_flux<true>(ctx, neumann, law, correction, flags);
        out(5) = td::boundary_flux(ctx, fixed_flux, law, correction, flags);
    });
    const auto neumann_report = status.check();
    check(!ts::has_local_diffusion_anchor(neumann_report), "NormalGradient and FixedFlux must not set HasAnchor");

    const auto res = host_snapshot(exec, out);
    const double expected_flux = static_cast<double>(-gamma * area * n_dot_grad);
    const double tol = 2e-12;
    test::near(static_cast<double>(res(0).owner * phi_o + res(0).constant), expected_flux, tol,
               "FixedValue exact linear outward flux");
    test::near(static_cast<double>(res(2).owner), 0.0, 0.0, "CorrectionOnly owner coefficient");
    test::near(static_cast<double>(res(2).constant),
               static_cast<double>(res(0).constant - res(1).constant), tol,
               "CorrectionOnly constant delta");
    test::near(static_cast<double>(res(3).owner), 0.0, 0.0, "NormalGradient owner coefficient");
    test::near(static_cast<double>(res(3).constant), expected_flux, tol, "NormalGradient outward flux");
    test::near(static_cast<double>(res(4).owner), 0.0, 0.0, "NormalGradient CorrectionOnly owner");
    test::near(static_cast<double>(res(4).constant), 0.0, tol, "NormalGradient CorrectionOnly constant");
    test::near(static_cast<double>(res(5).owner), 0.0, 0.0, "FixedFlux owner coefficient");
    test::near(static_cast<double>(res(5).constant), expected_flux, tol, "FixedFlux outward flux");
}

/// @brief Triggers one specific invalid-input diagnostic from the public face-flux helpers.
void rejection(const Exec& exec, std::string_view which) {
    using Real = ComputeReal;
    const auto comm = mpi::CommView::world();
    auto f = skew_grid(comm);
    if (which == "bad_weight") f.geometry.face_interp_weight[0] = GeometryReal{-0.5};
    const mesh::device::MeshStorage<Exec> mesh_storage(f.host, {}, exec);
    const mesh::device::AuxGeometryStorage<Exec> geom_storage(f.geometry, exec);
    const td::StencilData<Space> data(mesh_storage.view(), {}, geom_storage.view());

    const auto n_cells = static_cast<std::size_t>(f.host.n_cells);
    Kokkos::View<Real*, Space> gamma("gamma", n_cells), gx("gx", n_cells), gy("gy", n_cells), gz("gz", n_cells);
    Kokkos::deep_copy(exec, gamma, Real{1});
    Kokkos::deep_copy(exec, gx, which == "bad_correction" ? std::numeric_limits<Real>::quiet_NaN() : Real{1});
    Kokkos::deep_copy(exec, gy, Real{0});
    Kokkos::deep_copy(exec, gz, Real{0});
    const auto correction = gr::GradientCorrection{gr::cell_gradients(gx, gy, gz)};
    const auto uniform_law = transport::IsotropicDiffusion{
        transport::UniformCoefficient<Real>{which == "bad_diffusion" ? Real{-1} : Real{2}}};
    const auto cell_law = transport::IsotropicDiffusion{
        transport::InterpolatedCellCoefficient<Kokkos::View<Real*, Space>, transport::HarmonicCoefficient>{gamma}};

    boundary::FaceContext<Real> ctx{};
    ctx.nx = Real{1};
    ctx.distance = Real{1};
    ctx.area = Real{1};
    ctx.tx = Real{1};

    ts::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    const auto flags = status.template device_flags<ts::DiagnosticGroup>(exec);
    if (which == "bad_diffusion") {
        Kokkos::parallel_for("test/reject_diff", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(LocalIndex) {
            (void)td::interior_flux<Real>(data, 0, uniform_law, gr::NoCorrection{}, flags, Real{0});
        });
    } else if (which == "bad_weight") {
        Kokkos::parallel_for("test/reject_weight", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(LocalIndex) {
            (void)td::interior_flux<Real>(data, 0, cell_law, gr::NoCorrection{}, flags, Real{0});
        });
    } else if (which == "bad_correction") {
        Kokkos::parallel_for("test/reject_corr", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(LocalIndex) {
            (void)td::interior_flux<Real>(data, 0, uniform_law, correction, flags, Real{0});
        });
    } else if (which == "bad_boundary") {
        Kokkos::parallel_for("test/reject_bc", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(LocalIndex) {
            (void)td::boundary_flux(ctx, NegativeSlope<Real>{}, uniform_law, gr::NoCorrection{}, flags);
        });
    } else if (which == "bad_boundary_slope") {
        Kokkos::parallel_for("test/reject_slope", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(LocalIndex) {
            (void)td::boundary_flux<true>(ctx, CorrectionDependentSlope<Real>{}, uniform_law, correction, flags);
        });
    }
    (void)status.check();
    check(false, "invalid face-flux input was accepted");
}

void bad_diffusion(const Exec& e) { rejection(e, "bad_diffusion"); }
void bad_weight(const Exec& e) { rejection(e, "bad_weight"); }
void bad_correction(const Exec& e) { rejection(e, "bad_correction"); }
void bad_boundary(const Exec& e) { rejection(e, "bad_boundary"); }
void bad_boundary_slope(const Exec& e) { rejection(e, "bad_boundary_slope"); }

} // namespace

/// @brief Runs public face-flux helper tests or one isolated rejection case.
int main(int argc, char** argv) {
    const std::array cases{test::Case{"geometry_helpers", geometry_helpers},
                           test::Case{"interior_flux_linear", interior_flux_linear},
                           test::Case{"boundary_flux_relations", boundary_flux_relations}};
    const std::array rejected{test::Case{"bad_diffusion", bad_diffusion},
                              test::Case{"bad_weight", bad_weight},
                              test::Case{"bad_correction", bad_correction},
                              test::Case{"bad_boundary", bad_boundary},
                              test::Case{"bad_boundary_slope", bad_boundary_slope}};
    if (argc == 2)
        for (const auto& c : rejected)
            if (c.name == argv[1]) return test::run(argc, argv, "transport.diffusion.face_flux", rejected);
    return test::run(argc, argv, "transport.diffusion.face_flux", cases);
}
