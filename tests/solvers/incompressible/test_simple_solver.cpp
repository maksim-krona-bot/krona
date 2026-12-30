#include <krona/solvers/incompressible/solver.hpp>

#include "mesh_helpers.hpp"

#include <harness/runner.hpp>
#include <harness/snapshot.hpp>
#include <krona/boundary/physical/manager.hpp>
#include <krona/boundary/physical/profiles.hpp>
#include <krona/boundary/scalar/manager.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/linalg/runtime.hpp>
#include <krona/mpi/collectives.hpp>

#include <Kokkos_NumericTraits.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <string_view>
#include <vector>

namespace {

using namespace krona;
namespace inc = transport::incompressible;
namespace si = solvers::incompressible;
namespace bp = boundary::physical;
namespace bs = boundary::scalar;

using Exec = execution::ExecutionSpace;
using Space = typename Exec::memory_space;
using Real = ComputeReal;
using Storage = StorageReal;
using Vec = math::Vector3<Real>;
using Model = bp::Incompressible<thermodynamics::ConstantDensity<Real>, false>;
using test::check;
using test::host_snapshot;

/// @brief Computes a tolerance scaled for `FP64`, `MIXED`, or `FP32` builds.
double precision_tol(double fp64_tol, double scale = 1.0, double factor = 128.0) {
    const double eps = std::max({static_cast<double>(Kokkos::epsilon_v<Real>),
                                 static_cast<double>(Kokkos::epsilon_v<Storage>),
                                 static_cast<double>(Kokkos::epsilon_v<SolverReal>),
                                 static_cast<double>(Kokkos::epsilon_v<GeometryReal>)});
    return std::max(fp64_tol, factor * eps * std::max(1.0, std::abs(scale)));
}

/// @brief Parabolic Poiseuille inlet velocity profile along `y in [0, h]`.
struct ParabolicVelocity {
    Real u_max = Real{1};
    Real height = Real{1};
    Real dy = Real{0};

    KOKKOS_INLINE_FUNCTION Vec operator()(const boundary::FaceContext<Real>& c) const {
        return {Real{4} * u_max * (c.y * (height - c.y) + Real{0.25} * dy * dy) / (height * height),
                Real{0}, Real{0}};
    }
};

/// @brief Exact time-dependent Taylor-Green velocity on `[0, pi]^2`.
struct TaylorGreenVelocity {
    Real nu = Real{0.05};

    KOKKOS_INLINE_FUNCTION Vec operator()(const boundary::FaceContext<Real>& c) const {
        const Real decay = Kokkos::exp(-Real{2} * nu * c.time);
        return {-Kokkos::cos(c.x) * Kokkos::sin(c.y) * decay,
                Kokkos::sin(c.x) * Kokkos::cos(c.y) * decay,
                Real{0}};
    }
};

/// @brief Checks that all owned-cell residuals of `flux` vanish globally.
double max_global_cell_continuity_defect(const mesh::host::MeshPart& m,
                                         const std::vector<double>& flux) {
    std::vector<double> div(static_cast<std::size_t>(m.n_own), 0.0);
    for (LocalIndex f = 0; f < m.n_faces; ++f) {
        const auto k = static_cast<std::size_t>(f);
        const auto o = static_cast<std::size_t>(m.face_owner[k]);
        div[o] += flux[k];
        if (f < m.n_internal_faces) {
            const auto ng = static_cast<std::size_t>(m.face_neigh[k]);
            div[ng] -= flux[k];
        }
    }
    double local_max = 0.0;
    for (double d : div) local_max = std::max(local_max, std::abs(d));
    return mpi::allreduce<mpi::Reduction::max>(mpi::CommView::world(), local_max);
}

/// @brief Builds standard channel boundary conditions (parabolic inlet, outlet, walls, symmetry z).
template<class Mgr>
void bind_poiseuille_bc(Mgr& mgr, Real u_max, Real height, Real dy = Real{0}) {
    mgr.set(0, bp::velocity_inlet<Real>(ParabolicVelocity{u_max, height, dy}, Real{0}));
    mgr.set(1, bp::PressureOutlet<Real>{Real{0}, {}});
    mgr.set(2, bp::AdiabaticWall<Real>{});
    mgr.set(3, bp::AdiabaticWall<Real>{});
    mgr.set(4, bp::Symmetry{});
    mgr.set(5, bp::Symmetry{});
    mgr.finalize();
}

/// @brief Builds closed lid-driven cavity boundary conditions (pure Neumann for pressure).
template<class Mgr>
void bind_cavity_bc(Mgr& mgr, Real u_lid) {
    mgr.set(0, bp::AdiabaticWall<Real>{});
    mgr.set(1, bp::AdiabaticWall<Real>{});
    mgr.set(2, bp::AdiabaticWall<Real>{});
    mgr.set(3, bp::AdiabaticWall<Real>{Vec{u_lid, Real{0}, Real{0}}});
    mgr.set(4, bp::Symmetry{});
    mgr.set(5, bp::Symmetry{});
    mgr.finalize();
}

/// @brief Initializes a 1-rank or multi-rank Poiseuille options object with precision-safe tolerances.
si::Options make_poiseuille_options(double rho, double alpha_u = 0.7, double alpha_p = 0.3,
                                    double tol = 1.0e-9, int max_iters = 400) {
    si::Options opt;
    opt.density = rho;
    opt.velocity_relaxation = alpha_u;
    opt.pressure_relaxation = alpha_p;
    opt.max_iterations = max_iters;
    const double eff_tol = std::max(tol, precision_tol(tol, 1.0, 2048.0));
    opt.momentum_tolerance = eff_tol;
    opt.continuity_tolerance = eff_tol;
    opt.compatibility.relative_tolerance = std::max(1.0e-10, precision_tol(1.0e-10, 1.0, 4096.0));
    return opt;
}

/// @brief Copies a rank-1 Kokkos view into `std::vector<double>`.
template<class View>
std::vector<double> to_doubles(const Exec& exec, const View& view) {
    const auto snap = host_snapshot(exec, view);
    std::vector<double> out(snap.size());
    for (std::size_t i = 0; i < snap.size(); ++i) out[i] = static_cast<double>(snap[i]);
    return out;
}

/// @brief Owns separate derivative and flux allocations for a single solver test.
/// @tparam T Storage precision under test.
template<class T>
struct FlowWorkspace {
    fields::FieldStorage<T, 9, Exec> grad_u;    ///< Extended velocity derivatives.
    fields::FieldStorage<T, 3, Exec> grad_p;    ///< Extended pressure derivatives.
    fields::FieldStorage<T, 1, Exec> flux;      ///< Corrected face mass flux.

    /// @brief Allocates the same independent arrays as the application.
    /// @param size Local extended field extent.
    /// @param faces Local face count.
    /// @param exec Execution instance used by the solver.
    FlowWorkspace(std::size_t size, LocalIndex faces, const Exec& exec)
        : grad_u("test/grad_u", size, fields::FieldLocation::CellExtnd, exec),
          grad_p("test/grad_p", size, fields::FieldLocation::CellExtnd, exec),
          flux("test/flux", faces, fields::FieldLocation::Face, exec) {}
};

/// @brief Verifies steady Poiseuille parabolic profile, linear pressure drop, and `alpha_u` independence.
void test_poiseuille_steady(const Exec& exec) {
    const mpi::CommView comm = mpi::CommView::world();
    constexpr int nx = 16;
    constexpr int ny = 12;
    constexpr double lx = 4.0;
    constexpr double ly = 1.0;
    constexpr double lz = 1.0;
    constexpr double rho = 1.5;
    constexpr double mu = 0.25;
    constexpr double u_max = 1.5;

    const double dy = ly / static_cast<double>(ny);
    const auto fix = test_incompressible::make_quad_box_mesh(nx, ny, lx, ly, lz);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    const auto inlet_type = bp::velocity_inlet<Real>(ParabolicVelocity{Real{u_max}, Real{ly}, Real{dy}}, Real{0});
    bp::Manager<Model, Exec, Real, decltype(inlet_type)> mgr(dev.layout, Model{{Real{rho}}});
    bind_poiseuille_bc(mgr, Real{u_max}, Real{ly}, Real{dy});

    const auto run_with_alpha = [&](double alpha_u) {
        fields::FieldStorage<Storage, 3, Exec> u("test/u", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        fields::FieldStorage<Storage, 1, Exec> p("test/p", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        u.fill_async(exec, Storage{0});
        p.fill_async(exec, Storage{0});
        exec.fence("test init");

        const auto opt = make_poiseuille_options(rho, alpha_u, 0.3, 1.0e-9, 500);
        FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
        si::SimpleSolver<Exec, Real, Storage> solver(
            fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
            fix.halo_plan(), u.view(), p.view(),
            work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
        const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{mu}});
        check(res.converged, "steady Poiseuille did not converge");
        check(res.pressure_anchored, "Poiseuille with PressureOutlet must be anchored");
        check(res.history.back().post_correction_continuity_residual <= precision_tol(1.0e-9, 10.0, 4096.0),
              "steady Poiseuille post-correction continuity residual too large");

        return std::pair{to_doubles(exec, u.view().component(0)),
                         to_doubles(exec, u.view().component(1))};
    };

    const auto [u_low, v_low] = run_with_alpha(0.45);
    const auto [u_high, v_high] = run_with_alpha(0.8);

    // Confirm exact alpha_u independence of the converged steady solution.
    double max_alpha_diff = 0.0;
    for (LocalIndex c = 0; c < fix.host.n_own; ++c) {
        const auto k = static_cast<std::size_t>(c);
        max_alpha_diff = std::max(max_alpha_diff, std::abs(u_low[k] - u_high[k]));
        max_alpha_diff = std::max(max_alpha_diff, std::abs(v_low[k] - v_high[k]));
    }
    check(max_alpha_diff <= precision_tol(1.0e-6, u_max, 16384.0),
          "steady Poiseuille converged state must be independent of velocity_relaxation: diff=" +
              std::to_string(max_alpha_diff) +
              " tol=" + std::to_string(precision_tol(1.0e-6, u_max, 16384.0)));

    // Verify exact discrete parabolic profile (including the dy^2/4 boundary offset) and linear pressure.
    fields::FieldStorage<Storage, 3, Exec> u("test/u_ref", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    fields::FieldStorage<Storage, 1, Exec> p("test/p_ref", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    u.fill_async(exec, Storage{0});
    p.fill_async(exec, Storage{0});
    exec.fence("test init");
    const auto opt = make_poiseuille_options(rho, 0.7, 0.3, 1.0e-9, 500);
    FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
    si::SimpleSolver<Exec, Real, Storage> solver(
        fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
        fix.halo_plan(), u.view(), p.view(),
        work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
    const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{mu}});
    check(res.converged, "steady Poiseuille reference run did not converge");

    const auto ux = to_doubles(exec, u.view().component(0));
    const auto uy = to_doubles(exec, u.view().component(1));
    const auto pv = to_doubles(exec, p.view().component(0));
    const double dp_dx = -8.0 * mu * u_max / (ly * ly);
    double max_u_err = 0.0;
    double max_v_err = 0.0;
    double max_p_err = 0.0;
    for (LocalIndex c = 0; c < fix.host.n_own; ++c) {
        const auto k = static_cast<std::size_t>(c);
        const double x = static_cast<double>(fix.host.cell_centroid_x[k]);
        const double y = static_cast<double>(fix.host.cell_centroid_y[k]);
        const double u_exact = 4.0 * u_max * (y * (ly - y) + 0.25 * dy * dy) / (ly * ly);
        const double p_exact = -dp_dx * (lx - x);
        max_u_err = std::max(max_u_err, std::abs(ux[k] - u_exact));
        max_v_err = std::max(max_v_err, std::abs(uy[k]));
        max_p_err = std::max(max_p_err, std::abs(pv[k] - p_exact));
    }
    check(max_u_err <= precision_tol(1.0e-6, u_max, 4096.0),
          "Poiseuille parabolic velocity mismatch: max_u_err=" + std::to_string(max_u_err) +
              " max_v_err=" + std::to_string(max_v_err) + " max_p_err=" + std::to_string(max_p_err));
    check(max_v_err <= precision_tol(1.0e-6, u_max, 4096.0), "Poiseuille transverse velocity must vanish");
    check(max_p_err <= precision_tol(1.0e-5, std::abs(dp_dx * lx), 4096.0),
          "Poiseuille linear pressure drop mismatch");

    // Verify grid-level linear slope of pressure matches dp/dx to high accuracy.
    const double p_x0 = pv[static_cast<std::size_t>(0 * ny + ny / 2)];
    const double p_x1 = pv[static_cast<std::size_t>((nx - 1) * ny + ny / 2)];
    const double x0 = static_cast<double>(fix.host.cell_centroid_x[static_cast<std::size_t>(0 * ny + ny / 2)]);
    const double x1 = static_cast<double>(fix.host.cell_centroid_x[static_cast<std::size_t>((nx - 1) * ny + ny / 2)]);
    const double slope = (p_x1 - p_x0) / (x1 - x0);
    check(std::abs(slope - dp_dx) <= precision_tol(1.0e-5, std::abs(dp_dx), 4096.0),
          "Poiseuille discrete pressure gradient slope mismatch");
}

/// @brief Verifies transient startup (`BackwardEuler` -> `BDF2`) approaching exact steady Poiseuille.
void test_poiseuille_transient(const Exec& exec) {
    const mpi::CommView comm = mpi::CommView::world();
    constexpr int nx = 12;
    constexpr int ny = 8;
    constexpr double lx = 3.0;
    constexpr double ly = 1.0;
    constexpr double lz = 1.0;
    constexpr double rho = 1.0;
    constexpr double mu = 0.5;
    constexpr double u_max = 1.0;

    const double dy = ly / static_cast<double>(ny);
    const auto fix = test_incompressible::make_quad_box_mesh(nx, ny, lx, ly, lz);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    const auto inlet_type = bp::velocity_inlet<Real>(ParabolicVelocity{Real{u_max}, Real{ly}, Real{dy}}, Real{0});
    bp::Manager<Model, Exec, Real, decltype(inlet_type)> mgr(dev.layout, Model{{Real{rho}}});
    bind_poiseuille_bc(mgr, Real{u_max}, Real{ly}, Real{dy});

    fields::FieldStorage<Storage, 3, Exec> u("test/u", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    fields::FieldStorage<Storage, 1, Exec> p("test/p", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    u.fill_async(exec, Storage{0});
    p.fill_async(exec, Storage{0});
    exec.fence("test init");

    auto opt = make_poiseuille_options(rho, 0.7, 0.3, 1.0e-8, 300);
    if constexpr (std::is_same_v<Storage, float>)
        opt.absolute_tolerance = precision_tol(0.0, u_max, 512.0);
    opt.time_scheme = numerics::time::Scheme::Bdf2;
    opt.time_step = 0.25;

    FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
    si::SimpleSolver<Exec, Real, Storage> solver(
        fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
        fix.halo_plan(), u.view(), p.view(),
        work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
    solver.initialize_history(mgr, Real{0});

    double prev_err = std::numeric_limits<double>::infinity();
    for (int step = 0; step < 8; ++step) {
        const auto sr = solver.advance(mgr, transport::UniformCoefficient<Real>{Real{mu}});
        check(sr.solve.converged,
              "transient Poiseuille step did not converge: step=" + std::to_string(step) +
                  " mom_rel=" + std::to_string(sr.solve.history.back().momentum_relative_residual) +
                  " cont_rel=" + std::to_string(sr.solve.history.back().continuity_relative_residual));
        check(sr.scheme == (step == 0 ? numerics::time::Scheme::BackwardEuler : numerics::time::Scheme::Bdf2),
              "BDF2 startup must use BackwardEuler on step 1 and BDF2 thereafter");
        check(sr.solve.history.back().post_correction_continuity_residual <= precision_tol(1.0e-8, 10.0, 4096.0),
              "transient Poiseuille continuity residual too large");

        const auto ux = to_doubles(exec, u.view().component(0));
        double max_err = 0.0;
        for (LocalIndex c = 0; c < fix.host.n_own; ++c) {
            const auto k = static_cast<std::size_t>(c);
            const double y = static_cast<double>(fix.host.cell_centroid_y[k]);
            const double u_exact = 4.0 * u_max * (y * (ly - y) + 0.25 * dy * dy) / (ly * ly);
            max_err = std::max(max_err, std::abs(ux[k] - u_exact));
        }
        check(max_err <= prev_err + precision_tol(1.0e-6, u_max, 4096.0),
              "transient Poiseuille error must decrease toward steady state: step=" +
                  std::to_string(step) + " err=" + std::to_string(max_err) +
                  " prev=" + std::to_string(prev_err));
        prev_err = max_err;
    }
    check(prev_err < 1.0e-2, "transient Poiseuille failed to approach steady parabolic profile");
}

/// @brief Verifies pure-Neumann lid-driven cavity (Stokes symmetry + Re=100 vortex & mass conservation).
void test_lid_driven_cavity(const Exec& exec) {
    const mpi::CommView comm = mpi::CommView::world();
    constexpr int n = 16;
    constexpr double rho = 1.0;
    constexpr double u_lid = 1.0;
    const auto fix = test_incompressible::make_quad_box_mesh(n, n, 1.0, 1.0, 1.0);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);

    bp::Manager<Model, Exec, Real> mgr(dev.layout, Model{{Real{rho}}});
    bind_cavity_bc(mgr, Real{u_lid});

    // A. Pure-Neumann Stokes flow: exact left-right symmetry.
    {
        fields::FieldStorage<Storage, 3, Exec> u("test/u_stokes", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        fields::FieldStorage<Storage, 1, Exec> p("test/p_stokes", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        u.fill_async(exec, Storage{0});
        p.fill_async(exec, Storage{0});
        exec.fence("test init");

        auto opt = make_poiseuille_options(rho, 0.7, 0.3, 1.0e-9, 600);
        opt.convection = false;
        FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
        si::SimpleSolver<Exec, Real, Storage> solver(
            fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
            fix.halo_plan(), u.view(), p.view(),
            work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
        const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{1}});
        check(res.converged, "Stokes lid-driven cavity did not converge");
        check(!res.pressure_anchored, "lid-driven cavity must exercise pure-Neumann pinning");
        check(res.history.back().post_correction_continuity_residual <= precision_tol(1.0e-9, 1.0, 4096.0),
              "Stokes cavity post-correction continuity residual too large");
        check(std::abs(res.history.back().boundary_mass_imbalance) <= precision_tol(1.0e-12, 1.0, 4096.0),
              "closed cavity boundary mass imbalance must vanish");

        const auto ux = to_doubles(exec, u.view().component(0));
        const auto uy = to_doubles(exec, u.view().component(1));
        double sym_err = 0.0;
        for (int i = 0; i < n / 2; ++i) {
            for (int j = 0; j < n; ++j) {
                const auto l = static_cast<std::size_t>(i * n + j);
                const auto r = static_cast<std::size_t>((n - 1 - i) * n + j);
                sym_err = std::max(sym_err, std::abs(ux[l] - ux[r]));
                sym_err = std::max(sym_err, std::abs(uy[l] + uy[r]));
            }
        }
        check(sym_err <= precision_tol(1.0e-6, u_lid, 4096.0),
              "Stokes lid-driven cavity violated left-right symmetry");
    }

    // B. Re = 100 Navier-Stokes cavity: vortex circulation, midline zero net flow, conservation.
    {
        fields::FieldStorage<Storage, 3, Exec> u("test/u_re100", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        fields::FieldStorage<Storage, 1, Exec> p("test/p_re100", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        u.fill_async(exec, Storage{0});
        p.fill_async(exec, Storage{0});
        exec.fence("test init");

        auto opt = make_poiseuille_options(rho, 0.7, 0.3, 1.0e-8, 800);
        FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
        si::SimpleSolver<Exec, Real, Storage> solver(
            fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
            fix.halo_plan(), u.view(), p.view(),
            work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
        const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{0.01}});
        check(res.converged, "Re=100 lid-driven cavity did not converge");
        check(!res.pressure_anchored, "Re=100 cavity must be unanchored (pure Neumann)");
        check(res.history.back().post_correction_continuity_residual <= precision_tol(1.0e-8, 1.0, 4096.0),
              "Re=100 cavity post-correction continuity residual too large");

        const auto ux = to_doubles(exec, u.view().component(0));
        const auto uy = to_doubles(exec, u.view().component(1));
        check(ux[static_cast<std::size_t>((n / 2) * n + (n - 1))] > 0.3,
              "Re=100 cavity top velocity must follow lid");
        check(ux[static_cast<std::size_t>((n / 2) * n + (n / 3))] < 0.0,
              "Re=100 cavity lower-center must show reverse return flow");
        check(uy[static_cast<std::size_t>(1 * n + (n / 2))] > 0.0,
              "Re=100 cavity left side must flow upward");
        check(uy[static_cast<std::size_t>((n - 2) * n + (n / 2))] < 0.0,
              "Re=100 cavity right side must flow downward");

        const auto flux = to_doubles(exec, solver.mass_flux());
        check(max_global_cell_continuity_defect(fix.host, flux) <= precision_tol(1.0e-8, 1.0, 4096.0),
              "Re=100 cavity cell continuity defect exceeded tolerance");
    }
}

/// @brief Verifies first-order `BackwardEuler` and second-order `BDF2` temporal accuracy on Taylor-Green vortex.
void test_taylor_green_temporal(const Exec& exec) {
    const mpi::CommView comm = mpi::CommView::world();
    constexpr int n = 12;
    const double len = std::numbers::pi;
    constexpr double rho = 1.0;
    constexpr double nu = 0.05;
    constexpr double t_end = 0.4;

    const auto fix = test_incompressible::make_quad_box_mesh(n, n, len, len, 1.0);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    const auto tg_inlet = bp::velocity_inlet<Real>(TaylorGreenVelocity{Real{nu}}, Real{0});
    bp::Manager<Model, Exec, Real, decltype(tg_inlet)> mgr(dev.layout, Model{{Real{rho}}});
    mgr.set(0, tg_inlet);
    mgr.set(1, tg_inlet);
    mgr.set(2, tg_inlet);
    mgr.set(3, tg_inlet);
    mgr.set(4, bp::Symmetry{});
    mgr.set(5, bp::Symmetry{});
    mgr.finalize();

    const auto run_case = [&](numerics::time::Scheme scheme, int steps) {
        fields::FieldStorage<Storage, 3, Exec> u("test/u_tg", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        fields::FieldStorage<Storage, 1, Exec> p("test/p_tg", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        auto uh = Kokkos::create_mirror_view(u.view().kokkos_view());
        auto ph = Kokkos::create_mirror_view(p.view().component(0));
        Kokkos::deep_copy(uh, Storage{0});
        Kokkos::deep_copy(ph, Storage{0});
        for (LocalIndex c = 0; c < fix.host.n_own; ++c) {
            const auto k = static_cast<std::size_t>(c);
            const double x = static_cast<double>(fix.host.cell_centroid_x[k]);
            const double y = static_cast<double>(fix.host.cell_centroid_y[k]);
            uh(k, 0) = static_cast<Storage>(-std::cos(x) * std::sin(y));
            uh(k, 1) = static_cast<Storage>(std::sin(x) * std::cos(y));
            ph(k) = static_cast<Storage>(-0.25 * rho * (std::cos(2.0 * x) + std::cos(2.0 * y)));
        }
        Kokkos::deep_copy(exec, u.view().kokkos_view(), uh);
        Kokkos::deep_copy(exec, p.view().component(0), ph);
        exec.fence("test tg init");

        auto opt = make_poiseuille_options(rho, 0.7, 0.3, 1.0e-10, 400);
        opt.time_scheme = scheme;
        opt.time_step = t_end / static_cast<double>(steps);
        FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
        si::SimpleSolver<Exec, Real, Storage> solver(
            fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
            fix.halo_plan(), u.view(), p.view(),
            work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
        solver.initialize_history(mgr, Real{0});
        for (int s = 0; s < steps; ++s) {
            const auto sr = solver.advance(mgr, transport::UniformCoefficient<Real>{Real{rho * nu}});
            check(sr.solve.converged, "Taylor-Green step did not converge");
            check(!sr.solve.pressure_anchored, "Taylor-Green with all velocity boundaries is pure Neumann");
        }
        return std::pair{to_doubles(exec, u.view().component(0)),
                         to_doubles(exec, u.view().component(1))};
    };

    const auto l2_diff = [&](const std::pair<std::vector<double>, std::vector<double>>& a,
                             const std::pair<std::vector<double>, std::vector<double>>& b) {
        double sum = 0.0;
        for (LocalIndex c = 0; c < fix.host.n_own; ++c) {
            const auto k = static_cast<std::size_t>(c);
            const double dx = a.first[k] - b.first[k];
            const double dy = a.second[k] - b.second[k];
            sum += dx * dx + dy * dy;
        }
        return std::sqrt(sum / static_cast<double>(fix.host.n_own));
    };

    const auto ref = run_case(numerics::time::Scheme::Bdf2, 32);
    const double be_4 = l2_diff(run_case(numerics::time::Scheme::BackwardEuler, 4), ref);
    const double be_8 = l2_diff(run_case(numerics::time::Scheme::BackwardEuler, 8), ref);
    const double bdf_4 = l2_diff(run_case(numerics::time::Scheme::Bdf2, 4), ref);
    const double bdf_8 = l2_diff(run_case(numerics::time::Scheme::Bdf2, 8), ref);

    const double be_order = std::log2(be_4 / be_8);
    const double bdf_order = std::log2(bdf_4 / bdf_8);
    check(be_order >= 0.85 && be_order <= 1.25, "BackwardEuler temporal order out of expected range");
    check(bdf_order >= 1.75 && bdf_order <= 2.35, "BDF2 temporal order out of expected range");
    check(bdf_8 < be_8, "BDF2 must be more accurate than BackwardEuler at equal dt");
}

/// @brief Verifies convergence, parabolic accuracy, and discrete continuity on a skewed nonorthogonal mesh.
void test_nonorthogonal_poiseuille(const Exec& exec) {
    const mpi::CommView comm = mpi::CommView::world();
    constexpr int nx = 12;
    constexpr int ny = 8;
    constexpr double lx = 4.0;
    constexpr double ly = 1.0;
    constexpr double rho = 1.0;
    constexpr double mu = 0.25;
    constexpr double u_max = 1.0;

    const auto fix = test_incompressible::make_quad_box_mesh(nx, ny, lx, ly, 1.0, 0.35, 0.2);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    const auto inlet_type = bp::velocity_inlet<Real>(ParabolicVelocity{Real{u_max}, Real{ly}}, Real{0});
    bp::Manager<Model, Exec, Real, decltype(inlet_type)> mgr(dev.layout, Model{{Real{rho}}});
    bind_poiseuille_bc(mgr, Real{u_max}, Real{ly});

    fields::FieldStorage<Storage, 3, Exec> u("test/u_no", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    fields::FieldStorage<Storage, 1, Exec> p("test/p_no", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    u.fill_async(exec, Storage{0});
    p.fill_async(exec, Storage{0});
    exec.fence("test init");

    auto opt = make_poiseuille_options(rho, 0.6, 0.3, 1.0e-8, 500);
    opt.nonorthogonal_correction = true;
    opt.nonorthogonal_correctors = 2;
    opt.diffusion_geometry.require_orthogonal = false;

    FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
    si::SimpleSolver<Exec, Real, Storage> solver(
        fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
        fix.halo_plan(), u.view(), p.view(),
        work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
    const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{mu}});
    check(res.converged, "nonorthogonal Poiseuille did not converge");
    check(res.history.back().post_correction_continuity_residual <= precision_tol(1.0e-8, 10.0, 4096.0),
          "nonorthogonal Poiseuille post-correction continuity residual too large");

    const auto flux = to_doubles(exec, solver.mass_flux());
    check(max_global_cell_continuity_defect(fix.host, flux) <= precision_tol(1.0e-8, 10.0, 4096.0),
          "nonorthogonal Poiseuille discrete cell continuity defect too large");

    const auto ux = to_doubles(exec, u.view().component(0));
    double max_err = 0.0;
    for (LocalIndex c = 0; c < fix.host.n_own; ++c) {
        const auto k = static_cast<std::size_t>(c);
        const double y = static_cast<double>(fix.host.cell_centroid_y[k]);
        const double u_exact = 4.0 * u_max * y * (ly - y) / (ly * ly);
        max_err = std::max(max_err, std::abs(ux[k] - u_exact));
    }
    check(max_err < 0.08, "nonorthogonal Poiseuille velocity profile error too large");
}

/// @brief Verifies variable viscosity (`transpose_viscous`) and optional thermal coupling via `solvers::scalar`.
void test_variable_viscosity_and_thermal(const Exec& exec) {
    const mpi::CommView comm = mpi::CommView::world();
    constexpr int nx = 12;
    constexpr int ny = 8;
    constexpr double lx = 3.0;
    constexpr double ly = 1.0;
    constexpr double rho = 1.2;
    constexpr double cp = 2.0;
    constexpr double lambda = 0.5;
    constexpr double u_max = 1.0;

    const auto fix = test_incompressible::make_quad_box_mesh(nx, ny, lx, ly, 1.0);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    const auto inlet_type = bp::velocity_inlet<Real>(ParabolicVelocity{Real{u_max}, Real{ly}}, Real{300});
    bp::Manager<Model, Exec, Real, decltype(inlet_type)> mgr(dev.layout, Model{{Real{rho}}});
    bind_poiseuille_bc(mgr, Real{u_max}, Real{ly});

    // Spatially varying dynamic viscosity mu(y) = 0.2 * (1 + y).
    Kokkos::View<Real*, Space> mu_cells("test/mu_cells", static_cast<std::size_t>(fix.host.n_cells));
    auto mu_h = Kokkos::create_mirror_view(mu_cells);
    for (LocalIndex c = 0; c < fix.host.n_cells; ++c) {
        const auto k = static_cast<std::size_t>(c);
        mu_h(k) = static_cast<Real>(0.2 * (1.0 + static_cast<double>(fix.host.cell_centroid_y[k])));
    }
    Kokkos::deep_copy(exec, mu_cells, mu_h);
    const transport::InterpolatedCellCoefficient<decltype(mu_cells), transport::ArithmeticCoefficient> mu_law{
        mu_cells, {}};

    fields::FieldStorage<Storage, 3, Exec> u("test/u_var", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    fields::FieldStorage<Storage, 1, Exec> p("test/p_var", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    u.fill_async(exec, Storage{0});
    p.fill_async(exec, Storage{0});
    exec.fence("test init");

    auto opt = make_poiseuille_options(rho, 0.65, 0.3, 1.0e-8, 500);
    opt.transpose_viscous = true;
    FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
    si::SimpleSolver<Exec, Real, Storage> solver(
        fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
        fix.halo_plan(), u.view(), p.view(),
        work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
    const auto res = solver.solve_steady(mgr, mu_law);
    check(res.converged, "variable-viscosity transpose-viscous Poiseuille did not converge");
    check(res.history.back().post_correction_continuity_residual <= precision_tol(1.0e-8, 10.0, 4096.0),
          "variable-viscosity continuity residual too large");

    // Higher viscosity near y = ly pushes the velocity peak toward y < ly/2.
    const auto ux = to_doubles(exec, u.view().component(0));
    const double u_low = ux[static_cast<std::size_t>((nx - 2) * ny + 2)];
    const double u_high = ux[static_cast<std::size_t>((nx - 2) * ny + (ny - 3))];
    check(u_low > u_high, "variable-viscosity profile must skew toward the lower-viscosity wall");

    // Coupled steady energy equation reusing solvers::scalar::Solver.
    bs::Manager<Exec, Real> t_mgr(dev.layout);
    t_mgr.set(0, bs::FixedValue<Real>{Real{300}});
    t_mgr.set(1, bs::NormalGradient<Real>{Real{0}});
    t_mgr.set(2, bs::FixedValue<Real>{Real{350}});
    t_mgr.set(3, bs::FixedValue<Real>{Real{350}});
    t_mgr.set(4, bs::NormalGradient<Real>{Real{0}});
    t_mgr.set(5, bs::NormalGradient<Real>{Real{0}});
    t_mgr.finalize();

    fields::FieldStorage<Storage, 1, Exec> temp("test/T", dev.layout.required_field_size(),
                                                fields::FieldLocation::CellExtnd, exec);
    temp.fill_async(exec, Storage{300});
    exec.fence("test T init");

    si::ThermalOptions t_opt;
    t_opt.heat_capacity = cp;
    t_opt.scalar.time_scheme = numerics::time::Scheme::Steady;
    t_opt.scalar.linear.method = "FGMRES";
    t_opt.scalar.linear.preconditioner = "RELAXATION";
    fields::FieldStorage<Storage, 3, Exec> grad_t("test/grad_t", temp.view().size(), fields::FieldLocation::CellExtnd, exec);
    si::ThermalCoupling<Exec, Real, Storage> thermal(
        fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
        fix.halo_plan(), temp.view(), grad_t.view(), work.flux.view(), t_opt, opt, comm, exec);
    const auto t_res = thermal.solve_steady(t_mgr, transport::UniformCoefficient<Real>{Real{lambda}});
    check(!t_res.linear_iterations.empty(), "thermal steady solve returned no iteration count");

    const auto tv = to_doubles(exec, temp.view().component(0));
    const double t_in_avg = tv[static_cast<std::size_t>(0 * ny + ny / 2)];
    const double t_out_avg = tv[static_cast<std::size_t>((nx - 1) * ny + ny / 2)];
    for (LocalIndex c = 0; c < fix.host.n_own; ++c) {
        const double val = tv[static_cast<std::size_t>(c)];
        check(val >= 300.0 - precision_tol(1.0e-6, 350.0, 2048.0) &&
                  val <= 350.0 + precision_tol(1.0e-6, 350.0, 2048.0),
              "coupled temperature violated discrete maximum principle");
    }
    check(t_out_avg > t_in_avg + 5.0, "fluid must heat up downstream along the heated channel");
}

/// @brief Smoke test exercising the active precision profile (`FP64`, `MIXED`, or `FP32`).
void test_mixed_fp32_smoke(const Exec& exec) {
    const mpi::CommView comm = mpi::CommView::world();
    const auto fix = test_incompressible::make_quad_box_mesh(8, 6, 2.0, 1.0, 1.0);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    const auto inlet_type = bp::velocity_inlet<Real>(ParabolicVelocity{Real{1.0}, Real{1.0}}, Real{0});
    bp::Manager<Model, Exec, Real, decltype(inlet_type)> mgr(dev.layout, Model{{Real{1.0}}});
    bind_poiseuille_bc(mgr, Real{1.0}, Real{1.0});

    fields::FieldStorage<Storage, 3, Exec> u("test/u_smoke", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    fields::FieldStorage<Storage, 1, Exec> p("test/p_smoke", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    u.fill_async(exec, Storage{0});
    p.fill_async(exec, Storage{0});
    exec.fence("test init");

    auto opt = make_poiseuille_options(1.0, 0.7, 0.3, 1.0e-4, 400);
    FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
    si::SimpleSolver<Exec, Real, Storage> solver(
        fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
        fix.halo_plan(), u.view(), p.view(),
        work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
    const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{0.2}});
    check(res.converged, "precision smoke test did not converge");
    const auto flux = to_doubles(exec, solver.mass_flux());
    check(max_global_cell_continuity_defect(fix.host, flux) <= precision_tol(1.0e-4, 1.0, 4096.0),
          "precision smoke continuity defect too large");
}

/// @brief Multi-rank MPI test (2-4 ranks) covering anchored Poiseuille and pure-Neumann cavity.
void test_distributed(const Exec& exec) {
    const mpi::CommView comm = mpi::CommView::world();
    const int rank = comm.rank();
    const int nprocs = comm.size();
    check(nprocs >= 2 && nprocs <= 4, "distributed test expects 2..4 ranks");

    constexpr int nx = 12;
    constexpr int ny = 8;
    constexpr double lx = 3.0;
    constexpr double ly = 1.0;
    constexpr double rho = 1.25;
    constexpr double mu = 0.25;
    constexpr double u_max = 1.0;

    const auto fix = test_incompressible::make_quad_box_mesh(nx, ny, lx, ly, 1.0, 0.0, 0.0, rank, nprocs);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);

    // 1. Anchored Poiseuille across ranks.
    {
        const double dy = ly / static_cast<double>(ny);
        const auto inlet_type = bp::velocity_inlet<Real>(ParabolicVelocity{Real{u_max}, Real{ly}, Real{dy}}, Real{0});
        bp::Manager<Model, Exec, Real, decltype(inlet_type)> mgr(dev.layout, Model{{Real{rho}}});
        bind_poiseuille_bc(mgr, Real{u_max}, Real{ly}, Real{dy});

        fields::FieldStorage<Storage, 3, Exec> u("test/u_mpi", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        fields::FieldStorage<Storage, 1, Exec> p("test/p_mpi", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        u.fill_async(exec, Storage{0});
        p.fill_async(exec, Storage{0});
        exec.fence("test init");

        const auto opt = make_poiseuille_options(rho, 0.7, 0.3, 1.0e-8, 500);
        FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
        si::SimpleSolver<Exec, Real, Storage> solver(
            fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
            fix.halo_plan(), u.view(), p.view(),
            work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
        const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{mu}});
        check(res.converged, "MPI Poiseuille did not converge");
        check(res.pressure_anchored, "MPI Poiseuille must be globally anchored on every rank");
        check(res.history.back().post_correction_continuity_residual <= precision_tol(1.0e-8, 10.0, 4096.0),
              "MPI Poiseuille post-correction continuity residual too large");

        const auto ux = to_doubles(exec, u.view().component(0));
        double local_err = 0.0;
        for (LocalIndex c = 0; c < fix.host.n_own; ++c) {
            const auto k = static_cast<std::size_t>(c);
            const double y = static_cast<double>(fix.host.cell_centroid_y[k]);
            const double u_exact = 4.0 * u_max * (y * (ly - y) + 0.25 * dy * dy) / (ly * ly);
            local_err = std::max(local_err, std::abs(ux[k] - u_exact));
        }
        const double global_err = mpi::allreduce<mpi::Reduction::max>(comm, local_err);
        check(global_err <= precision_tol(1.0e-6, u_max, 4096.0), "MPI Poiseuille velocity mismatch");
    }

    // 2. Unanchored pure-Neumann lid-driven cavity across ranks.
    {
        const auto cfix = test_incompressible::make_quad_box_mesh(12, 12, 1.0, 1.0, 1.0, 0.0, 0.0, rank, nprocs);
        test_incompressible::DeviceFixture<Exec, Real> cdev(cfix, exec);
        bp::Manager<Model, Exec, Real> mgr(cdev.layout, Model{{Real{1}}});
        bind_cavity_bc(mgr, Real{1});

        fields::FieldStorage<Storage, 3, Exec> u("test/uc_mpi", cdev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        fields::FieldStorage<Storage, 1, Exec> p("test/pc_mpi", cdev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        u.fill_async(exec, Storage{0});
        p.fill_async(exec, Storage{0});
        exec.fence("test init");

        auto opt = make_poiseuille_options(1.0, 0.7, 0.3, 1.0e-8, 500);
        opt.convection = false;
        FlowWorkspace<Storage> work(p.view().size(), cfix.host.n_faces, exec);
        si::SimpleSolver<Exec, Real, Storage> solver(
            cfix.host, cdev.mesh.view(), cdev.connectivity.view(), cdev.geometry.view(),
            cfix.halo_plan(), u.view(), p.view(),
            work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
        const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{1}});
        check(res.converged, "MPI pure-Neumann cavity did not converge");
        check(!res.pressure_anchored, "MPI cavity must be unanchored on every rank");
        check(res.history.back().post_correction_continuity_residual <= precision_tol(1.0e-8, 1.0, 4096.0),
              "MPI cavity post-correction continuity residual too large");
        const auto flux = to_doubles(exec, solver.mass_flux());
        check(max_global_cell_continuity_defect(cfix.host, flux) <= precision_tol(1.0e-8, 1.0, 4096.0),
              "MPI cavity cell continuity defect too large");
    }
}

/// @brief Shared setup helper for contract/rejection tests.
void run_option_reject(const Exec& exec, const si::Options& opt) {
    const auto fix = test_incompressible::make_quad_box_mesh(4, 4, 1.0, 1.0, 1.0);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    fields::FieldStorage<Storage, 3, Exec> u("test/u_rej", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    fields::FieldStorage<Storage, 1, Exec> p("test/p_rej", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
    si::SimpleSolver<Exec, Real, Storage> solver(
        fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
        fix.halo_plan(), u.view(), p.view(),
        work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, mpi::CommView::world(), exec);
    (void)solver;
}

void reject_bad_density(const Exec& exec) {
    si::Options opt;
    opt.density = 0.0;
    run_option_reject(exec, opt);
}

void reject_bad_velocity_relaxation(const Exec& exec) {
    si::Options opt;
    opt.velocity_relaxation = 1.5;
    run_option_reject(exec, opt);
}

void reject_bad_pressure_relaxation(const Exec& exec) {
    si::Options opt;
    opt.pressure_relaxation = 0.0;
    run_option_reject(exec, opt);
}

void reject_duplicate_tags(const Exec& exec) {
    si::Options opt;
    opt.pressure_tag = opt.velocity_tag;
    run_option_reject(exec, opt);
}

void reject_negative_nonorth_correctors(const Exec& exec) {
    si::Options opt;
    opt.nonorthogonal_correctors = -1;
    run_option_reject(exec, opt);
}

void reject_incompatible_neumann(const Exec& exec) {
    const auto fix = test_incompressible::make_quad_box_mesh(4, 4, 1.0, 1.0, 1.0);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(dev.layout, Model{{Real{1}}});
    // Net nonzero inflow on a closed domain with no PressureOutlet.
    mgr.set(0, bp::VelocityInlet<Real>{Vec{Real{1}, Real{0}, Real{0}}, Real{0}});
    mgr.set(1, bp::AdiabaticWall<Real>{});
    mgr.set(2, bp::AdiabaticWall<Real>{});
    mgr.set(3, bp::AdiabaticWall<Real>{});
    mgr.set(4, bp::Symmetry{});
    mgr.set(5, bp::Symmetry{});
    mgr.finalize();

    fields::FieldStorage<Storage, 3, Exec> u("test/u_incompat", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    fields::FieldStorage<Storage, 1, Exec> p("test/p_incompat", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    u.fill_async(exec, Storage{0});
    p.fill_async(exec, Storage{0});
    exec.fence("test init");

    si::Options opt;
    FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
    si::SimpleSolver<Exec, Real, Storage> solver(
        fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
        fix.halo_plan(), u.view(), p.view(),
        work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, mpi::CommView::world(), exec);
    (void)solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{1}});
}

void reject_steady_on_transient(const Exec& exec) {
    const auto fix = test_incompressible::make_quad_box_mesh(4, 4, 1.0, 1.0, 1.0);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(dev.layout, Model{{Real{1}}});
    bind_cavity_bc(mgr, Real{1});

    fields::FieldStorage<Storage, 3, Exec> u("test/u_st", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    fields::FieldStorage<Storage, 1, Exec> p("test/p_st", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    si::Options opt;
    opt.time_scheme = numerics::time::Scheme::BackwardEuler;
    FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
    si::SimpleSolver<Exec, Real, Storage> solver(
        fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
        fix.halo_plan(), u.view(), p.view(),
        work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, mpi::CommView::world(), exec);
    (void)solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{1}});
}

void reject_advance_without_history(const Exec& exec) {
    const auto fix = test_incompressible::make_quad_box_mesh(4, 4, 1.0, 1.0, 1.0);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(dev.layout, Model{{Real{1}}});
    bind_cavity_bc(mgr, Real{1});

    fields::FieldStorage<Storage, 3, Exec> u("test/u_adv", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    fields::FieldStorage<Storage, 1, Exec> p("test/p_adv", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    si::Options opt;
    opt.time_scheme = numerics::time::Scheme::BackwardEuler;
    FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
    si::SimpleSolver<Exec, Real, Storage> solver(
        fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
        fix.halo_plan(), u.view(), p.view(),
        work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, mpi::CommView::world(), exec);
    (void)solver.advance(mgr, transport::UniformCoefficient<Real>{Real{1}});
}

void reject_thermal_tag_collision(const Exec& exec) {
    const auto fix = test_incompressible::make_quad_box_mesh(4, 4, 1.0, 1.0, 1.0);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    fields::FieldStorage<Storage, 1, Exec> temp("test/t_col", dev.layout.required_field_size(),
                                                fields::FieldLocation::CellExtnd, exec);
    si::Options opt;
    si::ThermalOptions t_opt;
    t_opt.scalar.field_tag = opt.velocity_tag;
    fields::FieldStorage<Storage, 1, Exec> flux("test/flux", fix.host.n_faces, fields::FieldLocation::Face, exec);
    fields::FieldStorage<Storage, 3, Exec> grad_t("test/grad_t", temp.view().size(), fields::FieldLocation::CellExtnd, exec);
    si::ThermalCoupling<Exec, Real, Storage> thermal(
        fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
        fix.halo_plan(), temp.view(), grad_t.view(), flux.view(), t_opt, opt, mpi::CommView::world(), exec);
    (void)thermal;
}

/// @brief Constant volumetric momentum body-force provider usable on host and device.
struct ConstantBodyForce {
    Vec value{};

    KOKKOS_INLINE_FUNCTION Vec operator()(std::size_t) const noexcept { return value; }
};

/// @brief Inlet profile delivering exact total flux `1.0` split as `1/3` across three faces on `4x4`.
/// @details Computing or storing each face flux in `float` yields `3 * float(1/3) = 1.0000000298`,
/// reproducing a `2.98e-8` boundary rounding residual against an exact `1.0` outlet.
template<class FluxReal>
struct ThirdSplitInlet {
    KOKKOS_INLINE_FUNCTION math::Vector3<FluxReal> operator()(
        const boundary::FaceContext<FluxReal>& c) const {
        return {c.y < FluxReal{0.75} ? FluxReal{4} / FluxReal{3} : FluxReal{0},
                FluxReal{0}, FluxReal{0}};
    }
};

/// @brief Runs the balanced unit-flux pure-Neumann regression for a chosen `(Real, Storage)` pair.
template<class FluxReal, class FieldStorage>
void check_balanced_third_split(const Exec& exec, const test_incompressible::MeshFixture& fix,
                                mpi::CommView comm) {
    using FluxVec = math::Vector3<FluxReal>;
    using FluxModel = bp::Incompressible<thermodynamics::ConstantDensity<FluxReal>, false>;

    test_incompressible::DeviceFixture<Exec, FluxReal> fdev(fix, exec);
    const auto inlet_type = bp::velocity_inlet<FluxReal>(ThirdSplitInlet<FluxReal>{}, FluxReal{0});
    bp::Manager<FluxModel, Exec, FluxReal, decltype(inlet_type)> mgr(fdev.layout, FluxModel{{FluxReal{1}}});
    mgr.set(0, inlet_type);
    mgr.set(1, bp::VelocityInlet<FluxReal>{FluxVec{FluxReal{1.0}, FluxReal{0}, FluxReal{0}}, FluxReal{0}});
    mgr.set(2, bp::AdiabaticWall<FluxReal>{});
    mgr.set(3, bp::AdiabaticWall<FluxReal>{});
    mgr.set(4, bp::Symmetry{});
    mgr.set(5, bp::Symmetry{});
    mgr.finalize();

    fields::FieldStorage<FieldStorage, 3, Exec> u("test/u_round_fp32", fdev.layout.required_field_size(),
                                                  fields::FieldLocation::CellExtnd, exec);
    fields::FieldStorage<FieldStorage, 1, Exec> p("test/p_round_fp32", fdev.layout.required_field_size(),
                                                  fields::FieldLocation::CellExtnd, exec);
    u.fill_async(exec, FieldStorage{0});
    p.fill_async(exec, FieldStorage{0});
    exec.fence("test round init");

    si::Options opt;
    opt.density = 1.0;
    opt.max_iterations = 2;

    FlowWorkspace<FieldStorage> work(p.view().size(), fix.host.n_faces, exec);
    si::SimpleSolver<Exec, FluxReal, FieldStorage> solver(
        fix.host, fdev.mesh.view(), fdev.connectivity.view(), fdev.geometry.view(),
        fix.halo_plan(), u.view(), p.view(),
        work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
    const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<FluxReal>{FluxReal{1}});
    check(!res.pressure_anchored && res.iterations >= 1,
          "compatible unit-flux pure-Neumann box with FP32 rounding must pass default tolerances");
    if constexpr (std::is_same_v<SolverReal, double>) {
        check(std::abs(res.history[0].pressure_compatibility_imbalance) >= 2.0e-8,
              "test must exercise nonzero FP32 boundary rounding (~2.98e-8)");
    }
}

/// @brief Checks that unlimited quadratic fits leave independent physical gradients and traces available.
void test_quadratic_without_limiter_extended_fields(const Exec& exec) {
    const mpi::CommView comm = mpi::CommView::world();
    constexpr int nx = 4;
    constexpr int ny = 4;
    const auto fix = test_incompressible::make_hex_box_mesh(nx, ny, 1.0, 1.0, 1.0);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    const auto inlet_type = bp::velocity_inlet<Real>(ParabolicVelocity{Real{1.0}, Real{1.0}}, Real{0});
    bp::Manager<Model, Exec, Real, decltype(inlet_type)> mgr(dev.layout, Model{{Real{1.0}}});
    bind_poiseuille_bc(mgr, Real{1.0}, Real{1.0});

    const std::size_t n_cells = static_cast<std::size_t>(fix.host.n_cells);
    check(n_cells == 16, "expected 16 cells on 4x4 mesh");
    fields::FieldStorage<Storage, 3, Exec> u("test/u_quad", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    fields::FieldStorage<Storage, 1, Exec> p("test/p_quad_cell", dev.layout.required_field_size(),
                                             fields::FieldLocation::CellExtnd, exec);
    u.fill_async(exec, Storage{0});
    p.fill_async(exec, Storage{0});
    exec.fence("test quad init");

    si::Options opt;
    opt.density = 1.0;
    opt.convection = true;
    opt.transpose_viscous = false;
    opt.nonorthogonal_correction = false;
    opt.reconstruction.method = numerics::reconstruction::Method::Quadratic;
    opt.reconstruction.cell_limiter = numerics::reconstruction::CellLimiter::None;
    opt.max_iterations = 3;
    opt.compatibility.relative_tolerance = std::max(1.0e-10, precision_tol(1.0e-10, 1.0, 4096.0));
    check(opt.reconstructs(), "Quadratic reconstruction must be active");
    FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
    si::SimpleSolver<Exec, Real, Storage> solver(
        fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
        fix.halo_plan(), u.view(), p.view(),
        work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
    const auto counts = solver.quadratic_degree_counts();
    check(counts[0] + counts[1] + counts[2] == static_cast<std::size_t>(fix.host.n_own),
          "QuadraticWorkspace degree counts must cover every owned cell");

    const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{0.25}});
    check(res.iterations >= 1, "Quadratic solver must perform at least one iteration");
    const auto ux = to_doubles(exec, u.view().component(0));
    const auto uy = to_doubles(exec, u.view().component(1));
    double max_ux = 0.0;
    for (std::size_t i = 0; i < n_cells; ++i) {
        check(std::isfinite(ux[i]) && std::isfinite(uy[i]), "Quadratic velocity must remain finite");
        max_ux = std::max(max_ux, std::abs(ux[i]));
    }
    check(solver.mass_flux().data() == work.flux.view().component(0).data(), "SIMPLE must use the caller's face flux");
    const auto du_dy = to_doubles(exec, work.grad_u.view().component(1));
    const auto dp_dx = to_doubles(exec, work.grad_p.view().component(0));
    double cell_slope = 0.0;
    double face_slope = 0.0;
    for (std::size_t i = 0; i < dev.layout.required_field_size(); ++i) {
        check(std::isfinite(du_dy[i]) && std::isfinite(dp_dx[i]), "nonfinite physical derivative");
        auto& slope = i < n_cells ? cell_slope : face_slope;
        slope = std::max(slope, std::abs(du_dy[i]));
    }
    check(cell_slope > 0.1 && face_slope > 0.1, "missing cell or boundary gradient in quadratic run");
    check(max_ux > 0.1, "Quadratic Poiseuille iterations must develop nontrivial flow");
}

/// @brief Regression: closed box with `Storage = float` must reject a small real boundary imbalance
/// (`1.0` in vs `1.00005` out) even when `absolute_tolerance = 0` and `relative_tolerance = 1e-10`.
void reject_small_imbalance_fp32_storage(const Exec& exec) {
    const auto fix = test_incompressible::make_quad_box_mesh(4, 4, 1.0, 1.0, 1.0);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(dev.layout, Model{{Real{1}}});
    mgr.set(0, bp::VelocityInlet<Real>{Vec{Real{1.0}, Real{0}, Real{0}}, Real{0}});
    mgr.set(1, bp::VelocityInlet<Real>{Vec{Real{1.00005}, Real{0}, Real{0}}, Real{0}});
    mgr.set(2, bp::AdiabaticWall<Real>{});
    mgr.set(3, bp::AdiabaticWall<Real>{});
    mgr.set(4, bp::Symmetry{});
    mgr.set(5, bp::Symmetry{});
    mgr.finalize();

    fields::FieldStorage<float, 3, Exec> u("test/u_fp32_imb", dev.layout.required_field_size(),
                                           fields::FieldLocation::CellExtnd, exec);
    fields::FieldStorage<float, 1, Exec> p("test/p_fp32_imb", dev.layout.required_field_size(),
                                           fields::FieldLocation::CellExtnd, exec);
    u.fill_async(exec, 0.0f);
    p.fill_async(exec, 0.0f);
    exec.fence("test init");

    si::Options opt;
    opt.density = 1.0;
    opt.max_iterations = 2;
    opt.compatibility.absolute_tolerance = 0.0;
    opt.compatibility.relative_tolerance = 1.0e-10;
    opt.compatibility.fail_on_incompatible = true;

    FlowWorkspace<float> work(p.view().size(), fix.host.n_faces, exec);
    si::SimpleSolver<Exec, Real, float> solver(
        fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
        fix.halo_plan(), u.view(), p.view(),
        work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, mpi::CommView::world(), exec);
    (void)solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{1}});
}

/// @brief Regression: with `Storage = float`, compatible closed internal flow passes strict tolerances,
/// `fail_on_incompatible = false` reports the pre-pinning imbalance without aborting, and user
/// `absolute_tolerance` keeps its intended meaning.
void test_compatibility_fp32_storage(const Exec& exec) {
    const mpi::CommView comm = mpi::CommView::world();
    const auto fix = test_incompressible::make_quad_box_mesh(4, 4, 1.0, 1.0, 1.0);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);

    // A. Compatible closed cavity with significant internal flow passes abs_tol = 0, rel_tol = 1e-10.
    {
        bp::Manager<Model, Exec, Real> mgr(dev.layout, Model{{Real{1}}});
        bind_cavity_bc(mgr, Real{1.0});

        fields::FieldStorage<float, 3, Exec> u("test/u_cav_fp32", dev.layout.required_field_size(),
                                               fields::FieldLocation::CellExtnd, exec);
        fields::FieldStorage<float, 1, Exec> p("test/p_cav_fp32", dev.layout.required_field_size(),
                                               fields::FieldLocation::CellExtnd, exec);
        auto uh = Kokkos::create_mirror_view(u.view().kokkos_view());
        Kokkos::deep_copy(uh, 0.0f);
        for (LocalIndex c = 0; c < fix.host.n_own; ++c) {
            const auto k = static_cast<std::size_t>(c);
            const double x = static_cast<double>(fix.host.cell_centroid_x[k]);
            const double y = static_cast<double>(fix.host.cell_centroid_y[k]);
            uh(k, 0) = static_cast<float>(10.0 * (y - 0.5));
            uh(k, 1) = static_cast<float>(-10.0 * (x - 0.5));
        }
        Kokkos::deep_copy(exec, u.view().kokkos_view(), uh);
        p.fill_async(exec, 0.0f);
        exec.fence("test cav fp32 init");

        si::Options opt;
        opt.density = 1.0;
        opt.max_iterations = 5;
        opt.compatibility.absolute_tolerance = 0.0;
        opt.compatibility.relative_tolerance = 1.0e-10;
        opt.compatibility.fail_on_incompatible = true;

        FlowWorkspace<float> work(p.view().size(), fix.host.n_faces, exec);
        si::SimpleSolver<Exec, Real, float> solver(
            fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
            fix.halo_plan(), u.view(), p.view(),
            work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
        const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{1}});
        check(!res.pressure_anchored, "closed cavity must remain unanchored");
        check(res.iterations >= 1, "closed cavity must execute at least one iteration");
    }

    // B & C. Imbalanced box (1.0 in vs 1.00005 out) with fail_on_incompatible = false and with permissive abs_tol.
    {
        bp::Manager<Model, Exec, Real> mgr(dev.layout, Model{{Real{1}}});
        mgr.set(0, bp::VelocityInlet<Real>{Vec{Real{1.0}, Real{0}, Real{0}}, Real{0}});
        mgr.set(1, bp::VelocityInlet<Real>{Vec{Real{1.00005}, Real{0}, Real{0}}, Real{0}});
        mgr.set(2, bp::AdiabaticWall<Real>{});
        mgr.set(3, bp::AdiabaticWall<Real>{});
        mgr.set(4, bp::Symmetry{});
        mgr.set(5, bp::Symmetry{});
        mgr.finalize();

        // B. Nonfatal mode must report pre-pinning imbalance instead of aborting.
        {
            fields::FieldStorage<float, 3, Exec> u("test/u_nf_fp32", dev.layout.required_field_size(),
                                                   fields::FieldLocation::CellExtnd, exec);
            fields::FieldStorage<float, 1, Exec> p("test/p_nf_fp32", dev.layout.required_field_size(),
                                                   fields::FieldLocation::CellExtnd, exec);
            u.fill_async(exec, 0.0f);
            p.fill_async(exec, 0.0f);
            exec.fence("test nf init");

            si::Options opt;
            opt.density = 1.0;
            opt.max_iterations = 1;
            opt.compatibility.absolute_tolerance = 0.0;
            opt.compatibility.relative_tolerance = 1.0e-10;
            opt.compatibility.fail_on_incompatible = false;

            FlowWorkspace<float> work(p.view().size(), fix.host.n_faces, exec);
            si::SimpleSolver<Exec, Real, float> solver(
                fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
                fix.halo_plan(), u.view(), p.view(),
                work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
            const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{1}});
            check(!res.pressure_anchored, "imbalanced closed box must remain unanchored");
            check(std::abs(res.history[0].pressure_compatibility_imbalance) >= 4.0e-5,
                  "pre-pinning compatibility imbalance must reflect the 5e-5 mass defect");
        }

        // C. User absolute_tolerance = 1e-4 allows the 5e-5 defect even with fail_on_incompatible = true.
        {
            fields::FieldStorage<float, 3, Exec> u("test/u_at_fp32", dev.layout.required_field_size(),
                                                   fields::FieldLocation::CellExtnd, exec);
            fields::FieldStorage<float, 1, Exec> p("test/p_at_fp32", dev.layout.required_field_size(),
                                                   fields::FieldLocation::CellExtnd, exec);
            u.fill_async(exec, 0.0f);
            p.fill_async(exec, 0.0f);
            exec.fence("test at init");

            si::Options opt;
            opt.density = 1.0;
            opt.max_iterations = 1;
            opt.compatibility.absolute_tolerance = 1.0e-4;
            opt.compatibility.relative_tolerance = 1.0e-10;
            opt.compatibility.fail_on_incompatible = true;

            FlowWorkspace<float> work(p.view().size(), fix.host.n_faces, exec);
            si::SimpleSolver<Exec, Real, float> solver(
                fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
                fix.halo_plan(), u.view(), p.view(),
                work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
            const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{1}});
            check(!res.pressure_anchored && res.iterations == 1,
                  "user absolute_tolerance must allow imbalances within the requested bound");
        }
    }

    // D. Compatible unit inflow/outflow with FP32 rounding (~2.98e-8) passes default tolerances
    // for both FP32 storage (`(Real, float)`) and FP32 compute with FP64 storage (`(float, double)`).
    check_balanced_third_split<Real, float>(exec, fix, comm);
    check_balanced_third_split<float, double>(exec, fix, comm);
}

/// @brief Regression: hydrostatic balance (`rho = 1`, `u = 0`, `p = y`, `f = (0, 1, 0)`) preserves rest
/// with consistent physical pressure BCs, while keeping default behavior and pure-Neumann `p'` unchanged.
void test_hydrostatic_body_force(const Exec& exec) {
    const mpi::CommView comm = mpi::CommView::world();
    const auto fix = test_incompressible::make_quad_box_mesh(4, 4, 1.0, 1.0, 1.0);
    test_incompressible::DeviceFixture<Exec, Real> dev(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(dev.layout, Model{{Real{1}}});
    mgr.set(0, bp::AdiabaticWall<Real>{});
    mgr.set(1, bp::AdiabaticWall<Real>{});
    mgr.set(2, bp::AdiabaticWall<Real>{});
    mgr.set(3, bp::AdiabaticWall<Real>{});
    mgr.set(4, bp::Symmetry{});
    mgr.set(5, bp::Symmetry{});
    mgr.finalize();

    // Physically consistent Neumann BCs for p = y: dp/dn = f . n.
    bs::Manager<Exec, Real> p_bc(dev.layout);
    p_bc.set(0, bs::NormalGradient<Real>{Real{0}});
    p_bc.set(1, bs::NormalGradient<Real>{Real{0}});
    p_bc.set(2, bs::NormalGradient<Real>{Real{-1}});
    p_bc.set(3, bs::NormalGradient<Real>{Real{1}});
    p_bc.set(4, bs::NormalGradient<Real>{Real{0}});
    p_bc.set(5, bs::NormalGradient<Real>{Real{0}});
    p_bc.finalize();

    const ConstantBodyForce gravity{Vec{Real{0}, Real{1}, Real{0}}};
    const auto init_hydrostatic = [&](auto& u, auto& p) {
        u.fill_async(exec, Storage{0});
        auto ph = Kokkos::create_mirror_view(p.view().component(0));
        Kokkos::deep_copy(ph, Storage{0});
        for (LocalIndex c = 0; c < fix.host.n_own; ++c) {
            const auto k = static_cast<std::size_t>(c);
            ph(k) = static_cast<Storage>(fix.host.cell_centroid_y[k]);
        }
        Kokkos::deep_copy(exec, p.view().component(0), ph);
        exec.fence("test hydrostatic init");
    };

    const double tol = precision_tol(1.0e-12, 1.0, 64.0);

    // A. Consistent physical pressure BCs preserve exact hydrostatic rest on iteration 1 (steady).
    {
        fields::FieldStorage<Storage, 3, Exec> u("test/u_hyd", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        fields::FieldStorage<Storage, 1, Exec> p("test/p_hyd", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        init_hydrostatic(u, p);

        si::Options opt;
        opt.density = 1.0;
        opt.max_iterations = 2;
        opt.momentum_tolerance = std::max(1.0e-12, tol);
        opt.continuity_tolerance = std::max(1.0e-12, tol);

        FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
        si::SimpleSolver<Exec, Real, Storage> solver(
            fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
            fix.halo_plan(), u.view(), p.view(),
            work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
        const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{1}}, gravity, p_bc);
        check(!res.pressure_anchored, "closed hydrostatic box must keep pure-Neumann p' projection");
        check(res.history[0].total_momentum_residual <= tol,
              "hydrostatic momentum residual on iteration 1 must vanish to roundoff: " +
                  std::to_string(res.history[0].total_momentum_residual));

        const auto ux = to_doubles(exec, u.view().component(0));
        const auto uy = to_doubles(exec, u.view().component(1));
        const auto uz = to_doubles(exec, u.view().component(2));
        const auto pv = to_doubles(exec, p.view().component(0));
        double max_u = 0.0;
        double max_p_err = 0.0;
        for (LocalIndex c = 0; c < fix.host.n_own; ++c) {
            const auto k = static_cast<std::size_t>(c);
            max_u = std::max({max_u, std::abs(ux[k]), std::abs(uy[k]), std::abs(uz[k])});
            max_p_err = std::max(max_p_err, std::abs(pv[k] - static_cast<double>(fix.host.cell_centroid_y[k])));
        }
        check(max_u <= tol, "hydrostatic velocity must stay zero to roundoff: max_u=" + std::to_string(max_u));
        check(max_p_err <= tol, "hydrostatic pressure must stay equal to y: err=" + std::to_string(max_p_err));
    }

    // B. Consistent physical pressure BCs also preserve rest in transient advance().
    {
        fields::FieldStorage<Storage, 3, Exec> u("test/u_hyd_tr", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        fields::FieldStorage<Storage, 1, Exec> p("test/p_hyd_tr", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        init_hydrostatic(u, p);

        si::Options opt;
        opt.density = 1.0;
        opt.time_scheme = numerics::time::Scheme::BackwardEuler;
        opt.time_step = 0.1;
        opt.max_iterations = 2;
        opt.momentum_tolerance = std::max(1.0e-12, tol);
        opt.continuity_tolerance = std::max(1.0e-12, tol);

        FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
        si::SimpleSolver<Exec, Real, Storage> solver(
            fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
            fix.halo_plan(), u.view(), p.view(),
            work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
        solver.initialize_history(mgr, Real{0});
        const auto sr = solver.advance(mgr, transport::UniformCoefficient<Real>{Real{1}}, gravity, p_bc);
        check(!sr.solve.pressure_anchored, "transient hydrostatic box must keep pure-Neumann p' projection");
        check(sr.solve.history[0].total_momentum_residual <= tol,
              "transient hydrostatic momentum residual must vanish to roundoff");
    }

    // C. Default projection (omitting p_bc) preserves previous NormalGradient{0} behavior.
    {
        fields::FieldStorage<Storage, 3, Exec> u("test/u_hyd_def", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        fields::FieldStorage<Storage, 1, Exec> p("test/p_hyd_def", dev.layout.required_field_size(),
                                                 fields::FieldLocation::CellExtnd, exec);
        init_hydrostatic(u, p);

        si::Options opt;
        opt.density = 1.0;
        opt.max_iterations = 1;

        FlowWorkspace<Storage> work(p.view().size(), fix.host.n_faces, exec);
        si::SimpleSolver<Exec, Real, Storage> solver(
            fix.host, dev.mesh.view(), dev.connectivity.view(), dev.geometry.view(),
            fix.halo_plan(), u.view(), p.view(),
            work.grad_u.view(), work.grad_p.view(), work.flux.view(), opt, comm, exec);
        const auto res = solver.solve_steady(mgr, transport::UniformCoefficient<Real>{Real{1}}, gravity);
        check(res.iterations == 1, "default hydrostatic comparison expects one iteration");
        const auto uy = to_doubles(exec, u.view().component(1));
        double max_uy = 0.0;
        for (LocalIndex c = 0; c < fix.host.n_own; ++c)
            max_uy = std::max(max_uy, std::abs(uy[static_cast<std::size_t>(c)]));
        check(max_uy > 1.0e-3,
              "default zero-gradient pressure BC reproduces the spurious hydrostatic velocity");
    }
}

template<void (*Fn)(const Exec&)>
void with_runtime(const Exec& exec) {
    linalg::Runtime runtime(mpi::CommView::world());
    Fn(exec);
}

} // namespace

int main(int argc, char** argv) {
    constexpr std::array cases{
        test::Case{"poiseuille_steady", with_runtime<test_poiseuille_steady>},
        test::Case{"poiseuille_transient", with_runtime<test_poiseuille_transient>},
        test::Case{"lid_driven_cavity", with_runtime<test_lid_driven_cavity>},
        test::Case{"taylor_green_temporal", with_runtime<test_taylor_green_temporal>},
        test::Case{"nonorthogonal_poiseuille", with_runtime<test_nonorthogonal_poiseuille>},
        test::Case{"variable_viscosity_and_thermal", with_runtime<test_variable_viscosity_and_thermal>},
        test::Case{"mixed_fp32_smoke", with_runtime<test_mixed_fp32_smoke>},
        test::Case{"quadratic_without_limiter_extended_fields", with_runtime<test_quadratic_without_limiter_extended_fields>},
        test::Case{"compatibility_fp32_storage", with_runtime<test_compatibility_fp32_storage>},
        test::Case{"hydrostatic_body_force", with_runtime<test_hydrostatic_body_force>},
        test::Case{"distributed", with_runtime<test_distributed>},
        test::Case{"reject_bad_density", with_runtime<reject_bad_density>},
        test::Case{"reject_bad_velocity_relaxation", with_runtime<reject_bad_velocity_relaxation>},
        test::Case{"reject_bad_pressure_relaxation", with_runtime<reject_bad_pressure_relaxation>},
        test::Case{"reject_duplicate_tags", with_runtime<reject_duplicate_tags>},
        test::Case{"reject_negative_nonorth_correctors", with_runtime<reject_negative_nonorth_correctors>},
        test::Case{"reject_incompatible_neumann", with_runtime<reject_incompatible_neumann>},
        test::Case{"reject_small_imbalance_fp32_storage", with_runtime<reject_small_imbalance_fp32_storage>},
        test::Case{"reject_steady_on_transient", with_runtime<reject_steady_on_transient>},
        test::Case{"reject_advance_without_history", with_runtime<reject_advance_without_history>},
        test::Case{"reject_thermal_tag_collision", with_runtime<reject_thermal_tag_collision>}};
    return test::run(argc, argv, "solvers.incompressible", cases);
}
