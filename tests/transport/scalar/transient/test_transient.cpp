#include <harness/runner.hpp>

#include <krona/transport/transient/operator.hpp>
#include <krona/transport/transient/accepted_history.hpp>
#include <krona/transport/assembly/views.hpp>
#include <krona/transport/scalar/status.hpp>
#include <krona/mpi/collectives.hpp>
#include "test_helpers.hpp"

#include <array>
#include <limits>

namespace {
using namespace krona;
namespace tt = transport::transient;
namespace ts = transport::scalar;
namespace nt = numerics::time;
using Exec = execution::ExecutionSpace;
using Space = typename Exec::memory_space;
using test::check;
 
using namespace krona::test::scalar_transient;

/// @brief Checks Euler/BDF2 weights and exact differentiation of a quadratic with unequal steps.
void coefficients(const Exec&)
{
    const auto e = nt::BackwardEuler{}.coefficients(0.25);
    test::equal(e.weights[0], 4.0, "Euler diagonal");
    test::equal(e.weights[1], -4.0, "Euler history");
    const auto b = nt::Bdf2{}.coefficients(0.25);
    test::equal(b.weights[0], 6.0, "BDF2 diagonal");
    test::equal(b.weights[1], -8.0, "BDF2 newest history");
    test::equal(b.weights[2], 2.0, "BDF2 older history");
    const auto v = nt::Bdf2{}.coefficients(0.3, 0.2);

    // Exact derivative of 2+3*t+4*t*t at t=0.5, for unequal steps.
    // Use exact polynomial values to test variable-step weights independently of assembly.
    const double derivative = v.weights[0]*4.5+v.weights[1]*2.76+v.weights[2]*2.0;
    test::near(derivative, 7.0, 1.e-13, "Variable-step BDF2 differentiates a quadratic");
}

/// @brief Checks additive temporal matrix/RHS assembly against the corresponding residual.
void additive(const Exec& exec)
{
    auto values = input<double>(exec, {10, 20, 30, 40, 50, 60});
    auto rhs = input<double>(exec, {1, 2, 3});
    auto phi = input<double>(exec, {4, 5, 6});
    auto old = input<double>(exec, {2, 3, 4});
    auto mass = input<double>(exec, {2, 4, 6});
    const Entries entries{input<std::size_t>(exec, {2, 0, 4})};
    const auto h = tt::time_history(tt::TimeLevel{tt::UniformMass{3.0}, old});
    const auto derivative = nt::BackwardEuler{}.coefficients(0.5);
    tt::TransientOperator<Exec, double> op(3, exec);
    diagnostics::Status<Exec, ts::DiagnosticGroup, tt::DiagnosticGroup> status(exec);
    auto residual = input<double>(exec, {8, 9, 10});
    test::complete(exec, [&] {
        status.begin_async();
        op.add_system_async(transport::assembly::SystemView{values, rhs, entries}, status, derivative, tt::CellMass{mass}, h);
        op.add_residual_async(phi, residual, status, derivative, tt::CellMass{mass}, h);
        const auto report = status.check();
        check(!ts::has_local_diffusion_anchor(report), "A temporal diagonal is not a diffusion boundary anchor");
    });

    // Compare additive coefficient changes and residuals while checking off-diagonal sentinels.
    const auto a = host_copy(values), b = host_copy(rhs), r = host_copy(residual);
    const auto m = host_copy(mass), x = host_copy(phi), p = host_copy(old);
    const auto map = host_copy(entries.diagonal);
    const std::array<double, 6> original{10, 20, 30, 40, 50, 60};
    for (std::size_t i = 0; i < 3; ++i) {
        const auto entry = map(i);
        const double added_a = 2*m(i), added_b = 6*p(i);
        test::near(a(entry), original[entry]+added_a, 1.e-13, "Preserve existing matrix coefficients");
        test::near(b(i), static_cast<double>(i+1)+added_b, 1.e-13, "Preserve existing RHS");
        test::near(r(i), static_cast<double>(i+8)+added_b-added_a*x(i), 1.e-13, "Residual equals b_time-A_time*phi");
    }
    test::equal(a(1), 20.0, "Off-diagonal entry preserved");
    test::equal(a(3), 40.0, "Off-diagonal entry preserved");
    test::equal(a(5), 60.0, "Off-diagonal entry preserved");

    // Reuse the residual as the RHS for a correction solve. The matrix pass only needs the new-time mass.
    auto correction_values = input<double>(exec, {10, 20, 30, 40, 50, 60});
    status.begin_async();
    op.add_jacobian_async(transport::assembly::MatrixView{correction_values, entries}, status, derivative, tt::CellMass{mass});
    (void)status.check();
    const auto correction_a = host_copy(correction_values);
    const auto correction_rhs = host_copy(residual);
    for (std::size_t entry = 0; entry < original.size(); ++entry)
        test::equal(correction_a(entry), a(entry), "Correction solve uses the same temporal diagonal");
    for (std::size_t i = 0; i < 3; ++i) {
        const double expected = static_cast<double>(i+8)+6*p(i)-2*m(i)*x(i);
        test::equal(correction_rhs(i), expected, "Diagonal-only assembly preserves the correction RHS");
    }
}

/// @brief Checks integrated-quantity conservation when mass varies between time layers.
void conservation(const Exec& exec)
{
    const auto old = input<double>(exec, {3, 6});
    const auto older = input<double>(exec, {1.5, 3});
    const auto current = input<double>(exec, {2, 4});
    const auto volumes = input<double>(exec, {1, 1});
    const auto density = input<double>(exec, {3, 3});
    auto residual = input<double>(exec, {0, 0});
    tt::TransientOperator<Exec, double> op(2, exec);
    tt::AssemblyStatus<Exec> status(exec);

    // All layers have M*phi={6,12}, although mass and scalar vary.
    const auto h = tt::time_history(tt::TimeLevel{tt::UniformMass{2.0}, old},
                                  tt::TimeLevel{tt::UniformMass{4.0}, older});
    test::complete(exec, [&] {
        status.begin_async();
        op.add_residual_async(current, residual, status, nt::Bdf2{}.coefficients(0.3, 0.2),
            tt::DensityVolumeMass{volumes, density}, h);
        static_cast<void>(status.check());
    });
    const auto r = host_copy(residual);
    for (std::size_t i = 0; i < 2; ++i) test::near(r(i), 0.0, 1.e-12, "Conserve integrated quantity for changing mass");
}

/// @brief Checks temporal updates through strided matrix and RHS component views.
void strided(const Exec& exec)
{
    Kokkos::View<float***, Kokkos::LayoutRight, Space> blocks("test/blocks", 2, 3, 3);
    Kokkos::View<float**, Kokkos::LayoutLeft, Space> rhs("test/rhs", 6, 1);
    Kokkos::deep_copy(exec, blocks, 7.f);
    Kokkos::deep_copy(exec, rhs, 11.f);

    // Select one matrix component and an AoS RHS slice; other entries retain sentinels.
    const auto slice = Kokkos::subview(blocks, Kokkos::ALL(), 1, 1);
    using Rhs = Kokkos::View<float*, Kokkos::LayoutStride, Space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    const Rhs b(rhs.data()+rhs.stride(0), Kokkos::LayoutStride(2, 3*rhs.stride(0)));
    const Entries entries{input<std::size_t>(exec, {0, 1})};
    const auto old = input<float>(exec, {2, 3});
    const auto volumes = input<float>(exec, {4, 5});
    tt::AssemblyStatus<Exec> status(exec);
    tt::TransientOperator<Exec, double> op(2, exec);
    test::complete(exec, [&] {
        status.begin_async();
        op.add_system_async(transport::assembly::SystemView{slice, b, entries}, status, nt::BackwardEuler{}.coefficients(0.5),
            tt::DensityVolumeMass{volumes, 2.f}, tt::time_history(tt::TimeLevel{tt::UniformMass{3.f}, old}));
        static_cast<void>(status.check());
    });
    const auto a = host_copy(blocks);
    const auto r = host_copy(rhs);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t row = 0; row < 3; ++row)
            for (std::size_t col = 0; col < 3; ++col)
                test::equal(a(i, row, col), row == 1 && col == 1 ? 7.f+4.f*static_cast<float>(i+4) : 7.f,
                            "Only selected diagonal component changes");
    for (std::size_t i = 0; i < 6; ++i)
        test::equal(r(i, 0), i == 1 ? 23.f : i == 4 ? 29.f : 11.f, "AoS RHS component stride");
}

/// @brief Measures scalar decay error with Euler startup and fixed or alternating time steps.
double decay(const Exec& exec, int steps, bool bdf, bool variable = false)
{
    auto value = input<double>(exec, {1});
    auto previous = input<double>(exec, {1});
    auto older = input<double>(exec, {1});
    auto a = input<double>(exec, {0}), b = input<double>(exec, {0});
    const Entries entries{input<std::size_t>(exec, {0})};
    const double base_dt = 1.0/static_cast<double>(steps);
    double previous_dt = base_dt;
    tt::AssemblyStatus<Exec> status(exec);
    tt::TransientOperator<Exec, double> op(1, exec);
    for (int step = 0; step < steps; ++step) {
        const double dt = base_dt*(variable ? (step%2 == 0 ? 0.8 : 1.2) : 1.0);

        // q'=-q. The spatial reaction is A=1, b=0.
        Kokkos::deep_copy(exec, a, 1.0);
        Kokkos::deep_copy(exec, b, 0.0);
        status.begin_async();
        const auto newest = tt::TimeLevel{tt::UniformMass{1.0}, previous};
        if (bdf && step > 0)
            op.add_system_async(transport::assembly::SystemView{a, b, entries}, status, nt::Bdf2{}.coefficients(dt, previous_dt), tt::UniformMass{1.0},
                tt::time_history(newest, tt::TimeLevel{tt::UniformMass{1.0}, older}));
        else
            op.add_system_async(transport::assembly::SystemView{a, b, entries}, status, nt::BackwardEuler{}.coefficients(dt),
                tt::UniformMass{1.0}, tt::time_history(newest));
        static_cast<void>(status.check());
        const double next = host_copy(b)(0)/host_copy(a)(0);
        Kokkos::deep_copy(exec, value, next);

        // Accept the completed step; never rotate during assembly/outer iterations.
        Kokkos::deep_copy(exec, older, previous);
        Kokkos::deep_copy(exec, previous, value);
        previous_dt = dt;
    }
    exec.fence("Decay history complete");
    return std::abs(host_copy(value)(0)-std::exp(-1.0));
}

/// @brief Checks first-order Euler and second-order BDF2 error reduction under step refinement.
void order(const Exec& exec)
{
    // Halving the time step should reduce Euler error by two and BDF2 error by four.
    const double be_ratio = decay(exec, 20, false)/decay(exec, 40, false);
    const double bdf_ratio = decay(exec, 20, true)/decay(exec, 40, true);
    check(be_ratio > 1.9 && be_ratio < 2.1, "Backward Euler is first order");
    check(bdf_ratio > 3.8 && bdf_ratio < 4.3, "BDF2 with Euler startup is second order");
    const double variable_ratio = decay(exec, 20, true, true)/decay(exec, 40, true, true);
    check(variable_ratio > 3.7 && variable_ratio < 4.4, "Variable-step BDF2 is second order");
}

/// @brief Assembles all five components and exercises two-layer rotation from a strided pack.
void blocks(const Exec& exec)
{
    constexpr int width = 5;
    constexpr std::size_t owned = 2;
    using Field = fields::FieldView<double, width, Space, Kokkos::LayoutRight>;
    Kokkos::View<double*[width], Kokkos::LayoutRight, Space> q("test/q", 3);
    const Field field{typename Field::view_type{q}};
    auto q_host = Kokkos::create_mirror(Kokkos::WithoutInitializing, q);
    tt::AcceptedHistory<double, Exec, void, width> history(owned, exec);

    // Accept t^(n-2), t^(n-1), t^n, then reuse the working field for the candidate.
    for (int level = 0; level <= 3; ++level) {
        for (std::size_t cell = 0; cell < q.extent(0); ++cell)
            for (int c = 0; c < width; ++c)
                q_host(cell, c) = (level + 1) * (static_cast<double>(cell) + c + 1);
        Kokkos::deep_copy(exec, q, q_host);
        if (level < 3) history.accept_step_async(field);
        exec.fence("Test history input ready for overwrite");
    }
    test::equal(history.size(), std::size_t{2}, "Two accepted layers remain after rotation");

    Kokkos::View<double***, Kokkos::LayoutRight, Space> blocks("test/blocks", 4, width, width);
    fields::FieldStorage<double, width, Exec> rhs("test/rhs", owned, fields::FieldLocation::OwnCell, exec);
    fields::FieldStorage<double, width, Exec> residual("test/residual", owned, fields::FieldLocation::OwnCell, exec);
    Kokkos::deep_copy(exec, blocks, 7.0);
    rhs.fill_async(exec, 11.0);
    residual.fill_async(exec, 13.0);
    const Entries entries{input<std::size_t>(exec, {2, 0})};
    const auto volumes = input<double>(exec, {2, 3});
    const auto mass = tt::CellMass{volumes};
    const auto accepted = history.history<2>(mass);
    const auto derivative = nt::Bdf2{}.coefficients(0.5);
    const auto matrix = transport::assembly::BlockView{blocks, entries};
    tt::AssemblyStatus<Exec> status(exec);
    tt::TransientOperator<Exec, double, width> temporal(owned, exec);

    status.begin_async();
    temporal.add_system_async(matrix, rhs.view(), status, derivative, mass, accepted);
    temporal.add_residual_async(field, residual.view(), status, derivative, mass, accepted);
    // Add a separate local pseudo-time shift. This path carries no RHS or history.
    temporal.add_jacobian_async(matrix, status, KOKKOS_LAMBDA(std::size_t cell) {
        return 10.0 + static_cast<double>(cell);
    });
    status.check();

    const auto a = host_copy(blocks);
    const auto b = host_copy(rhs.view().kokkos_view());
    const auto r = host_copy(residual.view().kokkos_view());
    for (std::size_t entry = 0; entry < a.extent(0); ++entry) {
        const double shift = entry == 2 ? 16.0 : entry == 0 ? 20.0 : 0.0;
        for (int row = 0; row < width; ++row)
            for (int col = 0; col < width; ++col)
                test::equal(a(entry, row, col), 7.0 + (row == col ? shift : 0.0), "Additive BSR diagonal");
    }
    for (std::size_t cell = 0; cell < owned; ++cell) {
        const double volume = static_cast<double>(cell) + 2.0;
        for (int c = 0; c < width; ++c) {
            const double base = static_cast<double>(cell) + c + 1.0;
            test::equal(b(cell, c), 11.0 + 10.0 * volume * base, "BDF2 RHS uses the latest two accepted levels");
            test::equal(r(cell, c), 13.0 - 2.0 * volume * base, "BDF2 residual uses the current candidate");
        }
    }
}

/// @brief Exercises single-slot history with a multiplier that changes between steps.
void one_layer_history(const Exec& exec)
{
    tt::AcceptedHistory<double, Exec, double> history(1, exec, 1);
    auto field = input<double>(exec, {2});
    auto mass = input<double>(exec, {3});
    history.accept_step_async(field, mass);
    Kokkos::deep_copy(exec, field, 4.0);
    Kokkos::deep_copy(exec, mass, 5.0);
    history.accept_step_async(field, mass);
    Kokkos::deep_copy(exec, field, 6.0);
    Kokkos::deep_copy(exec, mass, 7.0);

    auto residual = input<double>(exec, {0});
    tt::TransientOperator<Exec, double> temporal(1, exec);
    tt::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    temporal.add_residual_async(field, residual, status, nt::BackwardEuler{}.coefficients(0.5),
                                tt::CellMass{mass}, history.history<1>());
    status.check();
    test::equal(history.size(), std::size_t{1}, "Backward Euler retains one layer");
    test::equal(host_copy(residual)(0), -44.0, "Single-slot history preserves owned values and their multiplier");
}

/// @brief Checks empty system and residual assembly without accessing any entries.
void empty(const Exec& exec)
{
    View<double> values("test/empty", 0);
    Entries entries{View<std::size_t>("test/empty_map", 0)};
    tt::AssemblyStatus<Exec> status(exec);
    tt::TransientOperator<Exec, double> op(0, exec);
    status.begin_async();
    const auto h = tt::time_history(tt::TimeLevel{tt::UniformMass{1.0}, values});
    op.add_system_async(transport::assembly::SystemView{values, values, entries}, status, nt::BackwardEuler{}.coefficients(1.0), tt::UniformMass{1.0}, h);
    op.add_residual_async(values, values, status, nt::BackwardEuler{}.coefficients(1.0), tt::UniformMass{1.0}, h);
    static_cast<void>(status.check());
}



// Both input arrays are float. Their product must be formed in the operator's
// double precision, including historical layers, before any storage conversion.
/// @brief Checks mass products in operator precision before destination storage conversion.
void mass_precision(const Exec& exec)
{
    const auto volumes = input<float>(exec, {1.e20f, 1.e-30f, 1.00000011920928955078125f});
    const auto density = input<float>(exec, {1.e20f, 1.e-20f, 1.00000011920928955078125f});
    const auto old = input<double>(exec, {3, 3, 3});
    const auto current = input<double>(exec, {2, 2, 2});
    auto values = input<double>(exec, {0, 0, 0});
    auto rhs = input<double>(exec, {0, 0, 0});
    auto residual = input<double>(exec, {0, 0, 0});
    const Entries entries{input<std::size_t>(exec, {0, 1, 2})};
    const auto mass = tt::DensityVolumeMass{volumes, density};
    const auto derivative = nt::BackwardEuler{}.coefficients(0.5);
    const auto history = tt::time_history(tt::TimeLevel{mass, old});
    tt::TransientOperator<Exec, double> op(3, exec);
    tt::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    op.add_system_async(transport::assembly::SystemView{values, rhs, entries}, status, derivative, mass, history);
    op.add_residual_async(current, residual, status, derivative, mass, history);
    static_cast<void>(status.check());
    const auto hv = host_copy(volumes);
    const auto hd = host_copy(density);
    const auto a = host_copy(values);
    const auto b = host_copy(rhs);
    const auto r = host_copy(residual);
    for (std::size_t i = 0; i < 3; ++i) {
        const double expected = static_cast<double>(hv(i))*static_cast<double>(hd(i));
        test::near(a(i)/(2*expected), 1.0, 2.e-15, "Current mass product uses computation precision");
        test::near(b(i)/(6*expected), 1.0, 2.e-15, "History mass product uses computation precision");
        test::near(r(i)/(2*expected), 1.0, 2.e-15, "Residual mass product uses computation precision");
    }

    // Exercise the scalar-density branch as well, without a temporary mass array.
    Kokkos::deep_copy(exec, values, 0.0);
    Kokkos::deep_copy(exec, rhs, 0.0);
    const auto scalar_mass = tt::DensityVolumeMass{volumes, 1.e20f};
    const auto scalar_history = tt::time_history(tt::TimeLevel{scalar_mass, old});
    status.begin_async();
    op.add_system_async(transport::assembly::SystemView{values, rhs, entries}, status, derivative, scalar_mass, scalar_history);
    static_cast<void>(status.check());
    const auto scalar_a = host_copy(values);
    for (std::size_t i = 0; i < 3; ++i) {
        const double expected = static_cast<double>(hv(i))*static_cast<double>(1.e20f);
        test::near(scalar_a(i)/(2*expected), 1.0, 2.e-15, "Scalar density uses computation precision");
    }
}

// An explicit float operator must override a potentially double ComputeReal.
// These inputs distinguish casting each factor from casting their double product.
/// @brief Checks that an explicit float operator selects mass-product arithmetic.
void precision_selection(const Exec& exec)
{
    const auto volumes = input<double>(exec, {1024.00004});
    const auto density = input<double>(exec, {1024.00004});
    const auto old = input<float>(exec, {0});
    auto values = input<float>(exec, {0});
    auto rhs = input<float>(exec, {0});
    const Entries entries{input<std::size_t>(exec, {0})};
    tt::TransientOperator<Exec, float> op(1, exec);
    tt::AssemblyStatus<Exec> status(exec);
    const auto history = tt::time_history(tt::TimeLevel{tt::UniformMass{1.f}, old});
    status.begin_async();
    op.add_system_async(transport::assembly::SystemView{values, rhs, entries}, status,
        nt::BackwardEuler{}.coefficients(1.f), tt::DensityVolumeMass{volumes, density}, history);
    static_cast<void>(status.check());
    const auto a = host_copy(values);
    test::equal(a(0), 1048576.f, "Operator Real selects mass multiplication precision");
}

/// @brief Supplies cell-dependent mass while checking the size_t callable-index contract.
struct CustomMass {
    // Index deduction must remain size_t: this is the existing mass(cell) contract.
    template<class Index>
    KOKKOS_INLINE_FUNCTION double operator()(Index i) const
    {
        static_assert(std::is_same_v<Index, std::size_t>);
        return 2.0+static_cast<double>(i);
    }
};

/// @brief Checks custom mass callables for current and historical time layers.
void custom_mass(const Exec& exec)
{
    auto values = input<double>(exec, {0, 0});
    auto rhs = input<double>(exec, {0, 0});
    const auto old = input<double>(exec, {3, 4});
    const Entries entries{input<std::size_t>(exec, {0, 1})};
    tt::TransientOperator<Exec, double> op(2, exec);
    tt::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    op.add_system_async(transport::assembly::SystemView{values, rhs, entries}, status,
        nt::BackwardEuler{}.coefficients(1.0), CustomMass{},
        tt::time_history(tt::TimeLevel{CustomMass{}, old}));
    static_cast<void>(status.check());
    const auto a = host_copy(values);
    const auto b = host_copy(rhs);
    test::equal(a(0), 2.0, "Custom mass current layer");
    test::equal(a(1), 3.0, "Custom mass current layer index");
    test::equal(b(0), 6.0, "Custom mass history layer");
    test::equal(b(1), 12.0, "Custom mass history layer index");
}

/// @brief Checks empty ownership, untouched tails and completion of a rank-local batch.
void empty_rank(const Exec& exec)
{
    const auto comm = mpi::CommView::world();
    const std::size_t owned = comm.size() > 1 && comm.rank()+1 == comm.size() ? 0 : 1;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Poison entries outside local ownership to detect unintended reads on empty ranks.
    const auto old = input<double>(exec, {3, nan});
    const auto current = input<double>(exec, {2, nan});
    const auto volumes = input<double>(exec, {4, nan});
    auto values = input<double>(exec, {0});
    auto backing = input<double>(exec, {0, 7});
    auto residual = input<double>(exec, {0, 7});
    const auto map = input<std::size_t>(exec, {0});
    const Entries entries{Kokkos::subview(map, std::pair<std::size_t, std::size_t>{0, owned})};
    const auto rhs = Kokkos::subview(backing, std::pair<std::size_t, std::size_t>{0, owned});
    const auto mass = tt::DensityVolumeMass{volumes, 2.0};
    const auto history = tt::time_history(tt::TimeLevel{mass, old});
    tt::TransientOperator<Exec, double> op(owned, exec);
    diagnostics::Status<Exec, ts::DiagnosticGroup, tt::DiagnosticGroup> status(exec);
    status.begin_async();
    op.add_system_async(transport::assembly::SystemView{values, rhs, entries}, status,
        nt::BackwardEuler{}.coefficients(1.0), mass, history);
    op.add_residual_async(current, residual, status,
        nt::BackwardEuler{}.coefficients(1.0), mass, history);
    static_cast<void>(status.check());
    const auto b = host_copy(backing);
    const auto r = host_copy(residual);
    test::equal(b(1), 7.0, "RHS tail untouched");
    test::equal(r(1), 7.0, "Residual tail untouched");
    test::equal(b(0), owned == 0 ? 0.0 : 24.0, "Local empty/owned RHS");
    test::equal(r(0), owned == 0 ? 0.0 : 8.0, "Local empty/owned residual");

    // Only rank zero checks this batch. Its peers go straight to the barrier.
    if (comm.rank() == 0) {
        status.begin_async();
        const auto report = status.check();
        check(!ts::has_local_diffusion_anchor(report), "An empty batch contains no diffusion anchors");
    }
    mpi::barrier(comm);
}

/// @brief Triggers an invalid assembly input, access state or unrepresentable destination update.
void rejection(const Exec& exec, std::string_view name)
{
    auto a = input<float>(exec, {0}), b = input<float>(exec, {0});
    auto old = input<double>(exec, {name == "bad_state" ? std::numeric_limits<double>::quiet_NaN() : 2.0});
    Entries entries{input<std::size_t>(exec, {name == "bad_entry" ? 3u : 0u})};
    tt::AssemblyStatus<Exec> status(exec);
    tt::TransientOperator<Exec, double> op(1, exec);
    if (name != "not_started") status.begin_async();
    const auto derivative = nt::BackwardEuler{}.coefficients(name == "overflow" ? 1.e-100 : 1.0);
    const auto mass = tt::UniformMass{name == "bad_mass" ? -1.0 : 1.0};
    const auto history = tt::time_history(tt::TimeLevel{tt::UniformMass{1.0}, old});
    op.add_system_async(transport::assembly::SystemView{a, b, entries}, status, derivative, mass, history);
    static_cast<void>(status.check());
    check(false, "Expected rejection");
}

/// @brief Rejects nonpositive current cell mass.
void bad_mass(const Exec& e) { rejection(e, "bad_mass"); }

/// @brief Rejects a nonfinite historical state.
void bad_state(const Exec& e) { rejection(e, "bad_state"); }

/// @brief Rejects a diagonal-entry index outside coefficient storage.
void bad_entry(const Exec& e) { rejection(e, "bad_entry"); }

/// @brief Reports an invalid local diagonal through standalone temporal diagnostics.
/// @param exec Execution instance shared by the temporal operator and status.
void standalone_bad_diagonal(const Exec& exec)
{
    const auto values = input<double>(exec, {0});
    const Entries entries{input<std::size_t>(exec, {0})};
    tt::TransientOperator<Exec, double> op(1, exec);
    tt::AssemblyStatus<Exec> status(exec);

    status.begin_async();
    test::check(status.pending() && status.execution_space_instance() == exec, "Standalone batch is open");
    op.add_jacobian_async(transport::assembly::MatrixView{values, entries}, status,
                         KOKKOS_LAMBDA(std::size_t) { return -1.0; });
    status.check();
    check(false, "The standalone batch must report a nonpositive local coefficient");
}

/// @brief Rejects a temporal contribution unrepresentable in float destination storage.
void overflow(const Exec& e) { rejection(e, "overflow"); }

/// @brief Rejects assembly before the status object begins a new operation.
void not_started(const Exec& e) { rejection(e, "not_started"); }


/// @brief Rejects negative mass factors even when their product would be positive.
void invalid_product(const Exec& exec)
{
    auto values = input<double>(exec, {0});
    auto rhs = input<double>(exec, {0});
    const auto volumes = input<float>(exec, {-2.f});
    const auto old = input<double>(exec, {1});
    const Entries entries{input<std::size_t>(exec, {0})};
    const auto mass = tt::DensityVolumeMass{volumes, -3.f};
    tt::TransientOperator<Exec, double> op(1, exec);
    tt::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    op.add_system_async(transport::assembly::SystemView{values, rhs, entries}, status,
        nt::BackwardEuler{}.coefficients(1.0), mass,
        tt::time_history(tt::TimeLevel{tt::UniformMass{1.0}, old}));
    static_cast<void>(status.check());
    check(false, "Negative mass factors must fail even if their product is positive");
}

/// @brief Rejects a zero current time step.
void zero_step(const Exec&)
{
    static_cast<void>(nt::BackwardEuler{}.coefficients(0.0));
    check(false, "Zero time step must fail");
}

/// @brief Rejects a negative previous BDF2 time step.
void negative_previous_step(const Exec&)
{
    static_cast<void>(nt::Bdf2{}.coefficients(1.0, -1.0));
    check(false, "Negative previous step must fail");
}

/// @brief Rejects a time step whose reciprocal produces an unrepresentable coefficient.
void coefficient_overflow(const Exec&)
{
    static_cast<void>(nt::BackwardEuler{}.coefficients(std::numeric_limits<double>::denorm_min()));
    check(false, "Overflowing derivative coefficients must fail");
}
} // namespace

/// @brief Runs successful temporal cases together or an explicitly selected failure case.
int main(int argc, char** argv)
{
    const std::array cases{
        test::Case{"coefficients", coefficients}, test::Case{"additive", additive},
        test::Case{"conservation", conservation}, test::Case{"strided", strided},
        test::Case{"order", order}, test::Case{"empty", empty},
        test::Case{"blocks", blocks}, test::Case{"one_layer_history", one_layer_history},
        test::Case{"mass_precision", mass_precision}, test::Case{"precision_selection", precision_selection},
        test::Case{"custom_mass", custom_mass}, test::Case{"empty_rank", empty_rank},
        test::Case{"bad_mass", bad_mass}, test::Case{"bad_state", bad_state},
        test::Case{"bad_entry", bad_entry}, test::Case{"overflow", overflow}, test::Case{"not_started", not_started},
        test::Case{"standalone_bad_diagonal", standalone_bad_diagonal},
        test::Case{"zero_step", zero_step}, test::Case{"negative_previous_step", negative_previous_step},
        test::Case{"coefficient_overflow", coefficient_overflow}, test::Case{"invalid_product", invalid_product}
    };

    // Failure cases are selected explicitly and run in separate processes.
    return test::run(argc, argv, "transport.scalar.transient",
        argc == 1 ? std::span<const test::Case>{cases.data(), 12} : std::span<const test::Case>{cases});
}
