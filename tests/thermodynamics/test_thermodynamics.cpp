#include <harness/runner.hpp>
#include <harness/snapshot.hpp>

#include <krona/thermodynamics/constant_density.hpp>
#include <krona/thermodynamics/ideal_gas.hpp>

#include <Kokkos_NumericTraits.hpp>

#include <array>
#include <cmath>
#include <limits>

namespace {

using namespace krona::test;
namespace thermo = krona::thermodynamics;

/// @brief Builds a relative-or-absolute tolerance scaled for `R`.
/// @tparam R Floating-point scalar type under test.
/// @param expected Reference magnitude.
/// @param factor Multiplier on the base epsilon-scaled tolerance.
/// @return Tolerance suitable for small thermodynamic evaluations.
template<class R>
R scaled_tolerance(R expected, R factor = R{256}) {
    return factor * std::numeric_limits<R>::epsilon() * Kokkos::max(R{1}, Kokkos::abs(expected));
}

/// @brief Verifies `IdealGas` satisfies `AcousticEOS`, reference-state entropy, inversions, and derivatives.
/// @tparam R Floating-point scalar type under test.
/// @param exec Execution-space instance running the evaluation kernel.
template<class R>
void ideal_gas_impl(const Exec& exec) {
    using Gas = thermo::IdealGas<R>;
    static_assert(thermo::AcousticEOS<Gas, R>);

    // Use non-unit reference values so entropy-reference assumptions cannot hide behind log(1) == 0.
    Gas gas{static_cast<R>(1.4), static_cast<R>(287.05), static_cast<R>(300), static_cast<R>(100000)};
    gas.validate();

    Kokkos::View<R*[16], typename Exec::memory_space> out("thermo/ideal_gas", 1);
    Kokkos::parallel_for("test/thermo_ideal_gas", Policy(exec, 0, 1), KOKKOS_LAMBDA(Index) {
        const R p = static_cast<R>(150000);
        const R T = static_cast<R>(420);
        const auto ref = gas.from_pT(gas.reference_pressure, gas.reference_temperature);
        const auto q = gas.from_pT(p, T);
        const auto from_re = gas.from_rhoe(q.density, q.internal_energy);
        const auto from_ps = gas.from_ps(q.pressure, q.entropy);
        const auto from_hs = gas.from_hs(q.enthalpy, q.entropy);
        const auto d = gas.rhoe_derivatives(q.density, q.internal_energy);

        const R drho = q.density * static_cast<R>(0.01);
        const R de = q.internal_energy * static_cast<R>(0.01);

        out(0, 0) = gas.cp() - gas.cv();
        out(0, 1) = ref.entropy;
        out(0, 2) = ref.internal_energy;
        out(0, 3) = ref.enthalpy;
        out(0, 4) = q.enthalpy - q.internal_energy;
        out(0, 5) = q.pressure / q.density;
        out(0, 6) = from_re.pressure;
        out(0, 7) = from_re.temperature;
        out(0, 8) = from_ps.temperature;
        out(0, 9) = from_hs.pressure;
        out(0, 10) = d.dp_drho_e;
        out(0, 11) = (gas.from_rhoe(q.density + drho, q.internal_energy).pressure -
                      gas.from_rhoe(q.density - drho, q.internal_energy).pressure) /
                     (R{2} * drho);
        out(0, 12) = d.dp_de_rho;
        out(0, 13) = (gas.from_rhoe(q.density, q.internal_energy + de).pressure -
                      gas.from_rhoe(q.density, q.internal_energy - de).pressure) /
                     (R{2} * de);
        out(0, 14) = d.dT_drho_e;
        out(0, 15) = d.dT_de_rho - R{1} / gas.cv();
    });

    const auto h = host_snapshot(exec, out);
    const R p = static_cast<R>(150000);
    const R T = static_cast<R>(420);
    near(h(0, 0), gas.gas_constant, scaled_tolerance(gas.gas_constant), "cp - cv == R");
    near(h(0, 1), R{0}, scaled_tolerance(R{1}), "Entropy vanishes at (p_ref, T_ref)");
    near(h(0, 2), gas.cv() * gas.reference_temperature,
         scaled_tolerance(gas.cv() * gas.reference_temperature),
         "Internal energy uses absolute T, not T_ref");
    near(h(0, 3), gas.cp() * gas.reference_temperature,
         scaled_tolerance(gas.cp() * gas.reference_temperature),
         "Enthalpy uses absolute T, not T_ref");
    near(h(0, 4), h(0, 5), scaled_tolerance(h(0, 5)), "h - e == p / rho");
    near(h(0, 6), p, scaled_tolerance(p), "from_rhoe recovers pressure");
    near(h(0, 7), T, scaled_tolerance(T), "from_rhoe recovers temperature");
    near(h(0, 8), T, scaled_tolerance(T), "from_ps recovers temperature");
    near(h(0, 9), p, scaled_tolerance(p), "from_hs recovers pressure");
    // Central finite difference with 1% step has ~O(1e-4) truncation error.
    near(h(0, 10), h(0, 11), scaled_tolerance(h(0, 11), R{10000}), "dp/drho matches finite difference");
    near(h(0, 12), h(0, 13), scaled_tolerance(h(0, 13), R{10000}), "dp/de matches finite difference");
    equal(h(0, 14), R{0}, "dT/drho at constant e is zero");
    near(h(0, 15), R{0}, scaled_tolerance(R{1}), "dT/de at constant rho is 1/cv");
}

/// @brief Runs `IdealGas` core state and derivative checks in float and double.
void ideal_gas(const Exec& exec) {
    ideal_gas_impl<float>(exec);
    ideal_gas_impl<double>(exec);
}

/// @brief Verifies all three non-aborting `try_acoustic_from_*` overloads match `from_pT`.
/// @tparam R Floating-point scalar type under test.
/// @param exec Execution-space instance running the evaluation kernel.
template<class R>
void acoustic_state_impl(const Exec& exec) {
    using Gas = thermo::IdealGas<R>;
    using Acoustic = thermo::AcousticState<R>;
    Gas gas{};
    gas.validate();

    Kokkos::View<Acoustic*, typename Exec::memory_space> states("thermo/acoustic", 4);
    Kokkos::View<bool*, typename Exec::memory_space> flags("thermo/acoustic_ok", 3);
    Kokkos::parallel_for("test/thermo_acoustic", Policy(exec, 0, 1), KOKKOS_LAMBDA(Index) {
        const auto ref = gas.from_pT(static_cast<R>(101325), static_cast<R>(288.15));
        states(0) = {ref.pressure, ref.temperature, ref.density, ref.internal_energy, ref.sound_speed};
        flags(0) = gas.try_acoustic_from_pT(ref.pressure, ref.temperature, states(1));
        flags(1) = gas.try_acoustic_from_rhoe(ref.density, ref.internal_energy, states(2));
        flags(2) = gas.try_acoustic_from_rhop(ref.density, ref.pressure, states(3));
    });

    const auto s = host_snapshot(exec, states);
    const auto ok = host_snapshot(exec, flags);
    for (std::size_t i = 0; i < 3; ++i) {
        check(ok(i), "Valid try_acoustic_from_* call succeeds");
        const auto& ref = s(0);
        const auto& got = s(i + 1);
        near(got.pressure, ref.pressure, scaled_tolerance(ref.pressure), "Acoustic pressure");
        near(got.temperature, ref.temperature, scaled_tolerance(ref.temperature), "Acoustic temperature");
        near(got.density, ref.density, scaled_tolerance(ref.density), "Acoustic density");
        near(got.internal_energy, ref.internal_energy, scaled_tolerance(ref.internal_energy),
             "Acoustic internal energy");
        near(got.sound_speed, ref.sound_speed, scaled_tolerance(ref.sound_speed), "Acoustic sound speed");
    }
}

/// @brief Runs non-aborting acoustic-state recovery checks in float and double.
void acoustic_state(const Exec& exec) {
    acoustic_state_impl<float>(exec);
    acoustic_state_impl<double>(exec);
}

/// @brief Verifies nonpositive, nonfinite, and overflowing inputs return false without mutating output.
/// @tparam R Floating-point scalar type under test.
/// @param exec Execution-space instance running the rejection kernel.
template<class R>
void acoustic_rejection_impl(const Exec& exec) {
    using Gas = thermo::IdealGas<R>;
    using Acoustic = thermo::AcousticState<R>;
    Gas gas{};
    gas.validate();

    constexpr Acoustic sentinel{R{11}, R{22}, R{33}, R{44}, R{55}};
    Kokkos::View<bool*, typename Exec::memory_space> checks("thermo/acoustic_reject", 4);
    Kokkos::parallel_for("test/thermo_acoustic_reject", Policy(exec, 0, 1), KOKKOS_LAMBDA(Index) {
        const R nan = Kokkos::quiet_NaN_v<R>;
        const R inf = Kokkos::infinity_v<R>;
        const R huge = Kokkos::finite_max_v<R>;
        Acoustic out = sentinel;

        const auto unchanged = [&] {
            return out.pressure == sentinel.pressure && out.temperature == sentinel.temperature &&
                   out.density == sentinel.density && out.internal_energy == sentinel.internal_energy &&
                   out.sound_speed == sentinel.sound_speed;
        };

        const R tiny = static_cast<R>(1e-20);
        checks(0) = !gas.try_acoustic_from_pT(R{0}, R{300}, out) &&
                    !gas.try_acoustic_from_pT(R{-1}, R{300}, out) &&
                    !gas.try_acoustic_from_pT(R{100}, nan, out) &&
                    !gas.try_acoustic_from_pT(R{100}, inf, out) &&
                    !gas.try_acoustic_from_pT(huge, tiny, out) && unchanged();

        checks(1) = !gas.try_acoustic_from_rhoe(R{0}, R{100}, out) &&
                    !gas.try_acoustic_from_rhoe(R{1}, R{-1}, out) &&
                    !gas.try_acoustic_from_rhoe(nan, R{100}, out) &&
                    !gas.try_acoustic_from_rhoe(huge, huge, out) && unchanged();

        checks(2) = !gas.try_acoustic_from_rhop(R{0}, R{100}, out) &&
                    !gas.try_acoustic_from_rhop(R{1}, R{-1}, out) &&
                    !gas.try_acoustic_from_rhop(inf, R{100}, out) &&
                    !gas.try_acoustic_from_rhop(tiny, huge, out) && unchanged();

        checks(3) = !gas.try_acoustic_from_pT(R{100}, huge, out) && unchanged();
    });

    const auto h = host_snapshot(exec, checks);
    check(h(0), "try_acoustic_from_pT rejects invalid inputs and keeps output unchanged");
    check(h(1), "try_acoustic_from_rhoe rejects invalid inputs and keeps output unchanged");
    check(h(2), "try_acoustic_from_rhop rejects invalid inputs and keeps output unchanged");
    check(h(3), "try_acoustic_from_pT rejects overflowing sound speed and keeps output unchanged");
}

/// @brief Runs acoustic rejection checks in float and double.
void acoustic_rejection(const Exec& exec) {
    acoustic_rejection_impl<float>(exec);
    acoustic_rejection_impl<double>(exec);
}

/// @brief Verifies `ConstantDensity` and `ThermalConstantDensity` including shifted negative energy.
/// @param exec Execution-space instance running the evaluation kernel.
void constant_density(const Exec& exec) {
    using Liquid = thermo::ConstantDensity<double>;
    using ThermalLiquid = thermo::ThermalConstantDensity<double>;

    const Liquid liquid{998.0};
    liquid.validate();
    const ThermalLiquid thermal{1000.0, 4200.0, 273.0};
    thermal.validate();

    Kokkos::View<double*, typename Exec::memory_space> out("thermo/liquid", 5);
    Kokkos::parallel_for("test/thermo_liquid", Policy(exec, 0, 1), KOKKOS_LAMBDA(Index) {
        out(0) = liquid.density(300.0f);
        out(1) = thermal.density(250.0);
        // Below reference_temperature, negative internal energy is part of the contract.
        out(2) = thermal.internal_energy(263.0);
        out(3) = thermal.internal_energy(300.0);
        out(4) = thermal.enthalpy(100000.0, 300.0);
    });

    const auto h = host_snapshot(exec, out);
    near(h(0), 998.0, 1e-12, "ConstantDensity returns density cast to argument scalar type");
    near(h(1), 1000.0, 1e-12, "ThermalConstantDensity returns constant density");
    near(h(2), -42000.0, 1e-9, "Negative internal energy below T_ref is valid");
    near(h(3), 113400.0, 1e-9, "Internal energy above T_ref");
    near(h(4), 113500.0, 1e-9, "Enthalpy adds p / rho");
}

/// @brief Rejects an ideal gas with `gamma <= 1`.
void reject_bad_gamma(const Exec&) {
    thermo::IdealGas<double>{1.0, 287.05, 1.0, 1.0}.validate();
}

/// @brief Rejects a nonpositive constant density.
void reject_bad_constant_density(const Exec&) {
    thermo::ConstantDensity<double>{0.0}.validate();
}

/// @brief Rejects a thermal liquid with nonpositive specific heat.
void reject_bad_thermal_capacity(const Exec&) {
    thermo::ThermalConstantDensity<double>{1000.0, -10.0, 273.0}.validate();
}

} // namespace

/// @brief Runs thermodynamics unit and validation-rejection cases through the shared test harness.
int main(int argc, char** argv) {
    constexpr std::array cases{
        Case{"ideal_gas", ideal_gas},
        Case{"acoustic_recovery", acoustic_state},
        Case{"acoustic_rejection", acoustic_rejection},
        Case{"constant_density", constant_density},
        Case{"reject_bad_gamma", reject_bad_gamma},
        Case{"reject_bad_constant_density", reject_bad_constant_density},
        Case{"reject_bad_thermal_capacity", reject_bad_thermal_capacity},
    };
    return krona::test::run(argc, argv, "thermodynamics", cases);
}
