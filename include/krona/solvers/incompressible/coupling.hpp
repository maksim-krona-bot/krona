#pragma once

namespace krona::solvers::incompressible {

/// @brief Connects a transport equation to SIMPLE for one solve or time step.
/// @tparam Equation Supplies effective viscosity and updates its fields after pressure correction.
/// @tparam Boundary Scalar projection borrowing the physical manager.
template<class Equation, class Boundary>
struct CoupledTransport {
    Equation& equation; ///< Keep this object across time steps. It owns the accepted history.
    Boundary boundary;  ///< Data for this equation at the flow patches.
};

namespace detail {

/// @brief Distinguishes an active equation from an ordinary viscosity provider.
/// @tparam T Second argument of solve_steady or advance.
template<class T> inline constexpr bool coupled = false;
template<class E, class B> inline constexpr bool coupled<CoupledTransport<E, B>> = true;

} // namespace detail

} // namespace krona::solvers::incompressible
