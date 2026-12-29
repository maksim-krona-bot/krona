#pragma once

#include <krona/transport/turbulence/boundary/projection.hpp>

namespace krona::transport::turbulence::sa {

/// @brief Sets nu_tilde to zero at every no-slip wall, including moving walls.
/// @tparam Manager Physical boundary manager that outlives the view.
/// @tparam Inlet,Backflow Numbers, device profiles or host patch selectors for nu_tilde.
/// @param manager Flow patches shared with the SA equation.
/// @param inlet Prescribed nu_tilde on inlets and incoming far-field faces.
/// @param backflow Prescribed nu_tilde if mass enters through a pressure outlet.
/// @return Scalar boundary view that preserves signed SA-neg data.
template<class Manager, class Inlet = std::monostate, class Backflow = std::monostate>
[[nodiscard]] auto boundary_view(const Manager& manager, Inlet inlet = {}, Backflow backflow = {}) {
    using Real = typename Manager::real_type;
    return turbulence::boundary_view(manager, boundary::scalar::FixedValue<Real>{Real{0}},
                                     std::move(inlet), std::move(backflow));
}

/// @brief Prevents borrowing a temporary manager.
/// @tparam Manager Physical manager type.
/// @tparam Args Optional inlet and backflow data.
template<class Manager, class... Args>
void boundary_view(const Manager&&, Args&&...) = delete;

} // namespace krona::transport::turbulence::sa
