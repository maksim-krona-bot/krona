#pragma once

#include <krona/boundary/patch_manager.hpp>
#include <krona/boundary/scalar/conditions.hpp>
#include <krona/boundary/scalar/configuration.hpp>

namespace krona::boundary::scalar::detail {

/// @brief Checks the provider carried by each scalar condition and identifies flux conditions.
struct Binding : PatchPolicy {
    static constexpr const char* label = "boundary/scalar/for_each_face"; ///< Kernel name.

    /// @brief Identifies conditions that convert a prescribed flux to a gradient.
    /// @tparam C Registered scalar condition.
    template<class C>
    static constexpr bool needs_law = requires_flux_law<C>;
};

/// @brief Builds a typed condition from one numeric or field-backed parameter.
/// @tparam Real Arithmetic type of the face relation.
/// @tparam Provider Constant or callable parameter provider.
/// @tparam Assign Host callback installing one registered condition.
/// @param kind Parsed scalar condition kind.
/// @param provider Parameter in the selected precision.
/// @param assign Callback for the current slot.
template<class Real, class Provider, class Assign>
void bind_parameter(Kind kind, const Provider& provider, const Assign& assign) {
    switch (kind) {
        case Kind::FixedValue: assign(fixed_value<Real>(provider)); return;
        case Kind::NormalGradient: assign(normal_gradient<Real>(provider)); return;
        case Kind::FixedFlux: assign(fixed_flux<Real>(provider)); return;
    }
    mpi::fatal("Scalar boundary: unknown condition kind");
}

} // namespace krona::boundary::scalar::detail
