#pragma once

#include <krona/mpi/error.hpp>
#include <krona/numerics/reconstruction/geometry.hpp>

#include <string>
#include <type_traits>

namespace krona::numerics::reconstruction::detail {

/// @brief Statically verifies that Provider's memory space (if declared) is accessible to Exec.
/// @tparam Exec Kokkos execution space running the kernel.
/// @tparam Provider Input, value, or stencil provider type.
template <class Exec, class Provider>
constexpr void require_accessible() {
    if constexpr (requires { typename Provider::memory_space; }) {
        static_assert(Kokkos::SpaceAccessibility<Exec, typename Provider::memory_space>::accessible,
                      "Reconstruction: provider memory is inaccessible");
    }
}

/// @brief Invokes formula.visit_inputs() if the formula exposes borrowed inputs.
/// @tparam Formula Reconstruction scheme type.
/// @tparam Visitor Host callback receiving (name, provider, extent[, InputComponents]).
/// @param formula Scheme instance to inspect.
/// @param extent Required base-cell and sample extents.
/// @param visit Callback forwarded to formula.
template <class Formula, class Visitor>
void visit_formula_inputs(const Formula& formula, StencilExtents extent, const Visitor& visit) {
    if constexpr (requires { formula.visit_inputs(visit, extent); })
        formula.visit_inputs(visit, extent);
}

// NVCC can crash when a scheme uses a generic lambda's default layout argument.
/// @brief Host visitor that checks accessibility, component count and extent of one formula input.
/// @tparam Exec Kokkos execution space running the reconstruction kernel.
/// @tparam Components Number of reconstructed field variables.
template <class Exec, std::size_t Components>
struct ValidateInput {
    /// @brief Validates a single borrowed input reported by a scheme.
    /// @tparam Input Provider type exposing optional memory_space, components and size().
    /// @param name Input label used in fatal diagnostics.
    /// @param input Borrowed input provider to check.
    /// @param count Minimum required extent along dimension 0.
    /// @param layout Component-count compatibility rule.
    template <class Input>
    void operator()(const char* name, const Input& input, std::size_t count,
                    InputComponents layout = InputComponents::Any) const {
        using Provider = std::remove_cv_t<Input>;
        require_accessible<Exec, Provider>();
        if constexpr (requires { Provider::components; }) {
            mpi::require(layout == InputComponents::Any || Provider::components == Components ||
                             (layout == InputComponents::SharedOrPerVariable && Provider::components == 1),
                         "Reconstruction: field component counts do not match");
        }
        if constexpr (requires { input.size(); }) {
            if (input.size() < count)
                mpi::fatal(std::string("Reconstruction: ") + name + " extent is too short");
        }
    }
};

/// @brief Validates every borrowed input declared by a reconstruction formula.
/// @tparam Exec Kokkos execution space running the kernel.
/// @tparam Components Number of reconstructed field variables.
/// @tparam Formula Reconstruction scheme type.
/// @param formula Scheme instance to validate.
/// @param extent Required base-cell and sample extents.
template <class Exec, std::size_t Components, class Formula>
void validate_formula(const Formula& formula, StencilExtents extent) {
    visit_formula_inputs(formula, extent, ValidateInput<Exec, Components>{});
}

/// @brief Checks that a value provider is accessible to Exec and covers at least count entries.
/// @tparam Exec Kokkos execution space running the kernel.
/// @tparam Values Cell-value provider type.
/// @param values Value provider to validate.
/// @param count Minimum required entity count.
template <class Exec, class Values>
void validate_values(const Values& values, std::size_t count) {
    require_accessible<Exec, Values>();
    if constexpr (requires { values.size(); })
        mpi::require(values.size() >= count, "Reconstruction: value extent is too short");
}

} // namespace krona::numerics::reconstruction::detail