#pragma once

#include <krona/diagnostics/status.hpp>
#include <krona/execution/types.hpp>
#include <krona/transport/scalar/diagnostic_group.hpp>
#include <krona/transport/balance/diagnostic_group.hpp>

namespace krona::transport::scalar {

/// @brief Status for scalar convection, diffusion and sources.
/// @tparam Exec Kokkos execution space that runs the kernels.
template<class Exec = execution::ExecutionSpace>
using AssemblyStatus = diagnostics::Status<Exec, DiagnosticGroup, balance::DiagnosticGroup>;

/// @brief Reports whether a boundary flux contributes a positive owner coefficient on this rank.
/// @tparam Groups Groups included in the completed report.
/// @param report Completed diagnostics containing the scalar group.
/// @return True if a local diffusive boundary anchors the scalar field.
template<class... Groups>
[[nodiscard]] bool has_local_diffusion_anchor(const diagnostics::Report<Groups...>& report) noexcept {
    return report.template get<DiagnosticGroup>(detail::HasAnchor) != 0;
}

} // namespace krona::transport::scalar
