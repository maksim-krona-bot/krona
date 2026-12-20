#pragma once

#include <krona/diagnostics/report.hpp>
#include <krona/transport/euler/diagnostic_group.hpp>

namespace krona::transport::euler {

/// @brief Local fallback counts from a completed batch.
/// @details An inner face between two owned cells can be evaluated once for each row.
struct AssemblyReport {
    unsigned long long reconstruction_fallbacks = 0; ///< Reconstructed sides replaced by their cell state.
    unsigned long long riemann_fallbacks = 0;        ///< Flux evaluations that used the Riemann solver fallback.
};

/// @brief Reads the local Euler counts from a completed report.
/// @tparam Groups Groups included in the report.
/// @param report Completed diagnostics containing the Euler group.
/// @return Local fallback counts.
template<class... Groups>
[[nodiscard]] AssemblyReport assembly_report(const diagnostics::Report<Groups...>& report) noexcept {
    return {report.template get<DiagnosticGroup>(detail::ReconstructionFallbacks),
            report.template get<DiagnosticGroup>(detail::RiemannFallbacks)};
}

} // namespace krona::transport::euler
