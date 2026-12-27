#pragma once

#include <krona/diagnostics/status.hpp>
#include <krona/execution/types.hpp>
#include <krona/transport/balance/diagnostic_group.hpp>

namespace krona::transport::balance {

/// @brief Standalone diagnostic batch for sources and integrated face fluxes.
/// @tparam Exec Kokkos execution space used to submit the work.
template<class Exec = execution::ExecutionSpace>
using AssemblyStatus = diagnostics::Status<Exec, DiagnosticGroup>;

} // namespace krona::transport::balance
