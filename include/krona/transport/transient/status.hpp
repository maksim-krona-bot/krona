#pragma once

#include <krona/diagnostics/status.hpp>
#include <krona/execution/types.hpp>
#include <krona/transport/transient/diagnostic_group.hpp>

namespace krona::transport::transient {

/// @brief Status for transient assembly.
/// @tparam Exec Kokkos execution space that runs the kernels.
template<class Exec = execution::ExecutionSpace>
using AssemblyStatus = diagnostics::Status<Exec, DiagnosticGroup>;

} // namespace krona::transport::transient
