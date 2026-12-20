#pragma once

#include <krona/diagnostics/status.hpp>
#include <krona/execution/types.hpp>
#include <krona/transport/viscous/diagnostic_group.hpp>

namespace krona::transport::viscous {

/// @brief Status for viscous assembly.
/// @tparam Exec Kokkos execution space that runs the kernels.
template<class Exec = execution::ExecutionSpace>
using AssemblyStatus = diagnostics::Status<Exec, DiagnosticGroup>;

} // namespace krona::transport::viscous
