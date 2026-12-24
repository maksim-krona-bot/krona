#pragma once

#include <krona/diagnostics/status.hpp>
#include <krona/execution/types.hpp>
#include <krona/transport/incompressible/diagnostic_group.hpp>

namespace krona::transport::incompressible {

/// @brief Diagnostic batch status for incompressible transport assembly.
/// @tparam Exec Kokkos execution space that runs the assembly kernels.
template<class Exec = execution::ExecutionSpace>
using AssemblyStatus = diagnostics::Status<Exec, DiagnosticGroup>;

} // namespace krona::transport::incompressible
