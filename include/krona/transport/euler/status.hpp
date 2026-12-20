#pragma once

#include <krona/diagnostics/status.hpp>
#include <krona/execution/types.hpp>
#include <krona/transport/euler/assembly_report.hpp>

namespace krona::transport::euler {

/// @brief Status for euler assembly.
/// @tparam Exec Kokkos execution space that runs the kernels.
template<class Exec = execution::ExecutionSpace>
using AssemblyStatus = diagnostics::Status<Exec, DiagnosticGroup>;

} // namespace krona::transport::euler
