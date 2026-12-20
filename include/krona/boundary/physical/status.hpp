#pragma once

#include <krona/boundary/physical/diagnostic_group.hpp>
#include <krona/diagnostics/status.hpp>
#include <krona/execution/types.hpp>

namespace krona::boundary::physical {

/// @brief Status for checking physical boundary conditions on their own.
/// @tparam Exec Kokkos execution space that runs the boundary kernels.
template<class Exec = execution::ExecutionSpace>
using Status = diagnostics::Status<Exec, DiagnosticGroup>;

} // namespace krona::boundary::physical
