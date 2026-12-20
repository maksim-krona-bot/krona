#pragma once

#include <krona/boundary/scalar/diagnostic_group.hpp>
#include <krona/diagnostics/status.hpp>
#include <krona/execution/types.hpp>

namespace krona::boundary::scalar {

/// @brief Status for checking scalar boundary conditions on their own.
/// @tparam Exec Kokkos execution space that runs the boundary kernels.
template<class Exec = execution::ExecutionSpace>
using Status = diagnostics::Status<Exec, DiagnosticGroup>;

} // namespace krona::boundary::scalar
