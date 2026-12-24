#pragma once

#include <krona/solvers/detail/quadratic.hpp>

namespace krona::solvers::scalar::detail {

/// @brief Fits one quadratic polynomial per cell for the scalar reconstruction.
/// @tparam Exec Execution space used to build and evaluate the fits.
/// @tparam Storage Value type of the stored derivatives.
template<class Exec, class Storage>
using QuadraticWorkspace = solvers::detail::QuadraticWorkspace<Exec, 1, Storage>;

} // namespace krona::solvers::scalar::detail
