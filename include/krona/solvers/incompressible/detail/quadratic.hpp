#pragma once

#include <krona/solvers/detail/quadratic.hpp>

namespace krona::solvers::incompressible::detail {

/// @brief Fits one quadratic polynomial per cell for all three velocity components together.
/// @tparam Exec Execution space used to build and evaluate the fits.
/// @tparam Storage Value type of the stored polynomial derivatives.
template<class Exec, class Storage>
using QuadraticWorkspace = solvers::detail::QuadraticWorkspace<Exec, 3, Storage>;

} // namespace krona::solvers::incompressible::detail
