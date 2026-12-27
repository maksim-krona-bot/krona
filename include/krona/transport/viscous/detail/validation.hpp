#pragma once

#include <krona/execution/types.hpp>
#include <krona/transport/detail/face_boundary.hpp>
#include <krona/transport/face_range.hpp>
#include <cmath>

namespace krona::transport::viscous::detail {

/// @brief Checks boundary model traits, execution instance agreement, finite `time`, and shared mesh geometry.
/// @tparam Plan Operator plan type borrowed by the viscous operator.
/// @tparam Boundary Physical boundary manager type.
/// @tparam R Scalar type of the evaluation time.
/// @param plan Viscous/Euler operator plan serving as reference.
/// @param boundary Finalized boundary manager to check.
/// @param time Evaluation time for boundary profiles.
template<class Plan, class Boundary, class R>
void validate_boundary(const Plan& plan, const Boundary& boundary, R time) {
    static_assert(Boundary::model_type::compressible && Boundary::model_type::thermal);
    mpi::require(boundary.execution_space() == plan.execution_space_instance(),
                 "Viscous: boundary execution instance differs from the operator");
    mpi::require(std::isfinite(time), "Viscous: time must be finite");
    transport::detail::validate_face_boundary(plan, boundary);
}

} // namespace krona::transport::viscous::detail
