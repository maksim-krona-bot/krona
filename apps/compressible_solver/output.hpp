#pragma once

#include "../flow_snapshot.hpp"
#include "../snapshot_writer.hpp"

namespace krona::apps::compressible_solver {

/// @brief Registers pressure, velocity and temperature at cells and boundary faces.
/// @tparam Exec Execution space shared with the solver.
/// @tparam Vector Scalar gradient view.
/// @tparam Tensor Velocity gradient view.
/// @tparam Primitives Extended primitive pack in pressure, velocity, temperature order.
/// @param snapshot Writer bound to the mesh and execution instance.
/// @param q Accepted primitive fields.
/// @param grad_p Pressure derivatives.
/// @param grad_u Velocity derivatives by component and axis.
/// @param grad_t Temperature derivatives.
/// @param derivatives Include the three gradient fields.
template<class Exec, class Primitives, class Vector, class Tensor>
void register_solution(SnapshotWriter<Exec>& snapshot, const Primitives& q, Vector grad_p,
                       Tensor grad_u, Vector grad_t, bool derivatives) {
    snapshot.add_field("pressure", q.template component<0>());
    snapshot.add_field("velocity", fields::pack(q.template component<1>(), q.template component<2>(),
                                                 q.template component<3>()));
    snapshot.add_field("temperature", q.template component<4>());
    if (derivatives) {
        snapshot.add_field("pressure_gradient", grad_p);
        snapshot.add_field("velocity_gradient", grad_u);
        snapshot.add_field("temperature_gradient", grad_t);
    }
}

} // namespace krona::apps::compressible_solver
