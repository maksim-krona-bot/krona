#pragma once

#include "../flow_snapshot.hpp"

#include <array>

namespace krona::apps::compressible_solver {

/// @brief Writes an HDF5 field snapshot of the owned primitive fields and density.
template<class Exec, class Primitives, class Conserved>
void write_solution(const Exec& exec, const std::filesystem::path& path,
                    const Primitives& q, const Conserved& conserved,
                    const io::solver_mesh::BlockLayout& block, io::solver_fields::Step step, mpi::CommView comm) {
    const auto count = conserved.size();
    const auto density = stage_owned(exec, conserved.template component<0>(), count);
    const auto pressure = stage_owned(exec, q.template component<0>(), count);
    const auto temperature = stage_owned(exec, q.template component<4>(), count);
    const auto velocity = fields::pack(q.template component<1>(), q.template component<2>(), q.template component<3>());

    const auto velocity_host = stage_velocity(exec, velocity, count);

    using io::solver_fields::Location;
    using io::solver_fields::WriteField;
    const std::array output{
        WriteField{"density", Location::OwnedCells, 1, host_values(density)},
        WriteField{"pressure", Location::OwnedCells, 1, host_values(pressure)},
        WriteField{"temperature", Location::OwnedCells, 1, host_values(temperature)},
        WriteField{"velocity", Location::OwnedCells, 3, host_values(velocity_host)},
    };
    io::solver_fields::export_fields_hdf5(path, block, comm, step, output);
}

} // namespace krona::apps::compressible_solver
