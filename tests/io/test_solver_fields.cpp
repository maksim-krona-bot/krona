#include <harness/host_runner.hpp>
#include "mesh/host/fixtures.hpp"

#include <krona/io/solver_fields/hdf5.hpp>
#include <krona/io/solver_mesh/hdf5_reader.hpp>
#include <krona/io/solver_mesh/hdf5_writer.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace {

namespace fields = krona::io::solver_fields;
namespace mesh_io = krona::io::solver_mesh;
namespace mpi = krona::mpi;
using krona::test::host::Case;
using krona::test::host::check;
using krona::test::host::equal;
using krona::mesh::host::MeshPart;
using fields::Location;

/// @brief Creates a fresh shared temporary directory on rank 0 and broadcasts its path.
/// @param comm Communicator synchronizing creation across all ranks.
/// @return Path to the newly created test directory.
std::filesystem::path test_directory(mpi::CommView comm) {
    std::int64_t stamp = 0;
    if (comm.rank() == 0)
        stamp = static_cast<std::int64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    mpi::broadcast(comm, stamp);
    const auto path = std::filesystem::path{"krona_test_solver_fields_" + std::to_string(stamp)};
    if (comm.rank() == 0)
        check(std::filesystem::create_directory(path), "Created a fresh test directory");
    mpi::barrier(comm);
    return path;
}

/// @brief Uses cell IDs and face facets to detect swaps between blocks, rows and components.
struct FieldValues {
    std::vector<double> velocity;    ///< Owned-cell 3-component velocity values.
    std::vector<std::int64_t> ids;   ///< Owned-cell global IDs.
    std::vector<float> extended;     ///< Extended scalar array covering cells followed by boundary faces.

    /// @brief Populates deterministic values from the block layout and local mesh IDs.
    /// @param mesh Local mesh part providing global cell IDs and boundary ownership.
    /// @param layout Block layout providing the block index.
    FieldValues(const MeshPart& mesh, const mesh_io::BlockLayout& layout)
        : velocity(static_cast<std::size_t>(mesh.n_own) * 3),
          ids(static_cast<std::size_t>(mesh.n_own)),
          extended(static_cast<std::size_t>(mesh.n_cells + mesh.n_faces - mesh.n_inner_faces)) {
        for (std::size_t cell = 0; cell < ids.size(); ++cell) {
            ids[cell] = mesh.cell_gid[cell];
            for (std::size_t c = 0; c < 3; ++c)
                velocity[3 * cell + c] = 10.0 * static_cast<double>(ids[cell]) + static_cast<double>(c);
        }
        for (std::size_t cell = 0; cell < mesh.cell_gid.size(); ++cell)
            extended[cell] = static_cast<float>(100 * layout.block + mesh.cell_gid[cell]);
        for (auto face = mesh.n_inner_faces; face < mesh.n_faces; ++face) {
            const auto index = static_cast<std::size_t>(face);
            const auto cell = static_cast<std::size_t>(mesh.face_owner[index]);
            const auto boundary = static_cast<std::size_t>(mesh.n_cells + face - mesh.n_inner_faces);
            extended[boundary] = static_cast<float>(10 * mesh.cell_gid[cell] + mesh.face_local_index[index]);
        }
    }
};

/// @brief Exports and re-imports solver fields across reversed MPI rank ordering.
/// @param comm Communicator shared by all participating ranks.
void roundtrip(mpi::CommView comm) {
    const auto directory = test_directory(comm);
    const auto mesh_path = directory / "mesh.h5";
    const auto data_path = directory / "step_42.h5";
    const auto snapshot = krona::test::mesh_host::prepared_chain(comm);
    std::vector<int> writer_ranks(static_cast<std::size_t>(comm.size()));
    std::iota(writer_ranks.rbegin(), writer_ranks.rend(), 0);
    mesh_io::export_mesh_hdf5(snapshot, mesh_path, comm, writer_ranks);

    mesh_io::BlockLayout write_block;
    const auto write_mesh = mesh_io::import_mesh_hdf5(mesh_path, comm, write_block);
    const FieldValues written{write_mesh, write_block};
    const auto extended = std::span{written.extended};
    const auto cells = static_cast<std::size_t>(write_mesh.n_cells);
    const std::array output{
        fields::WriteField{"velocity", Location::OwnedCells, 3, std::span{written.velocity}},
        fields::WriteField{"cell_id", Location::OwnedCells, 1, std::span{written.ids}},
        fields::WriteField{"temperature", Location::Cells, 1, extended.first(cells)},
        fields::WriteField{"temperature", Location::BoundaryFaces, 1, extended.subspan(cells)},
    };
    const fields::Step saved{42, 1.25, 0.125};
    fields::export_fields_hdf5(data_path, write_block, comm, saved, output);

    auto reordered = mpi::Comm::split(comm, 0, comm.size() - 1 - comm.rank());
    mesh_io::BlockLayout read_block;
    const auto read_mesh = mesh_io::import_mesh_hdf5(mesh_path, reordered.view(), read_block);
    check(read_block.decomposition_id == write_block.decomposition_id, "Mesh identity survives rank reordering");
    equal(read_block.owned_cells.total, std::uint64_t{3}, "Owned cell dataset excludes MPI ghosts");
    equal(read_block.boundary_faces.total, std::uint64_t{14}, "Boundary face dataset contains exterior faces");

    const auto info = fields::inspect_fields_hdf5(data_path, read_block, reordered.view());
    equal(info.fields.size(), output.size(), "Listing discovers all saved fields");
    check(std::ranges::any_of(info.fields, [](const auto& field) {
        return field.name == "velocity" && field.location == Location::OwnedCells &&
               field.components == 3 && field.type == fields::ValueType::Float64;
    }), "Listing exposes vector schema");

    const FieldValues expected{read_mesh, read_block};
    std::vector<double> velocity(expected.velocity.size());
    std::vector<float> restored(expected.extended.size());
    const auto local_cells = static_cast<std::size_t>(read_mesh.n_cells);
    const std::array input{
        fields::ReadField{"temperature", Location::BoundaryFaces, 1, std::span{restored}.subspan(local_cells)},
        fields::ReadField{"velocity", Location::OwnedCells, 3, std::span{velocity}},
        fields::ReadField{"temperature", Location::Cells, 1, std::span{restored}.first(local_cells)},
    };
    const auto step = fields::import_fields_hdf5(data_path, read_block, reordered.view(), input);
    equal(step.step, saved.step, "Restored accepted step");
    equal(info.step.time, saved.time, "Listed physical time");
    equal(step.time, saved.time, "Restored physical time");
    equal(step.dt, saved.dt, "Restored timestep size");
    check(velocity == expected.velocity, "Selective vector read preserves cell and component order");
    check(restored == expected.extended, "Restored owned, ghost and boundary values in extended layout");
    reordered.close();

    mpi::barrier(comm);
    if (comm.rank() == 0) {
        std::filesystem::remove(data_path);
        std::filesystem::remove(mesh_path);
        std::filesystem::remove(directory);
    }
}

} // namespace

/// @brief Runs the solver-fields HDF5 round-trip suite through the host test harness.
int main(int argc, char** argv) {
    const std::array cases{Case{"roundtrip", roundtrip}};
    return krona::test::host::run(argc, argv, "solver_fields", cases);
}
