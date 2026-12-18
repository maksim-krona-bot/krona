#include "mesh/host/fixtures.hpp"

#include <krona/io/solver_fields/hdf5.hpp>
#include <krona/io/solver_mesh/hdf5_reader.hpp>
#include <krona/io/solver_mesh/hdf5_writer.hpp>
#include <krona/mpi/error.hpp>
#include <krona/mpi/runtime.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <span>
#include <string>
#include <vector>
#include <string_view>

namespace {
using namespace krona;
namespace sf = io::solver_fields;
namespace sm = io::solver_mesh;

/// @brief Writes a unit-cell channel with inlet, outlet and symmetry patches.
/// @param path Destination solver mesh.
/// @param comm Communicator for the channel partition.
void write_mesh(const char* path, mpi::CommView comm) {
    constexpr GlobalIndex count = 4;
    auto raw = test::mesh_host::chain(comm, count);
    raw.patches = {{"inlet", "", ""}, {"walls", "", ""}, {"outlet", "", ""}};
    for (std::size_t face = 0; face < raw.boundary.size(); ++face) {
        const auto nodes = raw.boundary.elements.nodes(face);
        if (std::all_of(nodes.begin(), nodes.end(), [](GlobalIndex node) { return node / 4 == count; }))
            raw.boundary.patch_ids[face] = 2;
    }
    auto mesh = test::mesh_host::migrate(std::move(raw), comm);
    (void)mesh::host::compute_mesh_geometry(mesh, comm);
    mesh::host::reorder_local_mesh(mesh);
    sm::export_mesh_hdf5(mesh, path, comm);
}

/// @brief Validates metadata and optionally checks the first cell's conservative density.
/// @param argv Arguments containing paths, expected metadata and optional expected density.
/// @param argc Number of supplied arguments.
/// @param comm Communicator used to read the snapshot.
void inspect(char* const* argv, int argc, mpi::CommView comm) {
    sm::BlockLayout block;
    const auto mesh = sm::import_mesh_hdf5(argv[2], comm, block);
    const auto info = sf::inspect_fields_hdf5(argv[3], block, comm);
    mpi::require(info.step.step == std::stoull(argv[4]), "Unexpected saved step number");
    mpi::require(std::abs(info.step.time - std::stod(argv[5])) < 1e-14, "Unexpected saved physical time");
    mpi::require(std::abs(info.step.dt - std::stod(argv[6])) < 1e-14, "Unexpected saved time increment");

    std::vector<ComputeReal> density(static_cast<std::size_t>(mesh.n_own));
    const std::array fields{sf::ReadField{"density", sf::Location::OwnedCells, 1, std::span{density}}};
    (void)sf::import_fields_hdf5(argv[3], block, comm, fields);
    for (std::size_t i = 0; i < density.size(); ++i) {
        mpi::require(std::isfinite(density[i]) && density[i] > 0, "Invalid snapshot density");
        if (mesh.cell_gid[i] != 0) continue;
        std::printf("Inlet cell density: %.17g\n", static_cast<double>(density[i]));
        if (argc == 8)
            mpi::require(std::abs(density[i] - std::stod(argv[7])) < 5e-5,
                         "Inlet density disagrees with the discrete physical-time equation");
    }
}
} // namespace

int main(int argc, char** argv) {
    krona::mpi::Runtime mpi(argc, argv, krona::mpi::ThreadLevel::funneled);
    return krona::mpi::guarded([&] {
        const auto comm = krona::mpi::CommView::world();
        if (argc == 3 && std::string_view{argv[1]} == "mesh")
            write_mesh(argv[2], comm);
        else {
            krona::mpi::require((argc == 7 || argc == 8) && std::string_view{argv[1]} == "inspect",
                                "Expected a mesh or snapshot inspection command");
            inspect(argv, argc, comm);
        }
        return 0;
    });
}
