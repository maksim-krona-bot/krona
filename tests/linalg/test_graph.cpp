#include <harness/runner.hpp>

#include <krona/linalg/face_assembly_map.hpp>
#include <krona/linalg/mesh_adapter.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace {

using namespace krona;
using namespace krona::linalg;
using krona::test::check;
using krona::test::Exec;

/// @brief Builds a graph with duplicate faces and maps it to a deliberately different entry order.
/// @param exec Execution-space instance used to build the face assembly map.
void mesh_adapter(const Exec& exec)
{
    const auto comm = mpi::CommView::world();
    const int rank = comm.rank();
    const int ranks = comm.size();
    // Duplicate internal faces and boundary faces test CSR deduplication and filtering.
    mesh::host::MeshPart mesh;
    mesh.rank = rank; mesh.nprocs = ranks; mesh.n_own = 2; mesh.n_cells = 2*ranks;
    mesh.faces_grouped = true;
    mesh.n_internal_faces = 2;
    mesh.face_owner = {0, 0};
    mesh.face_neigh = {1, 1};

    // Reverse each halo segment's local indices to expose assumptions about slot order.
    for (int peer = 0, slot = 2; peer < ranks; ++peer) if (peer != rank) {
        mesh.nb_ranks.push_back(peer);
        mesh.send_owned_local.push_back(1); mesh.send_owned_local.push_back(0);
        mesh.recv_ghost_local.push_back(slot+1); mesh.recv_ghost_local.push_back(slot);
        mesh.send_offsets.push_back(mesh.send_owned_local.size());
        mesh.recv_offsets.push_back(mesh.recv_ghost_local.size());
        mesh.face_owner.push_back(0); mesh.face_neigh.push_back(slot);
        mesh.face_owner.push_back(1); mesh.face_neigh.push_back(slot+1);
        slot += 2;
    }
    mesh.n_inner_faces = static_cast<LocalIndex>(mesh.face_owner.size());
    mesh.face_owner.insert(mesh.face_owner.end(), {0, 1});
    mesh.face_neigh.insert(mesh.face_neigh.end(), {-1, -1});
    mesh.n_faces = static_cast<LocalIndex>(mesh.face_owner.size());

    // Prefix IDs belong to owned cells; ghost IDs must come from their actual donors.
    const auto numbering = build_cell_numbering(mesh, comm);
    check(numbering.n_owned == 2 && numbering.owned_begin == rank*2 && numbering.global_cells == ranks*2,
          "test: wrong prefix numbering");
    for (int peer = 0, slot = 2; peer < ranks; ++peer) if (peer != rank) {
        check(numbering.cell_to_global[static_cast<std::size_t>(slot)] ==
            peer*2 && numbering.cell_to_global[static_cast<std::size_t>(slot)+1] == peer*2+1,
              "test: halo numbering did not respect receive permutation");
        slot += 2;
    }

    // Expanding a cell adds consecutive component IDs, including for ghost cells.
    const auto expanded = numbering.expanded_gids(3);
    for (std::size_t cell = 0; cell < numbering.cell_to_global.size(); ++cell) for (int c = 0; c < 3; ++c)
        check(expanded[cell*3+c] == numbering.cell_to_global[cell]*3+c, "test: wrong multicomponent numbering");

    // The stencil contains self and unique cell neighbours, with no boundary entries.
    const auto input = make_face_csr(mesh, numbering);
    for (std::size_t row = 0; row < 2; ++row) {
        std::vector<GlobalOrdinal> expected{rank*2, rank*2+1};
        for (int peer = 0; peer < ranks; ++peer) if (peer != rank) expected.push_back(peer*2+static_cast<int>(row));
        std::sort(expected.begin(), expected.end());
        const std::vector<GlobalOrdinal> actual(input.column_gids.begin()+input.row_offsets[row],
                                               input.column_gids.begin()+input.row_offsets[row+1]);
        check(actual == expected, "test: face CSR omitted entries, kept duplicates or added boundary slots");
    }

    // Reverse each row's entries to ensure the map uses the supplied coefficient order.
    auto reordered = input.column_gids;
    for (std::size_t row = 0; row < numbering.n_owned; ++row) {
        const auto first = static_cast<std::ptrdiff_t>(input.row_offsets[row]);
        const auto last = static_cast<std::ptrdiff_t>(input.row_offsets[row + 1]);
        std::reverse(reordered.begin() + first, reordered.begin() + last);
    }
    const auto entries = make_face_assembly_map(mesh, [&](std::size_t row, std::size_t column) {
        const auto first = reordered.begin() + static_cast<std::ptrdiff_t>(input.row_offsets[row]);
        const auto last = reordered.begin() + static_cast<std::ptrdiff_t>(input.row_offsets[row + 1]);
        const auto found = std::find(first, last, numbering.cell_to_global[column]);
        check(found != last, "test: requested cell pair is missing from CSR");
        return static_cast<std::size_t>(found - reordered.begin());
    }, exec);

    const auto diagonal = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, entries.diagonal);
    const auto owner = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, entries.owner_entries);
    const auto neighbour = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, entries.neighbour_entries);
    check(diagonal.extent(0) == numbering.n_owned && owner.extent(0) == static_cast<std::size_t>(mesh.n_inner_faces) &&
          neighbour.extent(0) == static_cast<std::size_t>(mesh.n_internal_faces), "test: wrong face entry map extents");
    const auto check_slot = [&](std::size_t entry, std::size_t row, std::size_t column) {
        check(entry >= input.row_offsets[row] && entry < input.row_offsets[row + 1], "test: slot is in the wrong row");
        check(reordered[entry] == numbering.cell_to_global[column], "test: slot is in the wrong column");
    };
    for (std::size_t row = 0; row < diagonal.extent(0); ++row) check_slot(diagonal(row), row, row);
    for (std::size_t face = 0; face < owner.extent(0); ++face) {
        const auto row = static_cast<std::size_t>(mesh.face_owner[face]);
        const auto column = static_cast<std::size_t>(mesh.face_neigh[face]);
        check_slot(owner(face), row, column);
        if (face < neighbour.extent(0)) check_slot(neighbour(face), column, row);
    }
    check(owner(0) == owner(1) && neighbour(0) == neighbour(1), "test: duplicate faces do not share entries");
}

} // namespace

/// @brief Runs the linalg graph adapter suite through the shared test harness.
/// @param argc Argument count passed from the runtime.
/// @param argv Argument vector passed from the runtime.
/// @return Exit code reported by the test harness.
int main(int argc, char** argv)
{
    constexpr std::array cases{krona::test::Case{"mesh_adapter", mesh_adapter}};
    return krona::test::run(argc, argv, "linalg", cases);
}
