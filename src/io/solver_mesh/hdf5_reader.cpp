#include <krona/io/solver_mesh/hdf5_reader.hpp>
#include <krona/mesh/host/validate.hpp>

#include "hdf5_detail.hpp"

#include <algorithm>
#include <numeric>

namespace krona::io::solver_mesh {
namespace {

/// @brief Reorders whole halo slices in peer order, preserving the order within each slice.
void reorder_halo_slices(std::span<const std::size_t> order,
                         std::vector<std::size_t>& offsets, std::vector<LocalIndex>& indices) {
    mpi::require(offsets.size() == order.size() + 1 && offsets.front() == 0 &&
                 offsets.back() == indices.size() && std::is_sorted(offsets.begin(), offsets.end()),
                 "Invalid halo offsets in solver mesh file");

    std::vector<std::size_t> sorted_offsets{0};
    std::vector<LocalIndex> sorted_indices;
    sorted_offsets.reserve(offsets.size());
    sorted_indices.reserve(indices.size());
    for (const auto peer : order) {
        const auto begin = offsets[peer];
        const auto slice = std::span<const LocalIndex>{indices}.subspan(begin, offsets[peer + 1] - begin);
        sorted_indices.insert(sorted_indices.end(), slice.begin(), slice.end());
        sorted_offsets.push_back(sorted_indices.size());
    }
    offsets.swap(sorted_offsets);
    indices.swap(sorted_indices);
}

/// @brief Translates ranks stored by the writer through block IDs to solver ranks.
void remap_mesh_ranks(mesh::host::MeshPart& mesh, std::span<const int> saved_rank2part,
                      std::span<const int> current_part2rank) {
    const auto translate = [&](int saved_rank) {
        mpi::require(saved_rank >= 0 && saved_rank < mesh.nprocs, "Invalid saved rank in solver mesh file");
        const auto part = saved_rank2part[static_cast<std::size_t>(saved_rank)];
        return current_part2rank[static_cast<std::size_t>(part)];
    };

    for (int& donor : mesh.cell_donor)
        if (donor != -1) donor = translate(donor);
    for (int& peer : mesh.nb_ranks) peer = translate(peer);
    if (std::is_sorted(mesh.nb_ranks.begin(), mesh.nb_ranks.end())) return;

    std::vector<std::size_t> order(mesh.nb_ranks.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return mesh.nb_ranks[a] < mesh.nb_ranks[b];
    });
    reorder_halo_slices(order, mesh.send_offsets, mesh.send_owned_local);
    reorder_halo_slices(order, mesh.recv_offsets, mesh.recv_ghost_local);

    std::vector<int> sorted_peers;
    sorted_peers.reserve(order.size());
    for (const auto peer : order) sorted_peers.push_back(mesh.nb_ranks[peer]);
    mesh.nb_ranks.swap(sorted_peers);
}

/// @brief Computes field offsets in block order using the mesh directory.
BlockLayout field_layout(const DecompositionId& id, std::span<const detail::U64> directory,
                         int part, const detail::Layout& layout, mpi::CommView comm) {
    using namespace detail;
    BlockLayout result{id, part, comm.size(), comm.rank(), {},
                       {layout.start[cells], layout.count[cells], layout.total[cells]}, {}};
    for (int p = 0; p < comm.size(); ++p) {
        const auto row = directory.subspan(static_cast<std::size_t>(p) * row_size, row_size);
        mpi::require(row[owned] <= row[cells] && row[inner_faces] <= row[faces],
                     "Invalid field row counts in solver mesh directory");
        const auto boundary_count = row[faces] - row[inner_faces];
        // These totals are bounded by the already checked totals for cells and faces.
        if (p == part) {
            result.owned_cells.start = result.owned_cells.total;
            result.owned_cells.count = row[owned];
            result.boundary_faces.start = result.boundary_faces.total;
            result.boundary_faces.count = boundary_count;
        }
        result.owned_cells.total += row[owned];
        result.boundary_faces.total += boundary_count;
    }
    return result;
}

/// @brief Loads the block assigned by the current shared-memory placement.
mesh::host::MeshPart load_mesh(const std::filesystem::path& path, mpi::CommView comm, BlockLayout* block) {
    using namespace detail;
    using namespace hdf5::detail;
    auto access = file_access(comm);
    Handle file{H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, access.get()), H5Fclose};
    auto properties = collective_transfer();

    // Check the schema and build widths before allocating or converting mesh payloads.
    mpi::require(H5Lexists(file.get(), "meta/header", H5P_DEFAULT) > 0,
                 "Unsupported KRONA mesh format; regenerate the mesh with the current writer");
    std::array<U64, header_size> header{};
    read(file.get(), properties.get(), "meta/header", header.size(), 0, std::span{header});
    mpi::require(header[0] == magic && header[1] == version,
            "Unsupported KRONA mesh format; regenerate the mesh with the current writer");
    mpi::require(header[2] == static_cast<U64>(comm.size()),
            "Saved mesh requires the original MPI size; a different size needs repartitioning");
    mpi::require((header[3] == 32 || header[3] == 64) && header[3] <= sizeof(LocalIndex) * 8 &&
            (header[4] == 32 || header[4] == 64) && header[4] <= sizeof(GlobalIndex) * 8 &&
            (header[5] == 32 || header[5] == 64) && header[5] == sizeof(GeometryReal) * 8 && header[15] == 64,
            "Mesh file needs matching geometry precision and equally wide or wider index types");
    mpi::require(header[6] < static_cast<U64>(std::numeric_limits<mesh::PatchId>::max()),
            "Too many boundary patches in the mesh file");

    std::vector<int> saved_part2rank(static_cast<std::size_t>(comm.size()));
    read(file.get(), properties.get(), "partition/part2rank", saved_part2rank.size(), 0,
         std::span{saved_part2rank});
    const auto saved_rank2part = inverse_mapping(saved_part2rank, comm.size());
    const auto current_part2rank = mpi::rank_order_by_shared_memory(comm).ranks;
    const auto current_rank = std::find(current_part2rank.begin(), current_part2rank.end(), comm.rank());
    const int part = static_cast<int>(current_rank - current_part2rank.begin());
    std::vector<U64> directory(static_cast<std::size_t>(comm.size()) * row_size);
    read(file.get(), properties.get(), "partition/directory", directory.size(), 0,
         std::span{directory});
    const Layout layout{directory, part, comm.size()};
    if (block) {
        const auto exists = H5Lexists(file.get(), "meta/decomposition_id", H5P_DEFAULT);
        mpi::require(exists > 0, "Field I/O requires a solver mesh with a decomposition ID; export the mesh again");
        DecompositionId id{};
        read(file.get(), properties.get(), "meta/decomposition_id", id.size(), 0, std::span{id});
        mpi::require(id != DecompositionId{}, "Invalid solver mesh decomposition ID");
        *block = field_layout(id, directory, part, layout, comm);
    }
    const auto row = std::span<const U64>{directory}.subspan(static_cast<std::size_t>(part) * row_size, row_size);
    mpi::require(row[owned] <= row[cells] && row[owned_nodes] <= row[nodes] &&
            row[internal_faces] <= row[inner_faces] && row[inner_faces] <= row[faces] && row[grouped] == 1 &&
            row[cell_offsets] == row[cells] + 1 && row[face_offsets] == row[faces] + 1 &&
            row[peer_offsets] == row[peers] + 1 && row[patch_offsets] == header[6] + 1 &&
            row[peers] < static_cast<U64>(comm.size()), "Invalid local partition directory");

    mesh::host::MeshPart m;
    m.rank = comm.rank();
    m.nprocs = comm.size();
    m.n_own = local_count(row[owned]);
    m.n_cells = local_count(row[cells]);
    m.n_nodes_own = local_count(row[owned_nodes]);
    m.n_nodes = local_count(row[nodes]);
    m.n_faces = local_count(row[faces]);
    m.n_internal_faces = local_count(row[internal_faces]);
    m.n_inner_faces = local_count(row[inner_faces]);
    m.faces_grouped = true;
    m.n_flipped = row[flipped];
    m.n_cells_g = header[7]; m.n_nodes_g = header[8]; m.n_faces_g = header[9];
    m.n_bfaces_g = header[10]; m.n_labeled_bfaces_g = header[11];
    m.n_cut_faces_g = header[12]; m.n_ghost_copies_g = header[13];
    read(file.get(), properties.get(), "meta/bbox_lo", 3, 0, std::span{m.bbox_lo});
    read(file.get(), properties.get(), "meta/bbox_hi", 3, 0, std::span{m.bbox_hi});

    // Shared string metadata is small and replicated; mesh payloads remain distributed.
    std::vector<U64> string_offsets;
    std::vector<std::uint8_t> string_bytes;
    mpi::require(header[6] <= (std::numeric_limits<U64>::max() - 1) / 3, "Patch string count overflow");
    resize(string_offsets, header[6] * 3 + 1);
    resize(string_bytes, header[14]);
    read(file.get(), properties.get(), "patches/string_offsets", string_offsets.size(), 0,
         std::span{string_offsets});
    read(file.get(), properties.get(), "patches/string_bytes", string_bytes.size(), 0,
         std::span{string_bytes});
    mpi::require(string_offsets.front() == 0 && string_offsets.back() == string_bytes.size() &&
            std::is_sorted(string_offsets.begin(), string_offsets.end()), "Invalid patch string offsets");
    m.patches.resize(static_cast<std::size_t>(header[6]));
    std::size_t string = 0;
    for (auto& patch : m.patches) {
        for (auto* text : {&patch.name, &patch.family, &patch.source_type}) {
            const auto begin = string_offsets[string], end = string_offsets[string + 1];
            if (end != begin)
                text->assign(reinterpret_cast<const char*>(string_bytes.data() + begin),
                             static_cast<std::size_t>(end - begin));
            ++string;
        }
    }

    // All arrays use their own saved prefix, including halo lists and patch-face lists.
    visit_arrays(m, [&](const char* name, auto& values, Category category) {
        resize(values, layout.count[category]);
        read(file.get(), properties.get(), name, layout.total[category], layout.start[category],
             std::span{values}, category >= cell_offsets);
    });
    remap_mesh_ranks(m, saved_rank2part, current_part2rank);
    file.close();

    // Validate once after loading, before any solver kernel can index the connectivity.
    mesh::host::validate_meshpart(m);
    return m;
}

} // namespace

mesh::host::MeshPart import_mesh_hdf5(const std::filesystem::path& path, mpi::CommView comm) {
    return load_mesh(path, comm, nullptr);
}

mesh::host::MeshPart import_mesh_hdf5(const std::filesystem::path& path, mpi::CommView comm,
                                      BlockLayout& block) {
    return load_mesh(path, comm, &block);
}

} // namespace krona::io::solver_mesh