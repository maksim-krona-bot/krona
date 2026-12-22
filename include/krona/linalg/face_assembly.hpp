#pragma once

#include <krona/linalg/csr_pattern.hpp>
#include <krona/linalg/face_assembly_map.hpp>
#include <krona/linalg/mesh_adapter.hpp>

#include <cstddef>
#include <utility>

namespace krona::linalg {

/// @brief Builds the sparse cell-neighbour graph and direct lookup arrays used by assembly kernels.
/// @tparam Exec Kokkos execution space used to build the pattern and upload the lookup arrays.
/// @details Construction is collective and waits for the upload. Copies share all prepared allocations.
/// The plan retains the prepared data and borrows the communicator. Rebuild after changes to
/// connectivity, the halo plan, or local cell and face indices.
template<class Exec = execution::ExecutionSpace>
class FaceAssemblyPlan {
public:
    using execution_space = Exec;                 ///< Execution space used for setup and uploads.
    using memory_space = typename Exec::memory_space; ///< Memory space holding the entry maps.
    using pattern_type = CsrPattern<Exec>;        ///< Underlying distributed CSR pattern type.
    using entry_map_type = FaceAssemblyMap<memory_space>; ///< Device lookup-array bundle type.

    /// @brief Prepares a plan for a host partition with grouped internal, interface, and boundary faces.
    /// @details Does not keep a reference to `mesh`. Disables original-order input permutation on the
    ///          internal pattern because face kernels address native slots via `entry_map()`.
    /// @param mesh Source host partition.
    /// @param comm Live communicator matching the mesh partition (borrowed; must outlive the plan).
    /// @param exec Execution instance used to upload the lookup arrays.
    FaceAssemblyPlan(const mesh::host::MeshPart& mesh, mpi::CommView comm, const Exec& exec = {})
        : prepared_(prepare(mesh, comm, exec)), comm_(comm) {}

    /// @brief Returns the finalized distributed cell-neighbour CSR pattern (no input permutation).
    /// @return Const reference to the owned pattern.
    [[nodiscard]] const pattern_type& pattern() const noexcept { return prepared_.pattern; }
    /// @brief Returns managed const device views mapping faces and owned cells to native coefficient slots.
    /// @return Copy of the lightweight `FaceAssemblyMap` view bundle.
    [[nodiscard]] entry_map_type entry_map() const noexcept { return prepared_.entries; }
    /// @brief Returns the borrowed communicator used to build this plan.
    /// @return Borrowed `mpi::CommView`.
    [[nodiscard]] mpi::CommView communicator() const noexcept { return comm_; }

private:
    /// @brief Prepared pattern and lookup arrays returned by `prepare()`.
    struct Prepared {
        pattern_type pattern;   ///< Distributed CSR pattern with input permutation disabled.
        entry_map_type entries; ///< Device lookup arrays addressing native slots in `pattern`.
    };
    Prepared prepared_;  ///< Prepared graph and face-to-entry lookup arrays.
    mpi::CommView comm_; ///< Borrowed communicator matching the mesh partition.

    /// @brief Runs collective cell numbering, CSR graph construction, and lookup-map upload.
    /// @param mesh Host mesh partition with grouped face intervals.
    /// @param comm Live communicator matching `mesh`.
    /// @param exec Execution instance used for pattern setup and uploads.
    /// @return Prepared pattern and device entry maps.
    static Prepared prepare(const mesh::host::MeshPart& mesh, mpi::CommView comm, const Exec& exec) {
        return mpi::guarded([&] {
            execution::require_kokkos();
            mpi::require(mesh.faces_grouped && mesh.n_internal_faces >= 0 &&
                mesh.n_internal_faces <= mesh.n_inner_faces && mesh.n_inner_faces <= mesh.n_faces,
                "Linalg: face assembly requires grouped face intervals");
            const auto numbering = build_cell_numbering(mesh, comm);
            const auto input = make_face_csr(mesh, numbering);
            Distribution<Exec> distribution(numbering.owned_gids(), comm);
            // Matrix assembly uses native slots directly, without an input-to-native permutation.
            pattern_type pattern(distribution, input, exec, false);
            const auto find_entry = pattern.host_entry_lookup();
            auto entries = make_face_assembly_map(mesh, [&](std::size_t row, std::size_t column) {
                return find_entry(row, numbering.cell_to_global[column]);
            }, exec);
            return Prepared{std::move(pattern), std::move(entries)};
        });
    }
};

} // namespace krona::linalg