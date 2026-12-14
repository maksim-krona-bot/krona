#pragma once

#include <krona/io/solver_mesh/block_layout.hpp>
#include <krona/mpi/communicator.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace krona::io::solver_fields {

/// @brief Mesh rows to which a named field belongs.
enum class Location {
    OwnedCells,             ///< The owned prefix of the local cell array.
    Cells,                  ///< The full local cell array, including ghost copies.
    BoundaryFaces           ///< The boundary suffix of the grouped local face array.
};

/// @brief Primitive types supported by field snapshots.
enum class ValueType { Float32, Float64, Int32, UInt32, Int64, UInt64 };

/// @brief Metadata shared by all the datasets in one field snapshot.
struct Step {
    std::uint64_t step = 0; ///< Accepted physical step or steady iteration number.
    double time = 0;        ///< Physical time of the saved state.
    double dt = 0;          ///< Size of the last accepted physical step; zero for steady runs.
};

namespace detail {

template<bool ReadOnly, class T>
using HostSpan = std::span<std::conditional_t<ReadOnly, const T, T>>;

template<bool ReadOnly>
using Buffer = std::variant<HostSpan<ReadOnly, float>, HostSpan<ReadOnly, double>,
                            HostSpan<ReadOnly, std::int32_t>, HostSpan<ReadOnly, std::uint32_t>,
                            HostSpan<ReadOnly, std::int64_t>, HostSpan<ReadOnly, std::uint64_t>>;

} // namespace detail

/// @brief Borrows a contiguous host buffer for one named field on the local block.
template<bool ReadOnly>
struct FieldView {
    std::string_view name;           ///< HDF5 dataset name, unique within its location.
    Location location;               ///< Mesh rows represented in the buffer.
    std::size_t components;          ///< Number of consecutive values per row.
    detail::Buffer<ReadOnly> values; ///< Local values in row-major order, one row per cell or face.
};

using WriteField = FieldView<true>;
using ReadField = FieldView<false>;

/// @brief Schema of a field available for selective reading.
struct FieldInfo {
    std::string name;
    Location location;
    std::size_t components;
    ValueType type;
};

struct SnapshotInfo {
    Step step;
    std::vector<FieldInfo> fields;
};

/// @brief Collectively writes a new field snapshot and refuses to overwrite an existing file.
/// All ranks supply the same path, step and ordered field descriptors. Buffers hold this block's
/// rows and may be empty. The block layout comes from import_mesh_hdf5 on the same communicator.
void export_fields_hdf5(const std::filesystem::path& path, const solver_mesh::BlockLayout& block,
                        mpi::CommView comm, Step step, std::span<const WriteField> fields);

/// @brief Collectively reads the step and schema of a completed snapshot on this mesh.
[[nodiscard]] SnapshotInfo inspect_fields_hdf5(const std::filesystem::path& path,
                                               const solver_mesh::BlockLayout& block,
                                               mpi::CommView comm);

/// @brief Collectively loads the requested fields into the supplied host buffers.
/// All ranks supply the same path and ordered field descriptors. Each buffer must match the
/// stored primitive type and component count and have exactly this block's number of values.
[[nodiscard]] Step import_fields_hdf5(const std::filesystem::path& path, const solver_mesh::BlockLayout& block,
                                      mpi::CommView comm, std::span<const ReadField> fields);

} // namespace krona::io::solver_fields
