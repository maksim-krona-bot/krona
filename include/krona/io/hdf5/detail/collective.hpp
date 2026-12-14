#pragma once

#include <krona/mpi/context.hpp>
#include <krona/mpi/error.hpp>
#include <krona/mpi/communicator.hpp>

#include <hdf5.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef H5_HAVE_PARALLEL
#error "KRONA HDF5 I/O requires a parallel HDF5 build."
#endif

namespace krona::io::hdf5::detail {

using U64 = std::uint64_t;

/// @brief Checks an HDF5 operation and retains its native error stack on failure.
inline void check(herr_t status, std::string_view operation) {
    // HDF5 prints its detailed error stack; add the KRONA operation name.
    mpi::require(status >= 0, operation);
}

/// @brief Owns one HDF5 handle and closes it with its matching H5*close function.
class Handle {
public:
    /// @brief Takes ownership of a newly created HDF5 handle.
    Handle(hid_t value, herr_t (*close_function)(hid_t)) : id_(value), close_(close_function) {
        // Negative IDs indicate creation or opening failure.
        mpi::require(id_ >= 0, "Cannot create or open an HDF5 object");
    }
    /// @brief Closes normally or aborts before collective cleanup during exception unwinding.
    ~Handle() {
        // A lone rank must not enter H5Fclose while its peers continue dataset operations.
        if (id_ >= 0 && std::uncaught_exceptions() != 0)
            mpi::fatal("Exception during collective HDF5 I/O");
        close();
    }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    /// @brief Transfers ownership without duplicating the HDF5 handle.
    Handle(Handle&& other) noexcept : id_(std::exchange(other.id_, -1)), close_(other.close_) {}
    /// @brief Returns the borrowed HDF5 ID.
    [[nodiscard]] hid_t get() const noexcept { return id_; }
    /// @brief Closes once and reports flush/close failures before MPI finalization.
    void close() {
        if (id_ >= 0) {
            // Invalidate ownership before checking the close result.
            check(close_(std::exchange(id_, -1)), "HDF5 close failed");
        }
    }
private:
    hid_t id_;
    herr_t (*close_)(hid_t);
};

/// @brief Selects the native memory datatype without changing an array's representation.
template<class T> hid_t memory_type() {
    // CellType has an explicitly fixed uint8_t underlying representation.
    if constexpr (std::is_enum_v<T>) return memory_type<std::underlying_type_t<T>>();
    else if constexpr (std::is_same_v<T, float>) return H5T_NATIVE_FLOAT;
    else if constexpr (std::is_same_v<T, double>) return H5T_NATIVE_DOUBLE;
    else if constexpr (std::is_signed_v<T>) {
        if constexpr (sizeof(T) == 4) return H5T_NATIVE_INT32;
        else if constexpr (sizeof(T) == 8) return H5T_NATIVE_INT64;
        else if constexpr (sizeof(T) == 2) return H5T_NATIVE_INT16;
        else return H5T_NATIVE_INT8;
    } else {
        if constexpr (sizeof(T) == 4) return H5T_NATIVE_UINT32;
        else if constexpr (sizeof(T) == 8) return H5T_NATIVE_UINT64;
        else if constexpr (sizeof(T) == 2) return H5T_NATIVE_UINT16;
        else return H5T_NATIVE_UINT8;
    }
}

/// @brief Selects a fixed-width little-endian datatype for the portable file schema.
template<class T> hid_t file_type() {
    if constexpr (std::is_enum_v<T>) return file_type<std::underlying_type_t<T>>();
    else if constexpr (std::is_same_v<T, float>) return H5T_IEEE_F32LE;
    else if constexpr (std::is_same_v<T, double>) return H5T_IEEE_F64LE;
    else if constexpr (std::is_signed_v<T>) {
        if constexpr (sizeof(T) == 4) return H5T_STD_I32LE;
        else if constexpr (sizeof(T) == 8) return H5T_STD_I64LE;
        else if constexpr (sizeof(T) == 2) return H5T_STD_I16LE;
        else return H5T_STD_I8LE;
    } else {
        if constexpr (sizeof(T) == 4) return H5T_STD_U32LE;
        else if constexpr (sizeof(T) == 8) return H5T_STD_U64LE;
        else if constexpr (sizeof(T) == 2) return H5T_STD_U16LE;
        else return H5T_STD_U8LE;
    }
}

/// @brief Opens a parallel file access property list on the caller's communicator.
inline Handle file_access(mpi::CommView comm) {
    mpi::require(mpi::is_active() && !comm.is_null(), "HDF5 I/O requires an active communicator");
    mpi::require_main_thread();
    Handle access{H5Pcreate(H5P_FILE_ACCESS), H5Pclose};
    check(H5Pset_fapl_mpio(access.get(), comm.native(), MPI_INFO_NULL), "H5Pset_fapl_mpio");
    // Every participant follows the same metadata operation sequence.
    check(H5Pset_all_coll_metadata_ops(access.get(), 1), "H5Pset_all_coll_metadata_ops");
    check(H5Pset_coll_metadata_write(access.get(), 1), "H5Pset_coll_metadata_write");
    return access;
}

/// @brief Creates one transfer property list reused by all collective dataset operations.
inline Handle collective_transfer() {
    Handle transfer{H5Pcreate(H5P_DATASET_XFER), H5Pclose};
    // Empty ranks still call H5Dread/H5Dwrite with a none selection.
    check(H5Pset_dxpl_mpio(transfer.get(), H5FD_MPIO_COLLECTIVE), "H5Pset_dxpl_mpio");
    return transfer;
}

/// @brief Writes from a const pointer or reads into a mutable pointer, including empty selections.
/// @tparam Rank Dimensionality of the dataset and hyperslab selection.
/// @tparam T Element type (`const U` selects `H5Dwrite`, mutable `U` selects `H5Dread`).
/// @param dataset HDF5 dataset identifier to read from or write to.
/// @param properties Dataset transfer property list (e.g., from `collective_transfer()`).
/// @param start Starting coordinates (offset) of the local hyperslab inside the file dataset.
/// @param count Number of elements along each dimension in the local hyperslab.
/// @param data Pointer to the contiguous local memory buffer (may be `nullptr` if any `count` is zero).
template<std::size_t Rank, class T>
void transfer(hid_t dataset, hid_t properties, const std::array<hsize_t, Rank>& start,
              const std::array<hsize_t, Rank>& count, T* data) {
    Handle disk{H5Dget_space(dataset), H5Sclose};
    const bool empty = std::find(count.begin(), count.end(), 0) != count.end();
    auto extent = count;
    if (empty) extent.fill(1);
    Handle memory{H5Screate_simple(static_cast<int>(Rank), extent.data(), nullptr), H5Sclose};
    std::remove_const_t<T> dummy{};
    if (empty) {
        // Avoid invalid zero-length hyperslabs while preserving collective participation.
        check(H5Sselect_none(disk.get()), "H5Sselect_none(file)");
        check(H5Sselect_none(memory.get()), "H5Sselect_none(memory)");
        data = &dummy;
    } else {
        check(H5Sselect_hyperslab(disk.get(), H5S_SELECT_SET, start.data(), nullptr, count.data(), nullptr),
              "H5Sselect_hyperslab");
    }
    const auto type = memory_type<std::remove_const_t<T>>();
    if constexpr (std::is_const_v<T>)
        check(H5Dwrite(dataset, type, memory.get(), disk.get(), properties, data), "H5Dwrite");
    else
        check(H5Dread(dataset, type, memory.get(), disk.get(), properties, data), "H5Dread");
}

/// @brief Transfers one one-dimensional slice.
template<class T> void transfer(hid_t dataset, hid_t properties, U64 start, U64 count,
                                T* data) {
    transfer(dataset, properties, std::array<hsize_t, 1>{start}, std::array<hsize_t, 1>{count}, data);
}

/// @brief Creates an uncompressed portable 1D dataset and writes this rank's non-overlapping slice.
/// @tparam T Element type of the input span.
/// @param file HDF5 file or group identifier where the dataset will be created.
/// @param properties Dataset transfer property list (e.g., from `collective_transfer()`).
/// @param name Name (or relative path) of the dataset inside `file`.
/// @param total Global number of elements across all MPI ranks.
/// @param start Global starting offset of this rank's contiguous slice.
/// @param values Local contiguous slice of elements to write for this rank.
/// @param offsets If true, forces `H5T_STD_U64LE` on disk (used for CSR offset arrays regardless of host `size_t`).
template<class T> void write(hid_t file, hid_t properties, const char* name,
                             U64 total, U64 start, std::span<const T> values,
                             bool offsets = false) {
    const hsize_t extent = total;
    Handle space{H5Screate_simple(1, &extent, nullptr), H5Sclose};
    // CSR offsets are UInt64 on disk even when the host uses a smaller size_t.
    Handle dataset{H5Dcreate2(file, name, offsets ? H5T_STD_U64LE : file_type<T>(), space.get(),
                             H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose};
    // A globally empty dataset has no allocated address in older parallel HDF5 versions.
    // All ranks know the same total, so they can skip its payload call together.
    if (total != 0)
        transfer(dataset.get(), properties, start, values.size(), values.data());
}

/// @brief Reads a dataset only after checking its extent and primitive datatype.
/// @tparam T Mutable element type of the output span.
/// @tparam Extent Static or dynamic extent of the output `std::span`.
/// @param file HDF5 file or group identifier containing the dataset.
/// @param properties Dataset transfer property list (e.g., from `collective_transfer()`).
/// @param name Name (or relative path) of the dataset inside `file`.
/// @param total Expected global number of elements across all MPI ranks.
/// @param start Global starting offset of this rank's contiguous slice.
/// @param values Local mutable buffer receiving this rank's contiguous slice.
/// @param offsets If true, expects `H5T_STD_U64LE` on disk instead of `file_type<T>()`.
template<class T, std::size_t Extent> void read(hid_t file, hid_t properties, const char* name,
                                                U64 total, U64 start, 
                                                std::span<T, Extent> values, bool offsets = false) {
    Handle dataset{H5Dopen2(file, name, H5P_DEFAULT), H5Dclose};
    Handle space{H5Dget_space(dataset.get()), H5Sclose};
    hsize_t extent = 0;
    mpi::require(H5Sget_simple_extent_ndims(space.get()) == 1, "Invalid HDF5 dataset rank");
    check(H5Sget_simple_extent_dims(space.get(), &extent, nullptr), "H5Sget_simple_extent_dims");
    mpi::require(extent == total && start <= total && values.size() <= total - start,
            std::string{"Invalid dataset extent: "} + name);
    Handle type{H5Dget_type(dataset.get()), H5Tclose};
    const auto target = offsets ? H5T_STD_U64LE : file_type<T>();
    mpi::require(H5Tget_class(type.get()) == H5Tget_class(target), "Invalid dataset datatype class");
    if (H5Tget_class(target) == H5T_INTEGER)
        mpi::require(H5Tget_sign(type.get()) == H5Tget_sign(target), "Invalid dataset integer signedness");
    mpi::require(H5Tget_size(type.get()) <= (offsets ? 8 : sizeof(T)), "Unsafe dataset type narrowing");
    // HDF5 performs permitted endian conversion and datatype widening directly into the output.
    if (total != 0)
        transfer(dataset.get(), properties, start, values.size(), values.data());
}

/// @brief Writes replicated metadata once; every other rank contributes an empty selection.
template<class T> void write_shared(hid_t file, hid_t properties, const char* name,
                                    std::span<const T> values, int rank) {
    // Dataset creation remains collective, without overlapping payload writes.
    write(file, properties, name, values.size(), 0, rank == 0 ? values : values.first(0));
}

/// @brief Resizes an output array after checking its allocation limit.
template<class T> void resize(std::vector<T>& values, U64 count) {
    mpi::require(count <= values.max_size(), "HDF5 array exceeds the host allocation range");
    // Storage is final MeshPart storage; no payload staging array is allocated.
    values.resize(static_cast<std::size_t>(count));
}

} // namespace krona::io::hdf5::detail
