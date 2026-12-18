#include <krona/io/solver_fields/hdf5.hpp>
#include <krona/io/hdf5/detail/collective.hpp>
#include <krona/mpi/collectives.hpp>

#include <bit>
#include <cmath>
#include <limits>
#include <set>

namespace krona::io::solver_fields {
namespace {

using namespace hdf5::detail;
using solver_mesh::BlockLayout;
using solver_mesh::BlockSlice;

constexpr U64 magic = 0x4b524f4e41464c44ULL;
constexpr U64 version = 1;
constexpr std::array locations{Location::OwnedCells, Location::Cells, Location::BoundaryFaces};

const char* group_path(Location location) {
    switch (location) {
    case Location::OwnedCells: return "fields/owned_cells";
    case Location::Cells: return "fields/cells";
    case Location::BoundaryFaces: return "fields/boundary_faces";
    }
    mpi::fatal("Invalid solver field location");
}

const BlockSlice& slice_for(const BlockLayout& block, Location location) {
    switch (location) {
    case Location::OwnedCells: return block.owned_cells;
    case Location::Cells: return block.cells;
    case Location::BoundaryFaces: return block.boundary_faces;
    }
    mpi::fatal("Invalid solver field location");
}

bool valid_name(std::string_view name) {
    return !name.empty() && name != "." && name != ".." &&
        name.find('/') == std::string_view::npos && name.find('\0') == std::string_view::npos;
}

void validate_step(Step step) {
    mpi::require(std::isfinite(step.time) && std::isfinite(step.dt) && step.dt >= 0,
                 "Invalid time metadata in field snapshot");
}

void append_number(std::string& schema, U64 value) {
    schema += std::to_string(value);
    schema += ':';
}

void append_string(std::string& schema, std::string_view value) {
    append_number(schema, value.size());
    schema += value;
}

std::string collective_schema(std::string_view operation, const std::filesystem::path& path,
                              const BlockLayout& block, mpi::CommView comm) {
    mpi::require(mpi::is_active() && !comm.is_null(), "Field I/O requires an active communicator");
    mpi::require_main_thread();
    mpi::require(!path.empty(), "Field snapshot path is empty");
    mpi::require(block.decomposition_id != solver_mesh::DecompositionId{} && block.blocks == comm.size() &&
                 block.rank == comm.rank() && block.block >= 0 && block.block < block.blocks,
                 "Field I/O requires the layout returned by the mesh reader on this communicator");

    std::string schema;
    append_string(schema, operation);
    append_string(schema, path.string());
    for (const auto byte : block.decomposition_id) append_number(schema, byte);
    for (const auto location : locations) {
        const auto& slice = slice_for(block, location);
        mpi::require(slice.start <= slice.total && slice.count <= slice.total - slice.start,
                     "Invalid field row range in mesh layout");
        append_number(schema, slice.total);
    }
    return schema;
}

/// @brief Checks the complete call schema before entering collective HDF5 operations.
void require_matching_schema(std::string schema, mpi::CommView comm) {
    auto length = static_cast<U64>(schema.size());
    mpi::broadcast(comm, length);
    mpi::require(length == schema.size(), "Field I/O metadata differs across ranks");
    const auto local = schema;
    mpi::broadcast(comm, std::span{schema.data(), schema.size()});
    mpi::require(schema == local, "Field I/O metadata differs across ranks");
}

template<bool ReadOnly>
void append_fields(std::string& schema, const BlockLayout& block,
                   std::span<const FieldView<ReadOnly>> fields) {
    append_number(schema, fields.size());
    std::set<std::pair<Location, std::string_view>> names;
    for (const auto& field : fields) {
        const auto& slice = slice_for(block, field.location);
        mpi::require(valid_name(field.name) && names.emplace(field.location, field.name).second,
                     "Invalid or duplicate field name within its location");
        mpi::require(field.components != 0 && slice.total <= std::numeric_limits<U64>::max() / field.components,
                     "Invalid field component count or dataset size");
        const auto count = std::visit([](const auto& values) { return values.size(); }, field.values);
        mpi::require(count == slice.count * field.components, "Field buffer does not match this block's row count");
        append_number(schema, static_cast<U64>(field.location));
        append_string(schema, field.name);
        append_number(schema, field.components);
        append_number(schema, field.values.index());
    }
}

template<std::size_t... I>
auto primitive_types(std::index_sequence<I...>) {
    return std::array{file_type<std::remove_const_t<typename
        std::variant_alternative_t<I, detail::Buffer<true>>::element_type>>()...};
}

ValueType dataset_type(hid_t dataset) {
    Handle type{H5Dget_type(dataset), H5Tclose};
    // ValueType and the span variant share the same order.
    const auto supported = primitive_types(std::make_index_sequence<std::variant_size_v<detail::Buffer<true>>>{});
    for (std::size_t i = 0; i < supported.size(); ++i) {
        const auto same = H5Tequal(type.get(), supported[i]);
        check(same, "H5Tequal(field)");
        if (same > 0) return static_cast<ValueType>(i);
    }
    mpi::fatal("Unsupported solver field datatype");
}

std::size_t dataset_components(hid_t dataset, U64 rows) {
    Handle space{H5Dget_space(dataset), H5Sclose};
    mpi::require(H5Sget_simple_extent_ndims(space.get()) == 2, "Invalid solver field dataset rank");
    std::array<hsize_t, 2> dims{};
    check(H5Sget_simple_extent_dims(space.get(), dims.data(), nullptr), "H5Sget_simple_extent_dims(field)");
    mpi::require(dims[0] == rows && dims[1] > 0 && dims[1] <= std::numeric_limits<std::size_t>::max() &&
                 rows <= std::numeric_limits<U64>::max() / dims[1],
                 "Invalid solver field dataset shape");
    return static_cast<std::size_t>(dims[1]);
}

void create_group(hid_t file, const char* name) {
    Handle group{H5Gcreate2(file, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose};
}

std::string dataset_path(Location location, std::string_view name) {
    std::string path = group_path(location);
    path += '/';
    path += name;
    return path;
}

void write_field(hid_t file, hid_t properties, const BlockLayout& block, const WriteField& field) {
    const auto& slice = slice_for(block, field.location);
    const auto path = dataset_path(field.location, field.name);
    const std::array<hsize_t, 2> dims{slice.total, field.components};
    Handle space{H5Screate_simple(2, dims.data(), nullptr), H5Sclose};

    std::visit([&](const auto& values) {
        using T = typename std::remove_cvref_t<decltype(values)>::value_type;
        Handle dataset{H5Dcreate2(file, path.c_str(), file_type<T>(), space.get(),
                                 H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose};
        if (slice.total != 0)
            transfer(dataset.get(), properties, std::array<hsize_t, 2>{slice.start, 0},
                     std::array<hsize_t, 2>{slice.count, field.components}, values.data());
    }, field.values);
}

void read_field(hid_t file, hid_t properties, const BlockLayout& block, const ReadField& field) {
    const auto& slice = slice_for(block, field.location);
    const auto path = dataset_path(field.location, field.name);
    Handle dataset{H5Dopen2(file, path.c_str(), H5P_DEFAULT), H5Dclose};
    mpi::require(dataset_components(dataset.get(), slice.total) == field.components,
                 "Solver field component count does not match file");
    mpi::require(static_cast<std::size_t>(dataset_type(dataset.get())) == field.values.index(),
                 "Solver field buffer type does not match file");

    if (slice.total != 0)
        std::visit([&](const auto& values) {
            transfer(dataset.get(), properties, std::array<hsize_t, 2>{slice.start, 0},
                     std::array<hsize_t, 2>{slice.count, field.components}, values.data());
        }, field.values);
}

Step read_step(hid_t file, hid_t properties, const BlockLayout& block) {
    const auto complete = H5Lexists(file, "meta/complete", H5P_DEFAULT);
    mpi::require(complete > 0, "Field snapshot is incomplete");
    std::array<std::uint8_t, 1> marker{};
    read(file, properties, "meta/complete", marker.size(), 0, std::span{marker});
    mpi::require(marker[0] == 1, "Field snapshot is incomplete");

    std::array<U64, 3> header{};
    read(file, properties, "meta/header", header.size(), 0, std::span{header});
    mpi::require(header[0] == magic && header[1] == version, "Unsupported solver field format");
    solver_mesh::DecompositionId id{};
    read(file, properties, "meta/decomposition_id", id.size(), 0, std::span{id});
    mpi::require(id == block.decomposition_id, "Field snapshot belongs to a different mesh decomposition");

    std::array<double, 2> times{};
    read(file, properties, "meta/time", times.size(), 0, std::span{times});
    const Step step{header[2], times[0], times[1]};
    validate_step(step);
    return step;
}

void inspect_group(hid_t file, const BlockLayout& block, Location location, std::vector<FieldInfo>& fields) {
    Handle group{H5Gopen2(file, group_path(location), H5P_DEFAULT), H5Gclose};
    H5G_info_t info{};
    check(H5Gget_info(group.get(), &info), "H5Gget_info(fields)");
    const auto rows = slice_for(block, location).total;
    for (hsize_t i = 0; i < info.nlinks; ++i) {
        const auto size = H5Lget_name_by_idx(group.get(), ".", H5_INDEX_NAME, H5_ITER_INC, i, nullptr, 0, H5P_DEFAULT);
        mpi::require(size > 0, "Cannot read field dataset name");
        const auto length = static_cast<std::size_t>(size);
        std::string name(length + 1, '\0');
        mpi::require(H5Lget_name_by_idx(group.get(), ".", H5_INDEX_NAME, H5_ITER_INC, i,
                                      name.data(), name.size(), H5P_DEFAULT) == size,
                     "Cannot read field dataset name");
        name.resize(length);
        Handle dataset{H5Dopen2(group.get(), name.c_str(), H5P_DEFAULT), H5Dclose};
        fields.push_back({std::move(name), location, dataset_components(dataset.get(), rows), dataset_type(dataset.get())});
    }
}

} // namespace

void export_fields_hdf5(const std::filesystem::path& path, const BlockLayout& block,
                        mpi::CommView comm, Step step, std::span<const WriteField> fields) {
    using namespace hdf5::detail;
    mpi::guarded([&] {
        auto schema = collective_schema("write", path, block, comm);
        validate_step(step);
        append_number(schema, step.step);
        append_number(schema, std::bit_cast<U64>(step.time));
        append_number(schema, std::bit_cast<U64>(step.dt));
        append_fields(schema, block, fields);
        require_matching_schema(std::move(schema), comm);

        auto access = file_access(comm);
        Handle file{H5Fcreate(path.string().c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, access.get()), H5Fclose};
        auto properties = collective_transfer();
        create_group(file.get(), "meta");
        create_group(file.get(), "fields");
        for (const auto location : locations) create_group(file.get(), group_path(location));

        const std::array<U64, 3> header{magic, version, step.step};
        const std::array<double, 2> times{step.time, step.dt};
        write_shared(file.get(), properties.get(), "meta/header", std::span<const U64>{header}, comm.rank());
        write_shared(file.get(), properties.get(), "meta/decomposition_id",
                     std::span<const std::uint8_t>{block.decomposition_id}, comm.rank());
        write_shared(file.get(), properties.get(), "meta/time", std::span<const double>{times}, comm.rank());

        for (const auto& field : fields) write_field(file.get(), properties.get(), block, field);

        // Publish the completion marker only after the metadata and payload have been flushed.
        check(H5Fflush(file.get(), H5F_SCOPE_GLOBAL), "H5Fflush(field snapshot)");
        const std::array<std::uint8_t, 1> marker{1};
        write_shared(file.get(), properties.get(), "meta/complete", std::span<const std::uint8_t>{marker}, comm.rank());
        file.close();
    });
}

SnapshotInfo inspect_fields_hdf5(const std::filesystem::path& path, const BlockLayout& block,
                                 mpi::CommView comm) {
    using namespace hdf5::detail;
    return mpi::guarded([&] {
        require_matching_schema(collective_schema("inspect", path, block, comm), comm);
        auto access = file_access(comm);
        Handle file{H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, access.get()), H5Fclose};
        auto properties = collective_transfer();
        SnapshotInfo info{read_step(file.get(), properties.get(), block), {}};
        for (const auto location : locations) inspect_group(file.get(), block, location, info.fields);
        file.close();
        return info;
    });
}

Step import_fields_hdf5(const std::filesystem::path& path, const BlockLayout& block,
                        mpi::CommView comm, std::span<const ReadField> fields) {
    using namespace hdf5::detail;
    return mpi::guarded([&] {
        auto schema = collective_schema("read", path, block, comm);
        append_fields(schema, block, fields);
        require_matching_schema(std::move(schema), comm);
        auto access = file_access(comm);
        Handle file{H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, access.get()), H5Fclose};
        auto properties = collective_transfer();
        const auto step = read_step(file.get(), properties.get(), block);
        for (const auto& field : fields) read_field(file.get(), properties.get(), block, field);
        file.close();
        return step;
    });
}

} // namespace krona::io::solver_fields
