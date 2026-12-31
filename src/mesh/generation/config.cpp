#include <krona/mesh/generation/config.hpp>

#include <krona/mesh/generation/primitives.hpp>
#include <krona/mesh/generation/sweep.hpp>
#include <krona/toml_config/file.hpp>
#include <krona/toml_config/toml.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace krona::mesh::generation {
namespace {

/// @brief Reads a fixed-size TOML array of nonnegative integers representable by `size_t`.
/// @tparam N Exact required array length.
/// @param reader Diagnostic reader prefixing error messages.
/// @param entries TOML array node to decode.
/// @param key Key name shown in diagnostics.
/// @return Decoded integer array.
template <std::size_t N>
[[nodiscard]] std::array<std::size_t, N> read_indices(const toml_config::TomlReader &reader,
                                                      const toml::array &entries, std::string_view key) {
    if (entries.size() != N)
        reader.error("'" + std::string{key} + "' must contain " + std::to_string(N) + " integers");

    std::array<std::size_t, N> values{};
    for (std::size_t i = 0; i < N; ++i) {
        const auto *integer = entries[i].as_integer();
        if (!integer || !std::in_range<std::size_t>(integer->get())) {
            reader.error("'" + std::string{key} + "[" + std::to_string(i) +
                         "]' must be a nonnegative integer representable by size_t");
        }
        values[i] = static_cast<std::size_t>(integer->get());
    }
    return values;
}

/// @brief Reads a 3D point/vector from a TOML node and optionally multiplies by `scale`.
/// @param node TOML node expected to be an array of 2 (if `allow_2d`) or 3 finite numbers.
/// @param label Diagnostic label for error messages.
/// @param scale Coordinate multiplier (`1.0` for directions).
/// @param reader Diagnostic reader prefixing error messages.
/// @param allow_2d When true, `[x, y]` is accepted and mapped to `[x, y, 0]`.
/// @return Decoded Cartesian point or vector.
[[nodiscard]] Vec3 read_vec3_node(const toml::node &node, const std::string &label, double scale,
                                  const toml_config::TomlReader &reader, bool allow_2d = false) {
    const auto *coords = node.as_array();
    if (!coords || (coords->size() != 3 && !(allow_2d && coords->size() == 2))) {
        reader.error(label + (allow_2d ? " must contain two or three numbers" : " must contain three numbers"));
    }

    std::array<double, 3> values{0.0, 0.0, 0.0};
    for (std::size_t axis = 0; axis < coords->size(); ++axis) {
        const auto &component = (*coords)[axis];
        const auto value = component.value<double>();
        if (!component.is_number() || !value || !std::isfinite(*value))
            reader.error(label + " must contain finite numbers");
        values[axis] = *value * scale;
    }
    return {values[0], values[1], values[2]};
}

/// @brief Reads an optional 3D vector key from `table`, scaling coordinates when requested.
[[nodiscard]] std::optional<Vec3> read_optional_vec3(const toml::table &table, std::string_view key,
                                                     double scale, const toml_config::TomlReader &reader,
                                                     bool allow_2d = false) {
    const auto *node = table.get(key);
    if (!node)
        return std::nullopt;
    return read_vec3_node(*node, std::string{key}, scale, reader, allow_2d);
}

/// @brief Reads a required 3D vector key from `table`, scaling coordinates when requested.
[[nodiscard]] Vec3 read_required_vec3(const toml::table &table, std::string_view key, double scale,
                                      const toml_config::TomlReader &reader, bool allow_2d = false) {
    const auto opt = read_optional_vec3(table, key, scale, reader, allow_2d);
    if (!opt.has_value())
        reader.error("missing required key '" + std::string{key} + "'");
    return *opt;
}

/// @brief Reads a fixed-size array of finite doubles from an optional TOML key.
template <std::size_t N>
[[nodiscard]] std::array<double, N> read_doubles(const toml::table &table, std::string_view key,
                                                 const std::array<double, N> &fallback,
                                                 const toml_config::TomlReader &reader) {
    if (!table.contains(key))
        return fallback;
    return reader.vector<N>(table, key, fallback);
}

/// @brief Reads a fixed-size array of grading type names from an optional TOML key.
template <std::size_t N>
[[nodiscard]] std::array<GradingType, N> read_grading_types(const toml::table &table, std::string_view key,
                                                            const toml_config::TomlReader &reader) {
    std::array<GradingType, N> types{};
    if (!table.contains(key))
        return types;
    const auto &arr = reader.array(table, key);
    if (arr.size() != N)
        reader.error(std::string{key} + " must contain " + std::to_string(N) + " strings");
    for (std::size_t i = 0; i < N; ++i) {
        const auto *str = arr[i].as_string();
        if (!str)
            reader.error(std::string{key} + " must contain " + std::to_string(N) + " strings");
        types[i] = parse_grading_type(str->get());
    }
    return types;
}

/// @brief Reads `[mesh]` metadata and physical macro coordinates.
void read_mesh(const toml::table &root, std::string &name, double &scale, std::vector<Vec3> &vertices,
               bool require_vertices, bool allow_2d_vertices) {
    const toml_config::TomlReader reader{"Mesh generator [mesh]"};
    const auto &mesh = reader.table(root, "mesh", require_vertices);
    reader.check_keys(mesh, require_vertices ? std::initializer_list<std::string_view>{"name", "scale", "vertices"}
                                             : std::initializer_list<std::string_view>{"name", "scale"});
    name = reader.string(mesh, "name", name);
    scale = reader.number(mesh, "scale", scale);
    if (!(scale > 0.0))
        reader.error("scale must be positive");

    if (require_vertices) {
        const auto &verts = reader.array(mesh, "vertices");
        vertices.reserve(verts.size());
        for (std::size_t i = 0; i < verts.size(); ++i)
            vertices.push_back(read_vec3_node(verts[i], "vertices[" + std::to_string(i) + "]", scale, reader,
                                              allow_2d_vertices));
    }
}

/// @brief Decodes one 3D `[[blocks]]` entry.
[[nodiscard]] MacroBlock read_block(const toml::node &node, std::size_t index) {
    const toml_config::TomlReader reader{"Mesh generator blocks[" + std::to_string(index) + "]"};
    const auto *table = node.as_table();
    if (!table)
        reader.error("entry must be a table");
    reader.check_keys(*table, {"name", "vertices", "cells", "grading_type", "grading", "grading_shift"});

    MacroBlock block;
    block.name = reader.string(*table, "name", "block_" + std::to_string(index));
    block.vertices = read_indices<8>(reader, reader.array(*table, "vertices"), "vertices");
    block.cells = read_indices<3>(reader, reader.array(*table, "cells"), "cells");
    block.grading_type = read_grading_types<3>(*table, "grading_type", reader);
    block.grading = read_doubles<3>(*table, "grading", block.grading, reader);
    block.grading_shift = read_doubles<3>(*table, "grading_shift", block.grading_shift, reader);
    return block;
}

/// @brief Decodes one 2D quad `[[blocks]]` entry for `[extrude]` or `[revolve]` mode.
[[nodiscard]] QuadBlock2D read_quad_block(const toml::node &node, std::size_t index) {
    const toml_config::TomlReader reader{"Mesh generator blocks[" + std::to_string(index) + "]"};
    const auto *table = node.as_table();
    if (!table)
        reader.error("entry must be a table");
    reader.check_keys(*table, {"name", "vertices", "cells", "grading_type", "grading", "grading_shift"});

    QuadBlock2D block;
    block.name = reader.string(*table, "name", "block_" + std::to_string(index));
    block.vertices = read_indices<4>(reader, reader.array(*table, "vertices"), "vertices");
    block.cells = read_indices<2>(reader, reader.array(*table, "cells"), "cells");
    block.grading_type = read_grading_types<2>(*table, "grading_type", reader);
    block.grading = read_doubles<2>(*table, "grading", block.grading, reader);
    block.grading_shift = read_doubles<2>(*table, "grading_shift", block.grading_shift, reader);
    return block;
}

/// @brief Decodes one `[[edges]]` curved edge entry.
[[nodiscard]] EdgeCurve read_edge(const toml::node &node, std::size_t index, double scale, bool allow_2d) {
    const toml_config::TomlReader reader{"Mesh generator edges[" + std::to_string(index) + "]"};
    const auto *table = node.as_table();
    if (!table)
        reader.error("entry must be a table");
    reader.check_keys(*table, {"vertices", "type", "point", "center", "normal", "points"});

    EdgeCurve curve;
    curve.vertices = read_indices<2>(reader, reader.array(*table, "vertices"), "vertices");
    curve.type = parse_curve_type(reader.string(*table, "type"));
    curve.point = read_optional_vec3(*table, "point", scale, reader, allow_2d);
    curve.center = read_optional_vec3(*table, "center", scale, reader, allow_2d);
    curve.normal = read_optional_vec3(*table, "normal", 1.0, reader, false);
    if (table->contains("points")) {
        const auto &pts = reader.array(*table, "points");
        curve.points.reserve(pts.size());
        for (std::size_t i = 0; i < pts.size(); ++i)
            curve.points.push_back(read_vec3_node(pts[i], "points[" + std::to_string(i) + "]", scale, reader,
                                                  allow_2d));
    }
    return curve;
}

/// @brief Decodes one `[[faces]]` surface definition entry.
[[nodiscard]] FaceSurface read_face_surface(const toml::node &node, std::size_t index, double scale) {
    const toml_config::TomlReader reader{"Mesh generator faces[" + std::to_string(index) + "]"};
    const auto *table = node.as_table();
    if (!table)
        reader.error("entry must be a table");
    reader.check_keys(*table, {"vertices", "type", "center", "origin", "end_point", "axis", "radius",
                               "end_radius"});

    FaceSurface surf;
    surf.vertices = read_indices<4>(reader, reader.array(*table, "vertices"), "vertices");
    surf.type = parse_surface_type(reader.string(*table, "type"));
    if (surf.type == SurfaceType::REVOLVED)
        reader.error("'revolved' faces are generated automatically by [revolve]");

    if (surf.type == SurfaceType::SPHERE) {
        surf.origin = read_required_vec3(*table, "center", scale, reader);
        surf.radius = reader.number(*table, "radius") * scale;
    } else if (surf.type == SurfaceType::CYLINDER) {
        surf.origin = read_required_vec3(*table, "origin", scale, reader);
        surf.axis = read_required_vec3(*table, "axis", 1.0, reader);
        surf.radius = reader.number(*table, "radius") * scale;
    } else if (surf.type == SurfaceType::CONE) {
        surf.origin = read_required_vec3(*table, "origin", scale, reader);
        surf.end_point = read_required_vec3(*table, "end_point", scale, reader);
        surf.radius = reader.number(*table, "radius") * scale;
        surf.end_radius = reader.number(*table, "end_radius") * scale;
    }
    return surf;
}

/// @brief Decodes one 3D `[[boundaries]]` patch entry.
[[nodiscard]] BoundaryPatch read_patch(const toml::node &node, std::size_t index) {
    const toml_config::TomlReader reader{"Mesh generator boundaries[" + std::to_string(index) + "]"};
    const auto *table = node.as_table();
    if (!table)
        reader.error("entry must be a table");
    reader.check_keys(*table, {"name", "faces"});

    BoundaryPatch patch;
    patch.name = reader.string(*table, "name", "patch_" + std::to_string(index));
    const auto &faces = reader.array(*table, "faces");
    patch.faces.reserve(faces.size());
    for (const auto &node_face : faces) {
        const auto *vertices = node_face.as_array();
        if (!vertices)
            reader.error("each face must be an array of four vertex indices");
        patch.faces.push_back({read_indices<4>(reader, *vertices, "faces")});
    }
    return patch;
}

/// @brief Decodes one 2D `[[boundaries]]` patch entry defined by profile edges.
[[nodiscard]] BoundaryPatch2D read_patch_2d(const toml::node &node, std::size_t index) {
    const toml_config::TomlReader reader{"Mesh generator boundaries[" + std::to_string(index) + "]"};
    const auto *table = node.as_table();
    if (!table)
        reader.error("entry must be a table");
    reader.check_keys(*table, {"name", "edges"});

    BoundaryPatch2D patch;
    patch.name = reader.string(*table, "name", "patch_" + std::to_string(index));
    const auto &edges = reader.array(*table, "edges");
    patch.edges.reserve(edges.size());
    for (const auto &node_edge : edges) {
        const auto *vertices = node_edge.as_array();
        if (!vertices)
            reader.error("each boundary edge must be an array of two vertex indices");
        patch.edges.push_back(read_indices<2>(reader, *vertices, "edges"));
    }
    return patch;
}

/// @brief Decodes one `[[primitives]]` entry and scales physical lengths by `scale`.
[[nodiscard]] PrimitiveSpec read_primitive(const toml::node &node, std::size_t index, double scale) {
    const toml_config::TomlReader reader{"Mesh generator primitives[" + std::to_string(index) + "]"};
    const auto *table = node.as_table();
    if (!table)
        reader.error("entry must be a table");
    reader.check_keys(*table,
                      {"name", "type", "origin", "center", "axis", "length", "radius", "radius_start",
                       "radius_end", "inner_radius", "outer_radius", "outer_size", "core_fraction",
                       "cells_core", "cells_radial", "cells_axial", "radial_grading_type",
                       "radial_grading", "radial_grading_shift", "axial_grading_type", "axial_grading",
                       "axial_grading_shift", "start_patch", "end_patch", "wall_patch", "inner_patch",
                       "outer_patch"});

    PrimitiveSpec spec;
    spec.name = reader.string(*table, "name", "prim_" + std::to_string(index));
    const auto type_name = reader.string(*table, "type");
    if (type_name == "cylinder")
        spec.type = PrimitiveType::CYLINDER;
    else if (type_name == "annulus")
        spec.type = PrimitiveType::ANNULUS;
    else if (type_name == "sphere")
        spec.type = PrimitiveType::SPHERE;
    else if (type_name == "spherical_shell")
        spec.type = PrimitiveType::SPHERICAL_SHELL;
    else
        reader.error("unknown primitive type '" + type_name +
                     "' (expected cylinder, annulus, sphere or spherical_shell)");

    if (table->contains("origin") && table->contains("center"))
        reader.error("specify at most one of 'origin' or 'center'");
    if (auto p = read_optional_vec3(*table, "origin", scale, reader))
        spec.origin = *p;
    else if (auto c = read_optional_vec3(*table, "center", scale, reader))
        spec.origin = *c;
    if (auto ax = read_optional_vec3(*table, "axis", 1.0, reader))
        spec.axis = *ax;

    spec.length = reader.number(*table, "length", spec.length) * scale;
    spec.radius = reader.number(*table, "radius", spec.radius) * scale;
    if (table->contains("radius_start"))
        spec.radius_start = reader.number(*table, "radius_start") * scale;
    if (table->contains("radius_end"))
        spec.radius_end = reader.number(*table, "radius_end") * scale;
    spec.inner_radius = reader.number(*table, "inner_radius", spec.inner_radius) * scale;
    if (table->contains("outer_radius"))
        spec.outer_radius = reader.number(*table, "outer_radius") * scale;
    if (table->contains("outer_size")) {
        const auto &arr = reader.array(*table, "outer_size");
        if (spec.type == PrimitiveType::ANNULUS) {
            if (arr.size() != 2)
                reader.error("annulus 'outer_size' must contain two numbers [Lx, Ly]");
            const auto v = reader.vector<2>(*table, "outer_size", {0.0, 0.0});
            spec.outer_rect = std::array<double, 2>{v[0] * scale, v[1] * scale};
        } else if (spec.type == PrimitiveType::SPHERICAL_SHELL) {
            if (arr.size() != 3)
                reader.error("spherical_shell 'outer_size' must contain three numbers [Lx, Ly, Lz]");
            const auto v = reader.vector<3>(*table, "outer_size", {0.0, 0.0, 0.0});
            spec.outer_box = std::array<double, 3>{v[0] * scale, v[1] * scale, v[2] * scale};
        } else {
            reader.error("'outer_size' is valid only for annulus or spherical_shell");
        }
    }

    spec.core_fraction = reader.number(*table, "core_fraction", spec.core_fraction);
    spec.cells_core = reader.positive_integer<std::size_t>(*table, "cells_core", spec.cells_core);
    spec.cells_radial = reader.positive_integer<std::size_t>(*table, "cells_radial", spec.cells_radial);
    spec.cells_axial = reader.positive_integer<std::size_t>(*table, "cells_axial", spec.cells_axial);

    if (table->contains("radial_grading_type"))
        spec.radial_grading_type = parse_grading_type(reader.string(*table, "radial_grading_type"));
    spec.radial_grading = reader.number(*table, "radial_grading", spec.radial_grading);
    spec.radial_grading_shift = reader.number(*table, "radial_grading_shift", spec.radial_grading_shift);
    if (table->contains("axial_grading_type"))
        spec.axial_grading_type = parse_grading_type(reader.string(*table, "axial_grading_type"));
    spec.axial_grading = reader.number(*table, "axial_grading", spec.axial_grading);
    spec.axial_grading_shift = reader.number(*table, "axial_grading_shift", spec.axial_grading_shift);

    spec.start_patch = reader.string(*table, "start_patch", spec.start_patch);
    spec.end_patch = reader.string(*table, "end_patch", spec.end_patch);
    spec.wall_patch = reader.string(*table, "wall_patch", spec.wall_patch);
    spec.inner_patch = reader.string(*table, "inner_patch", spec.inner_patch);
    spec.outer_patch = reader.string(*table, "outer_patch", spec.outer_patch);
    return spec;
}

/// @brief Decodes `[extrude]` options from a TOML table.
[[nodiscard]] ExtrudeOptions read_extrude_options(const toml::table &table, double scale) {
    const toml_config::TomlReader reader{"Mesh generator [extrude]"};
    reader.check_keys(table, {"vector", "cells", "grading_type", "grading", "grading_shift", "start_patch",
                              "end_patch"});
    ExtrudeOptions opts;
    opts.vector = read_required_vec3(table, "vector", scale, reader);
    opts.cells = reader.positive_integer<std::size_t>(table, "cells", opts.cells);
    if (table.contains("grading_type"))
        opts.grading_type = parse_grading_type(reader.string(table, "grading_type"));
    opts.grading = reader.number(table, "grading", opts.grading);
    opts.grading_shift = reader.number(table, "grading_shift", opts.grading_shift);
    opts.start_patch = reader.string(table, "start_patch", opts.start_patch);
    opts.end_patch = reader.string(table, "end_patch", opts.end_patch);
    return opts;
}

/// @brief Decodes `[revolve]` options from a TOML table.
[[nodiscard]] RevolveOptions read_revolve_options(const toml::table &table, double scale) {
    const toml_config::TomlReader reader{"Mesh generator [revolve]"};
    reader.check_keys(table, {"origin", "axis", "angle_deg", "cells", "grading_type", "grading",
                              "grading_shift", "start_patch", "end_patch"});
    RevolveOptions opts;
    if (auto o = read_optional_vec3(table, "origin", scale, reader))
        opts.origin = *o;
    opts.axis = read_required_vec3(table, "axis", 1.0, reader);
    opts.angle_deg = reader.number(table, "angle_deg", opts.angle_deg);
    opts.cells = reader.positive_integer<std::size_t>(table, "cells", opts.cells);
    if (table.contains("grading_type"))
        opts.grading_type = parse_grading_type(reader.string(table, "grading_type"));
    opts.grading = reader.number(table, "grading", opts.grading);
    opts.grading_shift = reader.number(table, "grading_shift", opts.grading_shift);
    opts.start_patch = reader.string(table, "start_patch", opts.start_patch);
    opts.end_patch = reader.string(table, "end_patch", opts.end_patch);
    return opts;
}

/// @brief Decodes the TOML document into a canonical validated 3D `GeneratorConfig`.
[[nodiscard]] GeneratorConfig decode(const toml::table &root) {
    const toml_config::TomlReader reader{"Mesh generator"};
    reader.check_keys(root, {"mesh", "blocks", "edges", "faces", "boundaries", "extrude", "revolve",
                             "primitives"});

    const bool has_extrude = root.contains("extrude");
    const bool has_revolve = root.contains("revolve");
    const bool has_primitives = root.contains("primitives");
    const int mode_count = (has_extrude ? 1 : 0) + (has_revolve ? 1 : 0) + (has_primitives ? 1 : 0);
    if (mode_count > 1)
        reader.error("sections [extrude], [revolve], and [[primitives]] are mutually exclusive");

    GeneratorConfig result;
    if (has_primitives) {
        if (root.contains("blocks") || root.contains("edges") || root.contains("faces") ||
            root.contains("boundaries")) {
            reader.error("[[primitives]] cannot be combined with [[blocks]], [[edges]], [[faces]], or "
                         "[[boundaries]]");
        }
        std::vector<Vec3> unused_verts;
        read_mesh(root, result.name, result.scale, unused_verts, false, false);
        const auto &prims = reader.array(root, "primitives");
        std::vector<PrimitiveSpec> specs;
        specs.reserve(prims.size());
        for (std::size_t i = 0; i < prims.size(); ++i)
            specs.push_back(read_primitive(prims[i], i, result.scale));
        result = build_primitives(result.name, result.scale, specs);
    } else if (has_extrude || has_revolve) {
        if (root.contains("faces"))
            reader.error("[[faces]] is not supported directly in [extrude]/[revolve] 2D mode");
        Profile2D profile;
        read_mesh(root, profile.name, profile.scale, profile.vertices, true, true);
        const auto &blocks = reader.array(root, "blocks");
        profile.blocks.reserve(blocks.size());
        for (std::size_t i = 0; i < blocks.size(); ++i)
            profile.blocks.push_back(read_quad_block(blocks[i], i));
        const auto &edges = reader.array(root, "edges", false);
        profile.edges.reserve(edges.size());
        for (std::size_t i = 0; i < edges.size(); ++i)
            profile.edges.push_back(read_edge(edges[i], i, profile.scale, true));
        const auto &patches = reader.array(root, "boundaries", false);
        profile.boundaries.reserve(patches.size());
        for (std::size_t i = 0; i < patches.size(); ++i)
            profile.boundaries.push_back(read_patch_2d(patches[i], i));

        if (has_extrude)
            result = extrude_2d(profile, read_extrude_options(reader.table(root, "extrude", true), profile.scale));
        else
            result = revolve_2d(profile, read_revolve_options(reader.table(root, "revolve", true), profile.scale));
    } else {
        read_mesh(root, result.name, result.scale, result.vertices, true, false);
        const auto &blocks = reader.array(root, "blocks");
        result.blocks.reserve(blocks.size());
        for (std::size_t i = 0; i < blocks.size(); ++i)
            result.blocks.push_back(read_block(blocks[i], i));
        const auto &edges = reader.array(root, "edges", false);
        result.edges.reserve(edges.size());
        for (std::size_t i = 0; i < edges.size(); ++i)
            result.edges.push_back(read_edge(edges[i], i, result.scale, false));
        const auto &faces = reader.array(root, "faces", false);
        result.faces.reserve(faces.size());
        for (std::size_t i = 0; i < faces.size(); ++i)
            result.faces.push_back(read_face_surface(faces[i], i, result.scale));
        const auto &patches = reader.array(root, "boundaries", false);
        result.boundaries.reserve(patches.size());
        for (std::size_t i = 0; i < patches.size(); ++i)
            result.boundaries.push_back(read_patch(patches[i], i));
    }

    validate_generator_config(result);
    return result;
}

} // namespace

GeneratorConfig parse_generator_config(const std::string &path, mpi::CommView comm) noexcept {
    return mpi::guarded([&] {
        // Only the master opens the file; every rank parses identical broadcast text.
        const auto text = toml_config::read_broadcast(path, comm);
        const toml_config::TomlReader reader{"Mesh generator"};
        return decode(reader.parse_text(text, path));
    });
}

} // namespace krona::mesh::generation
