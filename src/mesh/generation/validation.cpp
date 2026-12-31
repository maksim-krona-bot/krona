#include <krona/mesh/generation/config.hpp>
#include <krona/mesh/generation/curve.hpp>
#include <krona/mesh/generation/hex.hpp>
#include <krona/mesh/generation/surface.hpp>
#include <krona/mesh/generation/tfi.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace krona::mesh::generation {
namespace {

constexpr double kSurfaceRelTol = 1e-5;

/// @brief Reports an invalid generator configuration and terminates the MPI job.
/// @param message Human-readable diagnostic message.
[[noreturn]] void fail(const std::string &message) { mpi::fatal("Mesh generator: " + message); }

/// @brief Stores a compiled canonical edge curve and its input-direction flag.
struct CanonicalCurve {
    CompiledCurve curve;                 ///< Compiled curve evaluator in input order.
    bool reversed_from_canonical{false}; ///< True when `spec.vertices[0] > spec.vertices[1]`.
};

/// @brief Stores a compiled face surface and its declared perimeter order.
struct CanonicalSurface {
    CompiledSurface surface; ///< Compiled surface evaluator.
    hex::FaceKey vertices{}; ///< Declared `(0,0), (1,0), (1,1), (0,1)` vertex order.
};

/// @brief Computes a positive reference length from four face corner positions.
/// @param corners Four corner coordinates around the quad perimeter.
/// @return Maximum edge length (at least `1.0` when degenerate).
[[nodiscard]] double face_reference_length(const std::array<Vec3, 4> &corners) noexcept {
    double len = 0.0;
    for (std::size_t i = 0; i < 4; ++i)
        len = std::max(len, (corners[(i + 1) % 4] - corners[i]).norm());
    return (len > 0.0) ? len : 1.0;
}

/// @brief Validates continuity between a configured face surface and its four boundary edge curves.
/// @param spec Raw surface specification.
/// @param compiled Compiled surface evaluator.
/// @param config Full generator configuration containing vertex positions.
/// @param edge_map Lookup from canonical edge key to compiled curves.
/// @param default_lines Straight-line fallback storage for unlisted edges.
void validate_surface_edges(const FaceSurface &spec, const CompiledSurface &compiled,
                            const GeneratorConfig &config,
                            const std::map<hex::EdgeKey, CanonicalCurve> &edge_map,
                            std::vector<CompiledCurve> &default_lines) {
    const std::array<Vec3, 4> corners = {config.vertices[spec.vertices[0]], config.vertices[spec.vertices[1]],
                                         config.vertices[spec.vertices[2]], config.vertices[spec.vertices[3]]};
    const double tol = kSurfaceRelTol * std::max(face_reference_length(corners), std::abs(spec.radius));

    const auto get_edge = [&](std::size_t a, std::size_t b) -> std::pair<const CompiledCurve *, bool> {
        const auto key = hex::edge_key(a, b);
        const auto it = edge_map.find(key);
        if (it != edge_map.end())
            return {&it->second.curve, (a > b) != it->second.reversed_from_canonical};
        default_lines.push_back(CompiledCurve::make_line(config.vertices[a], config.vertices[b]));
        return {&default_lines.back(), false};
    };

    if (spec.type == SurfaceType::SPHERE || spec.type == SurfaceType::CYLINDER ||
        spec.type == SurfaceType::CONE) {
        for (std::size_t i = 0; i < 4; ++i) {
            if (compiled.radial_error(corners[i]) > tol)
                fail("face surface corner does not lie on the specified " +
                     std::string{to_string(spec.type)} + " surface");
            const auto [curve, rev] = get_edge(spec.vertices[i], spec.vertices[(i + 1) % 4]);
            for (double t : {0.25, 0.5, 0.75}) {
                const Vec3 pt = curve->evaluate(t, rev);
                if (compiled.radial_error(pt) > tol)
                    fail("face surface boundary edge deviates from the specified " +
                         std::string{to_string(spec.type)} + " surface; attach a matching edge curve");
            }
        }
    } else if (spec.type == SurfaceType::REVOLVED) {
        const auto [meridian, m_rev] = get_edge(spec.vertices[0], spec.vertices[1]);
        const auto [opposite, o_rev] = get_edge(spec.vertices[3], spec.vertices[2]);
        for (double s : {0.0, 0.25, 0.5, 0.75, 1.0}) {
            const Vec3 expected = compiled.evaluate_revolved(s, 1.0, *meridian, m_rev);
            const Vec3 actual = opposite->evaluate(s, o_rev);
            if ((expected - actual).norm() > tol)
                fail("revolved face opposite edge does not match the rotated meridian curve");
        }
        for (std::size_t side : {std::size_t{0}, std::size_t{1}}) {
            const std::size_t va = (side == 0) ? spec.vertices[0] : spec.vertices[1];
            const std::size_t vb = (side == 0) ? spec.vertices[3] : spec.vertices[2];
            const auto [arc_edge, a_rev] = get_edge(va, vb);
            for (double t : {0.25, 0.5, 0.75}) {
                const Vec3 expected = compiled.evaluate_revolved(static_cast<double>(side), t, *meridian, m_rev);
                const Vec3 actual = arc_edge->evaluate(t, a_rev);
                if ((expected - actual).norm() > tol)
                    fail("revolved face circumferential edge does not match a circular arc around the axis");
            }
        }
    }
}

} // namespace

void validate_generator_config(const GeneratorConfig &cfg) noexcept {
    mpi::guarded([&] {
        mpi::require(!cfg.vertices.empty() && !cfg.blocks.empty(), "Mesh needs vertices and blocks");
        mpi::require(std::isfinite(cfg.scale) && cfg.scale > 0.0, "Mesh scale must be finite and positive");
        for (const auto &v : cfg.vertices) {
            mpi::require(std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z),
                         "Mesh coordinates must be finite after scaling");
        }

        const std::size_t num_vertices = cfg.vertices.size();
        std::vector<bool> used(num_vertices, false);
        std::set<std::array<std::size_t, 8>> block_vertices;
        std::set<hex::EdgeKey> block_edges;
        std::map<hex::FaceKey, hex::FaceKey> block_faces;

        // Pass 1: validate block vertex uniqueness, grading metadata, and record macro edges/faces.
        for (const auto &block : cfg.blocks) {
            auto unique = block.vertices;
            std::sort(unique.begin(), unique.end());
            mpi::require(std::adjacent_find(unique.begin(), unique.end()) == unique.end(),
                         "A block must reference eight distinct vertices");
            mpi::require(block_vertices.insert(unique).second,
                         "Duplicate blocks reference the same eight vertices");

            for (std::size_t i = 0; i < 8; ++i) {
                if (block.vertices[i] >= num_vertices)
                    fail("block '" + block.name + "': vertex index is out of bounds");
                used[block.vertices[i]] = true;
            }
            for (const auto &edge : hex::edges)
                block_edges.insert(hex::edge_key(block.vertices[edge.first], block.vertices[edge.second]));
            for (std::size_t f = 0; f < 6; ++f) {
                const auto fv = hex::face_vertices(block.vertices, f);
                block_faces.emplace(hex::face_key(fv), fv);
            }

            for (std::size_t d = 0; d < 3; ++d) {
                mpi::require(to_string(block.grading_type[d]) != "unknown", "Invalid grading type");
                mpi::require(block.cells[d] > 0 && block.cells[d] < std::numeric_limits<std::size_t>::max(),
                             "Cell counts must be positive and leave room for an endpoint");
                if (!std::isfinite(block.grading[d]) ||
                    (block.grading_type[d] != GradingType::UNIFORM && block.grading[d] <= 0.0)) {
                    fail("block '" + block.name +
                         "': grading must be finite and positive for nonuniform distributions");
                }
                if (!std::isfinite(block.grading_shift[d]))
                    fail("block '" + block.name + "': grading_shift must be finite");
                if (block.grading_type[d] == GradingType::COSINE && block.grading[d] > 1.0)
                    fail("block '" + block.name + "': cosine grading parameter must not exceed 1");
            }
        }
        mpi::require(std::all_of(used.begin(), used.end(), [](bool v) { return v; }),
                     "Every macro vertex must be used by a block");

        // Pass 2: validate and compile optional curved macro edges.
        std::map<hex::EdgeKey, CanonicalCurve> edge_map;
        for (const auto &spec : cfg.edges) {
            if (spec.vertices[0] >= num_vertices || spec.vertices[1] >= num_vertices ||
                spec.vertices[0] == spec.vertices[1]) {
                fail("edge curve must reference two distinct valid vertex indices");
            }
            mpi::require(to_string(spec.type) != "unknown", "Invalid edge curve type");
            const auto key = hex::edge_key(spec.vertices[0], spec.vertices[1]);
            mpi::require(block_edges.contains(key), "Edge curve references an edge absent from all blocks");
            mpi::require(!edge_map.contains(key), "Duplicate edge curve for the same macro edge");
            auto compiled = CompiledCurve::compile(spec, cfg.vertices[spec.vertices[0]],
                                                   cfg.vertices[spec.vertices[1]]);
            edge_map.emplace(key, CanonicalCurve{std::move(compiled), spec.vertices[0] > spec.vertices[1]});
        }

        // Pass 3: validate and compile optional non-Coons macro-face surfaces.
        std::map<hex::FaceKey, CanonicalSurface> surface_map;
        std::vector<CompiledCurve> temp_lines;
        temp_lines.reserve(cfg.faces.size() * 8);
        for (const auto &spec : cfg.faces) {
            auto sorted = spec.vertices;
            std::sort(sorted.begin(), sorted.end());
            if (sorted.back() >= num_vertices ||
                std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
                fail("face surface must reference four distinct valid vertex indices");
            }
            mpi::require(to_string(spec.type) != "unknown", "Invalid face surface type");
            const auto fit = block_faces.find(sorted);
            mpi::require(fit != block_faces.end(), "Face surface references a face absent from all blocks");
            mpi::require(hex::same_perimeter(spec.vertices, fit->second),
                         "Face surface vertices must follow the face perimeter");
            mpi::require(!surface_map.contains(sorted), "Duplicate face surface for the same macro face");
            auto compiled = CompiledSurface::compile(spec);
            validate_surface_edges(spec, compiled, cfg, edge_map, temp_lines);
            surface_map.emplace(sorted, CanonicalSurface{std::move(compiled), spec.vertices});
        }

        // Pass 4: verify sampled block Jacobians (analytic for trilinear, finite-difference for curved).
        const CompiledSurface default_coons = CompiledSurface::make_coons();
        for (const auto &block : cfg.blocks) {
            std::array<CompiledCurve, 12> line_storage;
            BlockGeometry geom;
            geom.is_trilinear = true;
            for (std::size_t c = 0; c < 8; ++c)
                geom.corners[c] = cfg.vertices[block.vertices[c]];
            for (std::size_t e = 0; e < 12; ++e) {
                const std::size_t va = block.vertices[hex::edges[e].first];
                const std::size_t vb = block.vertices[hex::edges[e].second];
                const auto it = edge_map.find(hex::edge_key(va, vb));
                if (it != edge_map.end()) {
                    geom.edges[e] = &it->second.curve;
                    geom.edge_reversed[e] = ((va > vb) != it->second.reversed_from_canonical);
                    if (!it->second.curve.is_line())
                        geom.is_trilinear = false;
                } else {
                    line_storage[e] = CompiledCurve::make_line(cfg.vertices[va], cfg.vertices[vb]);
                    geom.edges[e] = &line_storage[e];
                    geom.edge_reversed[e] = false;
                }
            }
            for (std::size_t f = 0; f < 6; ++f) {
                const auto fv = hex::face_vertices(block.vertices, f);
                const auto it = surface_map.find(hex::face_key(fv));
                if (it != surface_map.end()) {
                    geom.faces[f] = &it->second.surface;
                    geom.face_orient[f] = hex::map_face_orientation(it->second.vertices, fv);
                    if (!it->second.surface.is_coons())
                        geom.is_trilinear = false;
                    if (it->second.surface.type() == SurfaceType::REVOLVED) {
                        const auto m_key = hex::edge_key(it->second.vertices[0], it->second.vertices[1]);
                        for (std::size_t le : hex::face_edges[f]) {
                            const std::size_t ea = block.vertices[hex::edges[le].first];
                            const std::size_t eb = block.vertices[hex::edges[le].second];
                            if (hex::edge_key(ea, eb) == m_key) {
                                const auto mit = edge_map.find(m_key);
                                geom.face_meridian_edge[f] = le;
                                geom.face_meridian_reversed[f] =
                                    (mit != edge_map.end())
                                        ? ((it->second.vertices[0] > it->second.vertices[1]) !=
                                           mit->second.reversed_from_canonical)
                                        : (it->second.vertices[0] != ea);
                                break;
                            }
                        }
                    }
                } else {
                    geom.faces[f] = &default_coons;
                }
            }

            if (geom.is_trilinear) {
                for (double u : {0.0, 0.5, 1.0}) {
                    for (double v : {0.0, 0.5, 1.0}) {
                        for (double w : {0.0, 0.5, 1.0}) {
                            if (!TFI::positive_jacobian(geom.corners, u, v, w))
                                fail("block '" + block.name +
                                     "': inverted or degenerate trilinear map; check HEXA_8 order");
                        }
                    }
                }
            } else {
                for (double u : {0.0, 0.25, 0.5, 0.75, 1.0}) {
                    for (double v : {0.0, 0.25, 0.5, 0.75, 1.0}) {
                        for (double w : {0.0, 0.25, 0.5, 0.75, 1.0}) {
                            if (!TFI::positive_jacobian(geom, u, v, w))
                                fail("block '" + block.name +
                                     "': inverted or degenerate curved TFI map; check edge/surface geometry");
                        }
                    }
                }
            }
        }

        // Pass 5: validate CGNS boundary patch names and face references.
        std::set<std::string> names;
        for (const auto &patch : cfg.boundaries) {
            if (patch.name.empty() || patch.name.size() > 32 || patch.name == "." || patch.name == ".." ||
                patch.name.find('/') != std::string::npos || patch.name.find('\0') != std::string::npos ||
                patch.name == "Volume_HEXA" || patch.name == "GridCoordinates" || patch.name == "ZoneBC" ||
                patch.name == "ZoneType" || !names.insert(patch.name).second) {
                fail("invalid, duplicate or reserved CGNS boundary name '" + patch.name + "'");
            }
            mpi::require(!patch.faces.empty(), "Boundary patch must contain faces");
            for (const auto &face : patch.faces) {
                auto unique = face.vertices;
                std::sort(unique.begin(), unique.end());
                if (unique.back() >= num_vertices ||
                    std::adjacent_find(unique.begin(), unique.end()) != unique.end()) {
                    fail("patch '" + patch.name + "': face needs four distinct valid vertex indices");
                }
            }
        }
    });
}

} // namespace krona::mesh::generation
