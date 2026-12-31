#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <krona/mesh/generation/vec3.hpp>
#include <krona/mpi/communicator.hpp>
#include <krona/mpi/error.hpp>

namespace krona::mesh::generation {

/// @brief Selects the normalized 1D node distribution along one block axis.
enum class GradingType : std::uint8_t {
    UNIFORM = 0,            ///< Equal spacing on `[0, 1]`.
    GEOMETRIC = 1,          ///< Constant cell-width ratio; parameter is `last_width / first_width`.
    TANH_START = 2,         ///< Hyperbolic tangent clustering toward `s = 0`.
    TANH_END = 3,           ///< Hyperbolic tangent clustering toward `s = 1`.
    TANH_BOTH = 4,          ///< Symmetric hyperbolic tangent clustering toward both endpoints.
    TANH_SHIFTED_START = 5, ///< Shifted tanh with inflection point at `s = grading_shift`.
    TANH_SHIFTED_END = 6,   ///< Mirror image of `TANH_SHIFTED_START` with inflection at `s = 1 - grading_shift`.
    SINH_START = 7,         ///< Hyperbolic sine clustering toward `s = 0`.
    SINH_END = 8,           ///< Hyperbolic sine clustering toward `s = 1`.
    COSINE = 9              ///< Blend between uniform and pure cosine spacing (`0 < beta <= 1`).
};

/// @brief Returns the TOML spelling of a grading type, or `"unknown"`.
/// @param type Grading enum value.
/// @return Lowercase TOML name matching `parse_grading_type()`, or `"unknown"`.
[[nodiscard]] inline std::string_view to_string(GradingType type) noexcept {
    switch (type) {
    case GradingType::UNIFORM: return "uniform";
    case GradingType::GEOMETRIC: return "geometric";
    case GradingType::TANH_START: return "tanh_start";
    case GradingType::TANH_END: return "tanh_end";
    case GradingType::TANH_BOTH: return "tanh_both";
    case GradingType::TANH_SHIFTED_START: return "tanh_shifted_start";
    case GradingType::TANH_SHIFTED_END: return "tanh_shifted_end";
    case GradingType::SINH_START: return "sinh_start";
    case GradingType::SINH_END: return "sinh_end";
    case GradingType::COSINE: return "cosine";
    }
    return "unknown";
}

/// @brief Parses a TOML grading name; unknown spellings terminate the MPI job.
/// @param str Case-sensitive grading name.
/// @return Matching `GradingType` enumerator.
[[nodiscard]] inline GradingType parse_grading_type(std::string_view str) noexcept {
    if (str == "uniform") return GradingType::UNIFORM;
    if (str == "geometric") return GradingType::GEOMETRIC;
    if (str == "tanh_start") return GradingType::TANH_START;
    if (str == "tanh_end") return GradingType::TANH_END;
    if (str == "tanh_both") return GradingType::TANH_BOTH;
    if (str == "tanh_shifted_start") return GradingType::TANH_SHIFTED_START;
    if (str == "tanh_shifted_end") return GradingType::TANH_SHIFTED_END;
    if (str == "sinh_start") return GradingType::SINH_START;
    if (str == "sinh_end") return GradingType::SINH_END;
    if (str == "cosine") return GradingType::COSINE;
    mpi::fatal("Unknown grading type (expected uniform, geometric, tanh_start, tanh_end, tanh_both, "
               "tanh_shifted_start, tanh_shifted_end, sinh_start, sinh_end or cosine)");
}

/// @brief Selects the parametric curve geometry used along one macro edge.
enum class CurveType : std::uint8_t {
    LINE = 0,     ///< Straight segment connecting the two macro vertices.
    ARC = 1,      ///< Circular arc defined by an interior point or center (plus optional normal).
    POLYLINE = 2, ///< Arc-length parameterized piecewise-linear curve through interior points.
    SPLINE = 3    ///< Arc-length parameterized natural cubic spline through interior points.
};

/// @brief Returns the TOML spelling of a curve type, or `"unknown"`.
/// @param type Curve enum value.
/// @return Lowercase TOML name matching `parse_curve_type()`, or `"unknown"`.
[[nodiscard]] inline std::string_view to_string(CurveType type) noexcept {
    switch (type) {
    case CurveType::LINE: return "line";
    case CurveType::ARC: return "arc";
    case CurveType::POLYLINE: return "polyline";
    case CurveType::SPLINE: return "spline";
    }
    return "unknown";
}

/// @brief Parses a TOML edge curve type name; unknown spellings terminate the MPI job.
/// @param str Case-sensitive curve type name.
/// @return Matching `CurveType` enumerator.
[[nodiscard]] inline CurveType parse_curve_type(std::string_view str) noexcept {
    if (str == "line") return CurveType::LINE;
    if (str == "arc") return CurveType::ARC;
    if (str == "polyline") return CurveType::POLYLINE;
    if (str == "spline") return CurveType::SPLINE;
    mpi::fatal("Unknown edge curve type (expected line, arc, polyline or spline)");
}

/// @brief Selects the surface representation used for a macro face interior.
enum class SurfaceType : std::uint8_t {
    COONS = 0,    ///< 2D Gordon-Hall transfinite Coons patch interpolated from the four edge curves.
    SPHERE = 1,   ///< Radial projection of the Coons patch onto a sphere.
    CYLINDER = 2, ///< Radial projection of the Coons patch onto an infinite circular cylinder.
    CONE = 3,     ///< Radial projection of the Coons patch onto a linear conical frustum.
    REVOLVED = 4  ///< Exact surface of revolution generated by rotating a meridian edge curve.
};

/// @brief Returns the TOML spelling of a surface type, or `"unknown"`.
/// @param type Surface enum value.
/// @return Lowercase TOML name matching `parse_surface_type()`, or `"unknown"`.
[[nodiscard]] inline std::string_view to_string(SurfaceType type) noexcept {
    switch (type) {
    case SurfaceType::COONS: return "coons";
    case SurfaceType::SPHERE: return "sphere";
    case SurfaceType::CYLINDER: return "cylinder";
    case SurfaceType::CONE: return "cone";
    case SurfaceType::REVOLVED: return "revolved";
    }
    return "unknown";
}

/// @brief Parses a TOML face surface type name; unknown spellings terminate the MPI job.
/// @param str Case-sensitive surface type name.
/// @return Matching `SurfaceType` enumerator.
[[nodiscard]] inline SurfaceType parse_surface_type(std::string_view str) noexcept {
    if (str == "coons") return SurfaceType::COONS;
    if (str == "sphere") return SurfaceType::SPHERE;
    if (str == "cylinder") return SurfaceType::CYLINDER;
    if (str == "cone") return SurfaceType::CONE;
    if (str == "revolved") return SurfaceType::REVOLVED;
    mpi::fatal("Unknown face surface type (expected coons, sphere, cylinder, cone or revolved)");
}

/// @brief Attaches a curved geometry definition to a directed macro edge `(vertices[0] -> vertices[1])`.
/// @details Unlisted edges default to straight line segments. Reversing `vertices` reverses the curve parameter.
struct EdgeCurve {
    std::array<std::size_t, 2> vertices{}; ///< Shared macro vertex IDs `{start, end}`.
    CurveType type{CurveType::LINE};       ///< Curve representation along the edge.
    std::optional<Vec3> point;             ///< Intermediate point on the arc (`ARC` 3-point form).
    std::optional<Vec3> center;            ///< Circle center (`ARC` center form).
    std::optional<Vec3> normal;            ///< Optional axis normal for CCW arc sweep (`ARC` center form).
    std::vector<Vec3> points;              ///< Ordered interior control points (`POLYLINE` and `SPLINE`).
};

/// @brief Assigns an analytic or revolved surface to one macro face.
/// @details `vertices` follows perimeter order; for `REVOLVED`, `vertices[0] -> vertices[1]` is the meridian
/// edge and `vertices[0] -> vertices[3]` follows the positive sweep direction by `sweep_angle` radians.
struct FaceSurface {
    std::array<std::size_t, 4> vertices{}; ///< Shared macro vertex IDs in `(0,0), (1,0), (1,1), (0,1)` order.
    SurfaceType type{SurfaceType::COONS};  ///< Surface evaluation or projection rule.
    Vec3 origin{};                         ///< Sphere center, cylinder point, cone start `p0`, or revolve origin.
    Vec3 end_point{};                      ///< Cone end center `p1` (`CONE` only).
    Vec3 axis{};                           ///< Axis direction vector (`CYLINDER` and `REVOLVED`).
    double radius{0.0};                    ///< Sphere/cylinder radius, or cone radius at `origin`.
    double end_radius{0.0};                ///< Cone radius at `end_point` (`CONE` only).
    double sweep_angle{0.0};               ///< Signed rotation angle in radians (`REVOLVED` only).
};

/// @brief Defines one structured HEXA_8 macro block and its axis distributions.
struct MacroBlock {
    std::string name;                                    ///< Diagnostic block name.
    std::array<std::size_t, 8> vertices{};               ///< Macro vertex IDs in CGNS `HEXA_8` order.
    std::array<std::size_t, 3> cells{};                  ///< Cell counts `{N_xi, N_eta, N_zeta}`.
    std::array<GradingType, 3> grading_type{};           ///< Distribution type along `{xi, eta, zeta}`.
    std::array<double, 3> grading{1.0, 1.0, 1.0};        ///< Strength, ratio, or cosine blend per axis.
    std::array<double, 3> grading_shift{1.0, 1.0, 1.0};  ///< Inflection shift for shifted-tanh grading.
};

/// @brief Selects one macro face by four shared vertex IDs in perimeter order.
/// @details Either winding direction is accepted; the writer emits outward-oriented `QUAD_4` elements.
struct MacroFace {
    std::array<std::size_t, 4> vertices{}; ///< Shared macro vertex IDs around the quad perimeter.
};

/// @brief Groups complete outer macro faces under one CGNS boundary patch name.
struct BoundaryPatch {
    std::string name;             ///< Unique CGNS section and `BC_t` name (1-32 bytes).
    std::vector<MacroFace> faces; ///< Outer macro faces assigned to this patch.
};

/// @brief Stores physical macro geometry, optional curved entities, blocks, and boundary patches.
struct GeneratorConfig {
    std::string name{"Mesh"};            ///< Diagnostic mesh name.
    double scale{1.0};                   ///< Input scale applied during TOML decoding; kept as metadata.
    std::vector<Vec3> vertices;          ///< Physical coordinates indexed from 0.
    std::vector<MacroBlock> blocks;      ///< Structured `HEXA_8` macro blocks.
    std::vector<EdgeCurve> edges;        ///< Optional curved macro-edge definitions.
    std::vector<FaceSurface> faces;      ///< Optional non-Coons macro-face surface definitions.
    std::vector<BoundaryPatch> boundaries; ///< Explicit boundary patches; unlisted outer faces are auto-grouped.
};

/// @brief Reads a TOML configuration on rank 0, broadcasts its text, and decodes it on every rank.
/// @param path Input TOML file path (opened only on rank 0).
/// @param comm Live MPI communicator spanning all participating ranks.
/// @return Identical physical `GeneratorConfig` on every rank.
/// @details Blocking and collective. Expands `[extrude]`, `[revolve]`, and `[[primitives]]` into standard
/// 3D macro blocks, edges, faces, and boundaries before validation.
[[nodiscard]] GeneratorConfig parse_generator_config(const std::string &path, mpi::CommView comm) noexcept;

/// @brief Validates physical geometry, curves, surfaces, block maps, grading, and patch names locally.
/// @param config Physical configuration to validate (no scaling is applied here).
/// @details Does not communicate. Terminates the MPI job via `mpi::fatal()` on any contract violation.
void validate_generator_config(const GeneratorConfig &config) noexcept;

} // namespace krona::mesh::generation
