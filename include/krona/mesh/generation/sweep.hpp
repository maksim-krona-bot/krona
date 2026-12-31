#pragma once

#include <krona/mesh/generation/config.hpp>
#include <krona/mesh/generation/vec3.hpp>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace krona::mesh::generation {

/// @brief Defines one 2D quad macro block to be swept into 3D `HEXA_8` block(s).
struct QuadBlock2D {
    std::string name;                                   ///< Diagnostic base name for generated 3D block(s).
    std::array<std::size_t, 4> vertices{};              ///< Macro vertex IDs in `(0,0), (1,0), (1,1), (0,1)` order.
    std::array<std::size_t, 2> cells{};                 ///< Cell counts along `{u, v}`.
    std::array<GradingType, 2> grading_type{};          ///< Distribution types along `{u, v}`.
    std::array<double, 2> grading{1.0, 1.0};            ///< Distribution parameters along `{u, v}`.
    std::array<double, 2> grading_shift{1.0, 1.0};      ///< Inflection shifts along `{u, v}`.
};

/// @brief Groups 2D macro boundary edges under one boundary patch name.
struct BoundaryPatch2D {
    std::string name;                                   ///< Unique CGNS patch name for the swept side faces.
    std::vector<std::array<std::size_t, 2>> edges;      ///< Directed or undirected 2D vertex pairs `{u, v}`.
};

/// @brief Holds a complete 2D multi-block cross-section ready for extrusion or revolution.
struct Profile2D {
    std::string name{"Mesh"};                           ///< Diagnostic mesh name.
    double scale{1.0};                                  ///< Input scale already applied to coordinates.
    std::vector<Vec3> vertices;                         ///< Physical 2D/3D profile coordinates indexed from 0.
    std::vector<QuadBlock2D> blocks;                    ///< Quad macro blocks forming the cross-section.
    std::vector<EdgeCurve> edges;                       ///< Optional curved edges in the profile plane.
    std::vector<BoundaryPatch2D> boundaries;            ///< Side boundary patches defined by profile edges.
};

/// @brief Configures linear 3D extrusion of a `Profile2D`.
struct ExtrudeOptions {
    Vec3 vector{0.0, 0.0, 1.0};                         ///< Physical extrusion displacement vector.
    std::size_t cells{1};                               ///< Positive cell count along the extrusion axis.
    GradingType grading_type{GradingType::UNIFORM};     ///< Distribution type along the extrusion axis.
    double grading{1.0};                                ///< Distribution parameter along the extrusion axis.
    double grading_shift{1.0};                          ///< Inflection shift along the extrusion axis.
    std::string start_patch{"front"};                   ///< Patch name for the start cap (empty leaves unassigned).
    std::string end_patch{"back"};                      ///< Patch name for the end cap (matches `start_patch` to merge).
};

/// @brief Configures axisymmetric revolution of a `Profile2D` around a 3D axis.
/// @details Angles larger than 90 degrees (including full 360-degree closed bodies) are automatically
/// split into circumferential sectors of at most 90 degrees with exact `ARC` edges and `REVOLVED` faces.
struct RevolveOptions {
    Vec3 origin{0.0, 0.0, 0.0};                         ///< Point lying on the rotation axis.
    Vec3 axis{1.0, 0.0, 0.0};                           ///< Nonzero axis direction vector.
    double angle_deg{360.0};                            ///< Signed sweep angle in `[-360, 360] \ {0}` degrees.
    std::size_t cells{16};                              ///< Total circumferential cell count across all sectors.
    GradingType grading_type{GradingType::UNIFORM};     ///< Sweep distribution (must be `UNIFORM` if split into sectors).
    double grading{1.0};                                ///< Distribution parameter (single-sector partial sweeps only).
    double grading_shift{1.0};                          ///< Inflection shift (single-sector partial sweeps only).
    std::string start_patch{"theta_min"};               ///< Start cap patch for partial sweeps (unused at 360 deg).
    std::string end_patch{"theta_max"};                 ///< End cap patch for partial sweeps (unused at 360 deg).
};

/// @brief Expands a 2D multi-block profile by linear extrusion into a standard 3D `GeneratorConfig`.
/// @param profile Valid physical 2D profile (quads must satisfy `(p1 - p0) x (p3 - p0) . vector > 0`).
/// @param options Extrusion displacement, subdivision, grading, and cap patch settings.
/// @return Standard 3D `GeneratorConfig` ready for `validate_generator_config()` and `MacroTopology::build()`.
[[nodiscard]] GeneratorConfig extrude_2d(const Profile2D &profile, const ExtrudeOptions &options);

/// @brief Expands a 2D multi-block profile by rotation around an axis into a standard 3D `GeneratorConfig`.
/// @param profile Valid physical 2D profile with all vertices strictly off the axis of revolution.
/// @param options Axis, signed angle, circumferential cell count, grading, and cap patch settings.
/// @return Standard 3D `GeneratorConfig` with exact `ARC` sweep edges and `REVOLVED` lateral faces.
[[nodiscard]] GeneratorConfig revolve_2d(const Profile2D &profile, const RevolveOptions &options);

} // namespace krona::mesh::generation
