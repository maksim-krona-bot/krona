#pragma once

#include <krona/mesh/generation/config.hpp>
#include <krona/mesh/generation/vec3.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace krona::mesh::generation {

/// @brief Selects a built-in singularity-free O-grid 3D primitive topology.
enum class PrimitiveType : std::uint8_t {
    CYLINDER = 0,        ///< Solid cylinder or tapered frustum (5-block O-grid).
    ANNULUS = 1,         ///< Hollow cylinder / pipe, or circular cylinder inside a rectangular box (4 blocks).
    SPHERE = 2,          ///< Solid sphere (7-block O-grid: inner cube + 6 frustum shells).
    SPHERICAL_SHELL = 3  ///< Spherical shell, or sphere inside a rectangular box (6 blocks).
};

/// @brief Parameters for generating one built-in multi-block primitive geometry.
struct PrimitiveSpec {
    std::string name{"primitive"};                                    ///< Prefix for generated macro blocks.
    PrimitiveType type{PrimitiveType::CYLINDER};                      ///< Primitive topology to build.

    Vec3 origin{0.0, 0.0, 0.0};                                       ///< Start cap center (cyl/annulus) or sphere center.
    Vec3 axis{0.0, 0.0, 1.0};                                         ///< Axis direction (`CYLINDER`, `ANNULUS`).
    double length{1.0};                                               ///< Axial length (`CYLINDER`, `ANNULUS`).

    double radius{0.0};                                               ///< Uniform radius (`CYLINDER`, `SPHERE`).
    std::optional<double> radius_start;                               ///< Start radius for tapered `CYLINDER`.
    std::optional<double> radius_end;                                 ///< End radius for tapered `CYLINDER`.
    double inner_radius{0.0};                                         ///< Inner radius (`ANNULUS`, `SPHERICAL_SHELL`).
    std::optional<double> outer_radius;                               ///< Outer radius (`ANNULUS`, `SPHERICAL_SHELL`).
    std::optional<std::array<double, 2>> outer_rect;                  ///< Outer `{Lx, Ly}` box (`ANNULUS`).
    std::optional<std::array<double, 3>> outer_box;                   ///< Outer `{Lx, Ly, Lz}` box (`SPHERICAL_SHELL`).
    double core_fraction{0.5};                                        ///< Inner O-grid core fraction in `(0.1, 0.85)`.

    std::size_t cells_core{8};                                        ///< Core side / per-quadrant circumferential cells.
    std::size_t cells_radial{8};                                      ///< Radial layer cells across each O-grid shell.
    std::size_t cells_axial{8};                                       ///< Axial cells (`CYLINDER`, `ANNULUS`).

    GradingType radial_grading_type{GradingType::UNIFORM};            ///< Radial distribution toward outer boundary.
    double radial_grading{1.0};                                       ///< Radial grading parameter.
    double radial_grading_shift{1.0};                                 ///< Radial shifted-tanh inflection.
    GradingType axial_grading_type{GradingType::UNIFORM};             ///< Axial distribution (`CYLINDER`, `ANNULUS`).
    double axial_grading{1.0};                                        ///< Axial grading parameter.
    double axial_grading_shift{1.0};                                  ///< Axial shifted-tanh inflection.

    std::string start_patch{"start"};                                 ///< Start cap patch (`CYLINDER`, `ANNULUS`).
    std::string end_patch{"end"};                                     ///< End cap patch (`CYLINDER`, `ANNULUS`).
    std::string wall_patch{"wall"};                                   ///< Outer wall patch (`CYLINDER`, `SPHERE`).
    std::string inner_patch{"inner"};                                 ///< Inner wall patch (`ANNULUS`, `SPHERICAL_SHELL`).
    std::string outer_patch{"outer"};                                 ///< Outer wall patch (`ANNULUS`, `SPHERICAL_SHELL`).
};

/// @brief Appends one primitive's blocks, curves, surfaces, and boundary faces into `target`.
/// @param spec Validated primitive specification (physical coordinates, already scaled).
/// @param target Destination 3D `GeneratorConfig` receiving the emitted entities.
void append_primitive(const PrimitiveSpec &spec, GeneratorConfig &target);

/// @brief Builds a standalone 3D `GeneratorConfig` from one or more primitive specifications.
/// @param name Mesh diagnostic name.
/// @param scale Retained input scale metadata.
/// @param specs Nonempty list of physical primitive specifications.
/// @return Standard 3D `GeneratorConfig` ready for `validate_generator_config()` and `MacroTopology::build()`.
[[nodiscard]] GeneratorConfig build_primitives(const std::string &name, double scale,
                                               const std::vector<PrimitiveSpec> &specs);

} // namespace krona::mesh::generation
