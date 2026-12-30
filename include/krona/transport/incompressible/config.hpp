#pragma once

#include <krona/config.hpp>
#include <krona/mpi/communicator.hpp>
#include <krona/mesh/host/aux_geometry.hpp>
#include <krona/transport/incompressible/compatibility_options.hpp>
#include <krona/transport/scalar/config.hpp>
#include <krona/transport/scalar/diffusion/types.hpp>

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace krona::transport::incompressible {

/// @brief Uniform initial fields or a field snapshot for the application.
struct InitialOptions {
    StorageReal pressure = 0;                                   ///< Uniform starting pressure, which may be gauge pressure.
    std::array<StorageReal, 3> velocity{};                      ///< Uniform starting Cartesian velocity.
    StorageReal temperature = 300;                              ///< Uniform absolute temperature in thermal runs.
    StorageReal nu_tilde = 0;                                   ///< Signed SA working variable in m^2/s.
    std::filesystem::path snapshot;                             ///< HDF5 field snapshot path, mutually exclusive with uniform fields.
};

/// @brief Requested preconditioning side for one linear system.
enum class PreconditioningSide {
    Automatic,                                                  ///< Use the backend default.
    Left,                                                       ///< Apply the preconditioner on the left.
    Right                                                       ///< Apply the preconditioner on the right.
};

/// @brief Host settings shared by the momentum and pressure-correction systems.
struct LinearOptions {
    std::string method;                                         ///< Krylov solver name.
    std::string preconditioner;                                 ///< Preconditioner name.
    std::optional<double> relative_tolerance{};                 ///< Omit to use the solver precision default.
    double absolute_tolerance = 0;                              ///< Absolute residual tolerance.
    int maximum_iterations = 500;                               ///< Iteration limit per linear solve.
    int restart_length = 50;                                    ///< Krylov subspace size for restarted methods.
    bool verify_residual = false;                               ///< Recompute the residual after the solve.
    PreconditioningSide side = PreconditioningSide::Automatic;  ///< Side requested from the backend.
    scalar::TrilinosLinearOptions trilinos{};                   ///< Optional Trilinos overrides.
};

/// @brief Constant-property energy equation driven by the corrected SIMPLE mass flux.
struct ThermalConfiguration {
    ComputeReal heat_capacity = 1;                  ///< Specific heat in J/(kg K).
    ComputeReal conductivity = 1;                   ///< Thermal conductivity in W/(m K).
    ComputeReal source = 0;                         ///< Volumetric heat addition in W/m^3.
    scalar::ReconstructionOptions reconstruction;   ///< Temperature convection scheme.
    scalar::IterationOptions outer;                 ///< Deferred correction updates.
    LinearOptions linear{"FGMRES", "RELAXATION"};   ///< Temperature linear system.
    int field_tag = 101;                            ///< Temperature halo tag.
    int gradient_tag = 102;                         ///< Temperature derivative halo tag.
};

/// @brief Controls for the SA-neg equation and its incoming fluid.
struct TurbulenceConfiguration {
    mesh::host::WallDistanceMethod wall_distance 
            = mesh::host::WallDistanceMethod::Geometric;                        ///< Distance to no-slip walls.
    std::optional<ComputeReal> inlet;                                           ///< Working variable at velocity inlets.
    std::optional<ComputeReal> backflow;                                        ///< Working variable on incoming pressure outlet faces.
    scalar::ReconstructionOptions reconstruction;                               ///< Convection scheme for nu_tilde.
    scalar::IterationOptions outer;                                             ///< One relaxed update per SIMPLE iteration.
    LinearOptions linear{"FGMRES", "RELAXATION"};       ///< Linear system for the increment.
    AccumulationReal relative_tolerance = static_cast<AccumulationReal>(1e-6);  ///< Fraction of the largest residual.
    AccumulationReal absolute_tolerance = 0;                                    ///< Absolute residual target.
    int field_tag = 111;                                                        ///< Working variable halo tag.
    int gradient_tag = 112;                                                     ///< Derivative halo tag.
};

/// @brief Host configuration of a constant-density flow from the `[flow]` table.
/// @details The application owns the initial fields, physical data providers and output schedule.
struct Configuration {
    std::optional<TurbulenceConfiguration> turbulence;          ///< Present for SA-neg runs.
    std::optional<ThermalConfiguration> thermal;                ///< Present when [flow.thermal] is configured.
    InitialOptions initial;                                     ///< Uniform initial fields or an HDF5 snapshot.
    ComputeReal dynamic_viscosity = static_cast<ComputeReal>(1e-3); ///< Uniform dynamic viscosity.
    std::array<ComputeReal, 3> body_force{};                    ///< Uniform force per unit volume.
    int steps = 1;                                              ///< Number of physical steps for a transient run.
    scalar::OutputOptions output;                               ///< Snapshot directory and interval.

    double density = 1.0;                                       ///< Constant positive fluid density `rho`.
    bool convection = true;                                     ///< Assemble the momentum convection operator.
    bool transpose_viscous = false;                             ///< Add explicit `div(tau - mu * grad(u))` for variable viscosity.
    double bulk_viscosity = 0.0;                                ///< Bulk viscosity `zeta >= 0` used only when `transpose_viscous` is enabled.
    bool nonorthogonal_correction = false;                      ///< Apply explicit nonorthogonal diffusion corrections to momentum and `p'`.
    int nonorthogonal_correctors = 0;                           ///< Extra Poisson RHS corrector passes when `nonorthogonal_correction` is enabled.
    scalar::diffusion::DiffusionOptions diffusion_geometry;     ///< Distance and orthogonality checks for diffusion stencils.
    numerics::gradient::Options gradient;                       ///< Cell gradient scheme shared by pressure and velocity derivatives.
    scalar::ReconstructionOptions reconstruction;               ///< Face reconstruction and limiter settings for momentum convection.
    scalar::FaceQuadrature convection_quadrature =
        scalar::FaceQuadrature::Centroid;                       ///< Integration rule for momentum convection (`Centroid` only).
    scalar::TimeScheme time_scheme = scalar::TimeScheme::Steady; ///< `Steady`, `BackwardEuler`, or `Bdf2` time discretization.
    double time_step = 0.01;                                    ///< Fixed physical step size for transient runs.

    double velocity_relaxation = 0.7;                           ///< Implicit Patankar under-relaxation factor `alpha_u` in `(0, 1]`.
    double pressure_relaxation = 0.3;                           ///< Pressure update under-relaxation factor `alpha_p` in `(0, 1]`.
    int max_iterations = 200;                                   ///< Maximum SIMPLE outer iterations per steady solve or transient step.
    double momentum_tolerance = 1.0e-8;                         ///< Relative stopping target for the total momentum delta-form residual.
    double continuity_tolerance = 1.0e-8;                       ///< Relative stopping target for the pre-correction continuity residual.
    double absolute_tolerance = 0.0;                            ///< Absolute residual floor combined via `max(abs_tol, rel_tol * ref)`.
    bool transient_rhie_chow_lag = true;                        ///< Include Choi/Majumdar transient history lag terms in Rhie-Chow fluxes.
    bool extrapolate_inlet_pressure = true;                     ///< Extrapolate inlet pressure with the default projection.
    CompatibilityOptions compatibility;                         ///< Pure-Neumann pressure compatibility checks.
    LinearOptions momentum_linear{"FGMRES", "RELAXATION"};      ///< Shared velocity matrix.
    LinearOptions pressure_linear{"CG", "AMG"};                 ///< Pressure-correction matrix.

    int velocity_tag = 91;                                      ///< MPI tag for exchanging `(u_x, u_y, u_z)`.
    int pressure_tag = 92;                                      ///< MPI tag for exchanging static pressure `p`.
    int pressure_correction_tag = 93;                           ///< MPI tag for exchanging pressure correction `p'`.
    int diffusivity_tag = 94;                                   ///< MPI tag for exchanging momentum coefficient ratio `d_P`.
    int pressure_gradient_tag = 95;                             ///< MPI tag for exchanging cell pressure gradient `grad(p)`.
    int pressure_correction_gradient_tag = 96;                  ///< MPI tag for exchanging `grad(p')` across nonorthogonal passes.
    int velocity_derivative_tag = 97;                           ///< MPI tag for exchanging `grad(u)`, quadratic fits, and limiters.
    int pressure_pin_tag = 98;                                  ///< MPI tag for building the pure-Neumann pressure pin mask.
};

/// @brief Parses and validates the [flow] table locally.
/// @param text Complete TOML input containing [flow].
/// @return SIMPLE configuration selected by [flow].
[[nodiscard]] Configuration parse_config(std::string_view text);

/// @brief Reads the TOML file on rank zero and parses the broadcast text on every rank.
/// @param file TOML file path read by rank zero of comm.
/// @param comm Communicator shared by all callers.
/// @return SIMPLE configuration selected by [flow] on every rank.
[[nodiscard]] Configuration read_config(const std::filesystem::path& file, mpi::CommView comm);

} // namespace krona::transport::incompressible
