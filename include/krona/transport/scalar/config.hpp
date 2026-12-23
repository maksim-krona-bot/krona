#pragma once

#include <krona/config.hpp>
#include <krona/numerics/gradient/types.hpp>
#include <krona/mpi/communicator.hpp>

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace krona::transport::scalar {

/// @brief Selects how convection reconstructs the scalar at a face.
enum class ReconstructionMethod { Upwind, Linear, MusclKappa, Tvd, Quadratic };

/// @brief Chooses the slope-ratio limiter for TVD reconstruction.
enum class RatioLimiter { Minmod, Superbee, MonotonizedCentral, VanLeer, VanAlbada, Koren };

/// @brief Chooses whether and how to bound high-order face values using nearby cell values.
enum class CellLimiter { None, BarthJespersen, Venkatakrishnan };

/// @brief Selects steady assembly or the implicit derivative for a transient run.
enum class TimeScheme { Steady, BackwardEuler, Bdf2 };

/// @brief Selects the integration rule for scalar convective fluxes.
enum class FaceQuadrature { Centroid, Gauss };

/// @brief Options for reconstructing face values from the cell field.
struct ReconstructionOptions {
    ReconstructionMethod method = ReconstructionMethod::Upwind; ///< Reconstruction used for convection.
    RatioLimiter tvd_limiter = RatioLimiter::VanLeer;           ///< Slope-ratio limiter used by TVD.
    double kappa = 1.0/3.0;                                     ///< Blend parameter for the MUSCL kappa scheme.
    bool skew_correction = true;                                ///< Enable skew correction for MUSCL kappa or TVD.
    CellLimiter cell_limiter = CellLimiter::None;               ///< Limiter applied to the high-order cell reconstruction.
    double regularization = 0;                                  ///< Venkatakrishnan epsilon, in the units of the scalar.
};

/// @brief Controls successive outer updates of the field.
struct IterationOptions {
    int iterations = 1;    ///< Number of outer updates.
    double relaxation = 1; ///< Fraction of the proposed update applied each time, in (0, 1].
};

/// @brief Controls where and when the application writes field snapshots.
struct OutputOptions {
    std::filesystem::path directory; ///< Destination for HDF5 snapshots.
    int every = 0;                   ///< Accepted transient steps between snapshots. Zero writes only the final field.
};

/// @brief Optional uniform initial value or field snapshot for the application.
struct InitialOptions {
    std::optional<double> value;    ///< Uniform initial value when no snapshot is given.
    std::filesystem::path snapshot; ///< HDF5 snapshot path; mutually exclusive with value.
};

/// @brief Optional Trilinos-specific overrides under `[scalars.<field>.linear_solver.trilinos]`.
/// @details Ignored by non-Trilinos backends such as AmgX. Unset fields keep backend defaults.
struct TrilinosLinearOptions {
    std::optional<std::string> orthogonalization; ///< Belos orthogonalization policy (e.g. `"ICGS"`, `"IMGS"`, `"DGKS"`).
    std::optional<std::string> relaxation_type;   ///< Ifpack2 `RELAXATION` method (e.g. `"Jacobi"`, `"Gauss-Seidel"`, `"Symmetric Gauss-Seidel"`).
    std::optional<int> relaxation_sweeps;         ///< Positive sweep count for Ifpack2 `RELAXATION`.
    std::optional<double> relaxation_damping;     ///< Positive damping factor for Ifpack2 `RELAXATION`.
    std::optional<int> rbiluk_level_of_fill;      ///< Nonnegative fill level for Ifpack2 `RBILUK` (directly or inside `SCHWARZ`).
    int preconditioner_update_every = 1;          ///< Number of matrix updates between numerical preconditioner refreshes (`>= 1`).
};

/// @brief Prescribed uniform advection velocity and impermeable boundaries.
struct VelocityOptions {
    std::array<double, 3> value{};                ///< Cartesian velocity components.
    std::vector<std::string> impermeable_patches; ///< Names of patches with zero convective mass flux.
};

/// @brief Settings passed to the application's linear solver.
struct LinearOptions {
    std::string method = "GMRES";              ///< Linear solver name.
    std::string preconditioner = "RELAXATION"; ///< Preconditioner name.
    double relative_tolerance = 1.e-8;         ///< Relative convergence tolerance.
    double absolute_tolerance = 0;             ///< Absolute convergence tolerance.
    int maximum_iterations = 500;              ///< Iteration limit for one solve.
    int restart_length = 50;                   ///< GMRES restart length.
    bool verify_residual = false;              ///< Request an explicit check of the final residual.
    TrilinosLinearOptions trilinos{};          ///< Optional Trilinos-specific settings (ignored by AmgX).
};

/// @brief Host settings for the scalar equation selected by [scalars.<field>].
struct Configuration {
    std::string field;                                  ///< Name of the scalar field being solved.
    InitialOptions initial;                             ///< Uniform starting value or snapshot path.
    VelocityOptions velocity;                           ///< Prescribed velocity and impermeable patch names.
    double density = 1;                                 ///< Uniform density used for cell masses and face mass fluxes.
    double diffusion = 0.01;                            ///< Coefficient Gamma in the diffusive flux.
    double source = 0;                                  ///< Configured source per unit cell volume.
    bool convection_enabled = true;                     ///< Include convection in the equation.
    bool diffusion_enabled = true;                      ///< Include diffusion in the equation.
    bool gradient_enabled = true;                       ///< True when numerics.gradient.method is not "none".
    numerics::gradient::Options gradient;               ///< Scheme and geometry options for cell gradients.
    ReconstructionOptions reconstruction;               ///< Convection face reconstruction and limiters.
    FaceQuadrature convection_quadrature = FaceQuadrature::Centroid; ///< Face integration rule for convection.
    bool nonorthogonal_correction = false;              ///< Add the explicit correction for nonorthogonal diffusion geometry.
    bool require_orthogonal = true;                     ///< Require sufficiently orthogonal diffusion geometry during setup.
    double orthogonality_tolerance = 1.e-6;             ///< Allowed nonorthogonality when require_orthogonal is set.
    TimeScheme time_scheme = TimeScheme::BackwardEuler; ///< Time derivative formula, or steady mode.
    double time_step = 0.01;                            ///< Step length for a transient run.
    int steps = 1;                                      ///< Number of requested transient steps.
    IterationOptions outer;                             ///< Outer iteration and relaxation settings.
    LinearOptions linear;                               ///< Linear solver and preconditioner settings.
    OutputOptions output;                               ///< Snapshot destination and frequency.

    /// @brief Reports whether the standalone gradient operator is needed.
    /// @return True for nonorthogonal diffusion correction or gradient-based convection reconstruction.
    [[nodiscard]] bool needs_gradients() const noexcept {
        return nonorthogonal_correction || (convection_enabled && reconstruction.method != ReconstructionMethod::Upwind &&
                                            reconstruction.method != ReconstructionMethod::Quadratic);
    }

    /// @brief Reports whether the scalar field needs physical-face slots.
    /// @return True when gradients or a convective cell limiter are active.
    [[nodiscard]] bool needs_boundary_samples() const noexcept {
        return needs_gradients() || (convection_enabled && reconstruction.cell_limiter != CellLimiter::None);
    }
};

/// @brief Parses only the selected scalar table from TOML text.
/// @param text Complete TOML input containing `[scalars.<field>]`.
/// @param field Name of the scalar table to decode.
/// @return Validated configuration for the selected scalar.
/// @details Other scalars and application tables in `text` are ignored.
[[nodiscard]] Configuration parse_config(std::string_view text, std::string_view field);

/// @brief Reads a TOML file on rank zero and parses the broadcast text on every rank.
/// @param file TOML file path read on rank zero of `comm`.
/// @param field Name of the scalar table to decode.
/// @param comm Communicator shared by all callers.
/// @return Validated configuration for the selected scalar on every rank.
[[nodiscard]] Configuration read_config(const std::filesystem::path& file, std::string_view field, mpi::CommView comm);

} // namespace krona::transport::scalar