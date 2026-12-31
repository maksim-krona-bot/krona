#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include <krona/mesh/generation/config.hpp>

namespace krona::mesh::generation {

/// @brief Computes strictly monotone normalized node distributions on `[0, 1]`.
class Grading {
public:
    /// @brief Evaluates `num_cells + 1` node coordinates along one block axis.
    /// @param num_cells Positive number of cells along the axis.
    /// @param type Distribution formula to apply.
    /// @param parameter Distribution parameter: ignored for `UNIFORM`; `last / first` ratio for `GEOMETRIC`;
    ///                  positive clustering strength for tanh/sinh types; blend factor in `(0, 1]` for `COSINE`.
    /// @param shift Normalized inflection-point coordinate used by `TANH_SHIFTED_START` (`s = shift`) and
    ///              `TANH_SHIFTED_END` (`s = 1 - shift`). `shift = 1.0` matches unshifted `TANH_START`/`TANH_END`.
    /// @return Vector of length `num_cells + 1` with exact endpoints `0.0` and `1.0` and strictly increasing entries.
    /// @details Terminates via `mpi::fatal()` if inputs are invalid or floating-point rounding collapses adjacent nodes.
    [[nodiscard]] static std::vector<double> compute_distribution(std::size_t num_cells, GradingType type,
                                                                  double parameter,
                                                                  double shift = 1.0) noexcept {
        return mpi::guarded([&] {
            mpi::require(num_cells > 0 && num_cells < std::vector<double>{}.max_size(),
                         "Grading requires a positive, representable cell count");
            mpi::require(std::isfinite(parameter), "Grading parameter must be finite");
            mpi::require(type == GradingType::UNIFORM || parameter > 0.0,
                         "Nonuniform grading parameter must be positive");
            mpi::require(std::isfinite(shift), "Grading shift must be finite");
            mpi::require(type != GradingType::COSINE || parameter <= 1.0,
                         "Cosine grading parameter must not exceed 1");
            switch (type) {
            case GradingType::UNIFORM:
            case GradingType::GEOMETRIC:
            case GradingType::TANH_START:
            case GradingType::TANH_END:
            case GradingType::TANH_BOTH:
            case GradingType::TANH_SHIFTED_START:
            case GradingType::TANH_SHIFTED_END:
            case GradingType::SINH_START:
            case GradingType::SINH_END:
            case GradingType::COSINE:
                break;
            default:
                mpi::fatal("Invalid grading type");
            }

            // Endpoints are exact; only interior node positions need evaluation.
            std::vector<double> dist(num_cells + 1, 0.0);
            dist[num_cells] = 1.0;
            if (num_cells == 1)
                return dist;

            const double n = static_cast<double>(num_cells);
            const double a = (type == GradingType::GEOMETRIC) ? std::log(parameter) / (n - 1.0) : 0.0;
            const double t = std::tanh(parameter);
            const double pi = std::acos(-1.0);
            const double shift_begin = std::tanh(-parameter * shift);
            const double shift_end = std::tanh(parameter * (1.0 - shift));
            const double shift_span = shift_end - shift_begin;
            if ((type == GradingType::TANH_SHIFTED_START || type == GradingType::TANH_SHIFTED_END) &&
                parameter > 1e-8) {
                mpi::require(std::isfinite(shift_span) && std::abs(shift_span) > 0.0,
                             "Shifted tanh grading collapses on [0, 1]; adjust strength or shift");
            }

            const auto shifted = [parameter, shift, shift_begin, shift_span](double x) {
                return (std::tanh(parameter * (x - shift)) - shift_begin) / shift_span;
            };

            for (std::size_t i = 1; i < num_cells; ++i) {
                const double index = static_cast<double>(i);
                const double s = index / n;
                double value = s;
                switch (type) {
                case GradingType::UNIFORM:
                    break;
                case GradingType::GEOMETRIC:
                    if (a > 0.0) {
                        // Rescale by exp(-N*a) so large ratios do not overflow pow().
                        value = std::exp((index - n) * a) * std::expm1(-index * a) / std::expm1(-n * a);
                    } else if (a < 0.0) {
                        value = std::expm1(index * a) / std::expm1(n * a);
                    }
                    break;
                case GradingType::TANH_START:
                    if (parameter > 1e-8)
                        value = 1.0 - std::tanh(parameter * (1.0 - s)) / t;
                    break;
                case GradingType::TANH_END:
                    if (parameter > 1e-8)
                        value = std::tanh(parameter * s) / t;
                    break;
                case GradingType::TANH_BOTH:
                    if (parameter > 1e-8)
                        value = 0.5 * (1.0 + std::tanh(parameter * (2.0 * s - 1.0)) / t);
                    break;
                case GradingType::TANH_SHIFTED_START:
                    if (parameter > 1e-8)
                        value = shifted(s);
                    break;
                case GradingType::TANH_SHIFTED_END:
                    if (parameter > 1e-8)
                        value = 1.0 - shifted(1.0 - s);
                    break;
                case GradingType::SINH_START:
                    if (parameter > 1e-8)
                        value = std::sinh(parameter * s) / std::sinh(parameter);
                    break;
                case GradingType::SINH_END:
                    if (parameter > 1e-8)
                        value = 1.0 - std::sinh(parameter * (1.0 - s)) / std::sinh(parameter);
                    break;
                case GradingType::COSINE:
                    value = (1.0 - parameter) * s + parameter * 0.5 * (1.0 - std::cos(pi * s));
                    break;
                }
                dist[i] = value;
            }

            // Reject distributions whose cells collapse after floating-point rounding.
            for (std::size_t i = 1; i < dist.size(); ++i)
                mpi::require(std::isfinite(dist[i]) && dist[i] > dist[i - 1] && dist[i] <= 1.0,
                             "Grading collapses adjacent nodes in double precision; reduce its strength or "
                             "cell count");
            return dist;
        });
    }
};

} // namespace krona::mesh::generation
