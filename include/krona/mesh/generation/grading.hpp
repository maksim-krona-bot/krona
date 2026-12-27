#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include <krona/mesh/generation/config.hpp>

namespace krona::mesh::generation {

/// @brief Computes monotone node positions on the unit interval.
class Grading {
public:
    /// @brief Returns num_cells + 1 normalized node positions, including both endpoints.
    // Node indices: 0 .. num_cells; endpoints: 0.0 and 1.0. 
    // Geometric parameter: last-cell width / first-cell width.
    // Tanh parameter: positive clustering strength.
    // Sinh parameter: positive clustering strength.
    // Cosine parameter: blend in (0, 1]; 0 would be uniform, 1 is pure cosine (both ends).
    // Shifted tanh: parameter = strength, shift = position of the tanh inflection point
    // in normalized coordinates. shift = 1 reproduces TANH_START exactly.
    // TANH_SHIFTED_END is the mirror image of TANH_SHIFTED_START.
    [[nodiscard]] static std::vector<double> compute_distribution(std::size_t num_cells, GradingType type, double parameter,
                                                                  double shift = 1.0) noexcept {

        return mpi::guarded([&] {
            mpi::require(num_cells > 0 && num_cells < std::vector<double>{}.max_size(),
                         "Grading requires a positive, representable cell count");
            mpi::require(std::isfinite(parameter), "Grading parameter must be finite");
            mpi::require(type == GradingType::UNIFORM || parameter > 0,
                         "Nonuniform grading parameter must be positive");
            mpi::require(std::isfinite(shift), "Grading shift must be finite");
            mpi::require(type != GradingType::COSINE || parameter <= 1,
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
            if (num_cells == 1) return dist;

            const double n = static_cast<double>(num_cells);
            const double a = type == GradingType::GEOMETRIC ? std::log(parameter) / (n - 1) : 0;
            const double t = std::tanh(parameter);
            const double pi = std::acos(-1.0);

            // Shifted tanh on [0, 1], clustered at the start for shift >= 1.
            const auto shifted = [parameter, shift](double x) {
                const double begin = std::tanh(-parameter * shift);
                const double end = std::tanh(parameter * (1 - shift));
                return (std::tanh(parameter * (x - shift)) - begin) / (end - begin);
            };

            for (std::size_t i = 1; i < num_cells; ++i) {
                const double index = static_cast<double>(i);
                const double s = index / n;
                double value = s;
                switch (type) {
                case GradingType::UNIFORM:
                    break;
                case GradingType::GEOMETRIC:
                    if (a > 0) {
                        // Rescale by exp(-N*a); no overflowing powers of the ratio.
                        value = std::exp((index - n) * a) * std::expm1(-index * a) / std::expm1(-n * a);
                    } else if (a < 0) {
                        value = std::expm1(index * a) / std::expm1(n * a);
                    }
                    break;
                case GradingType::TANH_START:
                    if (parameter > 1e-8)
                        value = 1 - std::tanh(parameter * (1 - s)) / t;
                    break;
                case GradingType::TANH_END:
                    if (parameter > 1e-8)
                        value = std::tanh(parameter * s) / t;
                    break;
                case GradingType::TANH_BOTH:
                    if (parameter > 1e-8)
                        value = 0.5 * (1 + std::tanh(parameter * (2 * s - 1)) / t);
                    break;
                case GradingType::TANH_SHIFTED_START:
                    if (parameter > 1e-8)
                        value = shifted(s);
                    break;
                case GradingType::TANH_SHIFTED_END:
                    if (parameter > 1e-8)
                        value = 1 - shifted(1 - s);
                    break;
                case GradingType::SINH_START:
                    if (parameter > 1e-8)
                        value = std::sinh(parameter * s) / std::sinh(parameter);
                    break;
                case GradingType::SINH_END:
                    if (parameter > 1e-8)
                        value = 1 - std::sinh(parameter * (1 - s)) / std::sinh(parameter);
                    break;
                case GradingType::COSINE:
                    value = (1 - parameter) * s + parameter * 0.5 * (1 - std::cos(pi * s));
                    break;
                }
                dist[i] = value;
            }
            // Reject distributions whose cells collapse after floating-point rounding.
            for (std::size_t i = 1; i < dist.size(); ++i)
                mpi::require(std::isfinite(dist[i]) && dist[i] > dist[i - 1] && dist[i] <= 1,
                             "Grading collapses adjacent nodes in double precision; reduce its strength or "
                             "cell count");
            return dist;
        });
    }
};

} // namespace krona::mesh::generation