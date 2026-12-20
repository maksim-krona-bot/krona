#pragma once

#include <krona/mpi/error.hpp>
#include <krona/numerics/reconstruction/geometry.hpp>
#include <krona/numerics/reconstruction/quadratic/host/detail/least_squares.hpp>
#include <krona/numerics/reconstruction/quadratic/stencil.hpp>

#include <algorithm>
#include <limits>
#include <span>
#include <vector>

namespace krona::numerics::reconstruction {

/// @brief Volume centroid and six independent second moments of one cell.
/// @details second is the volume average of r*r^T, using displacement r from centroid.
/// Local array indices may refer to owned or imported cells in the same index space as the values.
struct CellVolumeMoments {
    Vector<double> centroid{};        ///< Volume centroid of the cell.
    SymmetricTensor<double> second{}; ///< Volume-averaged central second moments r*r^T.
};

/// @brief Face-neighbour rows for a prefix of the supplied cell indices.
/// @details The prefix covers all owned cells and may include imported cells.
/// Cells beyond the prefix can be samples. The search stops at those cells.
/// Physical boundary faces have no entry.
struct CellAdjacency {
    std::span<const std::size_t> offsets;   ///< CSR row offsets indexed by cell ID.
    std::span<const LocalIndex> neighbours; ///< Adjacent cell indices across interior faces.
};

/// @brief Limits the geometry search and controls the numerical rank test.
struct QuadraticStencilOptions {
    std::size_t max_rings = 3;               ///< Maximum number of complete face-neighbour layers to try.
    double relative_rank_tolerance = 1e-10;  ///< QR pivot threshold after rescaling the local coordinates.
};

namespace detail {

/// @brief Fits cell-average differences against the linear and mean-free quadratic basis.
/// @tparam Cells Indexed geometry provider returning CellVolumeMoments.
/// @param geometry Cell geometry for base and sample cells.
/// @param base Moments of the owned cell being fitted.
/// @param samples Local cell indices used as fitting samples.
/// @param width Number of fitted basis terms (3 for linear, 9 for quadratic).
/// @param tolerance Relative QR pivot threshold.
/// @param rows Reusable workspace for scaled basis rows.
/// @param weights Reusable output buffer receiving fitting weights on success.
/// @details Reuses the row and weight buffers across attempts. A failed fit leaves weights empty.
template <class Cells>
inline void stencil_weights(const Cells& geometry, const CellVolumeMoments& base,
                            std::span<const LocalIndex> samples, std::size_t width, double tolerance,
                            std::vector<PolynomialRow>& rows, std::vector<PolynomialRow>& weights) {
    weights.clear();
    if (samples.size() < width)
        return;

    // One common length scale puts gradients and Hessians in comparable units in the QR solve.
    double scale = 0;
    for (const auto sample : samples)
        scale = std::max(scale, (geometry[static_cast<std::size_t>(sample)].centroid - base.centroid).norm());
    if (!std::isfinite(scale) || scale <= 0)
        return;

    rows.resize(samples.size());
    for (std::size_t slot = 0; slot < samples.size(); ++slot) {
        const auto& neighbour = geometry[static_cast<std::size_t>(samples[slot])];
        const auto d = (neighbour.centroid - base.centroid) / scale;
        auto& row = rows[slot];
        row = {d.x, d.y, d.z};
        if (width == 9) {
            // Translate the sample's central moments to the base cell, then subtract the
            // base moments so the reconstructed polynomial keeps the base-cell average.
            const auto moment = (neighbour.second - base.second) / scale / scale;
            row[3] = 0.5 * (d.x * d.x + moment.xx);
            row[4] = 0.5 * (d.y * d.y + moment.yy);
            row[5] = 0.5 * (d.z * d.z + moment.zz);
            row[6] = d.x * d.y + moment.xy;
            row[7] = d.x * d.z + moment.xz;
            row[8] = d.y * d.z + moment.yz;
        }
    }

    if (!fit_weights(rows, width, tolerance, weights)) {
        weights.clear();
        return;
    }
    for (auto& weight : weights) {
        // Undo the coordinate scaling once in setup. Kernels use physical derivatives directly.
        for (std::size_t j = 0; j < width; ++j) {
            weight[j] /= scale;
            if (j >= 3)
                weight[j] /= scale;
            if (!std::isfinite(weight[j])) {
                weights.clear();
                return;
            }
        }
    }
}

} // namespace detail

/// @brief Builds least-squares weights for a mean-preserving polynomial in each owned cell.
/// @tparam Cells Indexed geometry provider with size() and operator[] yielding CellVolumeMoments.
/// @param geometry Indexed cell geometry with size() and operator[] yielding CellVolumeMoments
/// in the same order as the input values.
/// @param adjacency Face-neighbour rows covering the owned prefix and any imported cells to traverse.
/// Every neighbour index refers to a cell in geometry.
/// @param owned Number of leading cells for which to prepare coefficients.
/// @param options Maximum face-neighbour rings and relative QR rank tolerance.
/// @return Host QuadraticStencil containing CSR sample indices, weights and chosen degree per owned cell.
/// @details Tries successive rings in the supplied graph until a quadratic fit has full rank. If the search
/// is exhausted, tries a linear fit and finally uses the base average. Boundary cells can use
/// one-sided sets of real cells. All returned order decisions are available in degree.
template <class Cells>
[[nodiscard]] inline QuadraticStencil build_quadratic_stencil(
            const Cells& geometry, CellAdjacency adjacency, std::size_t owned,
            QuadraticStencilOptions options = {}) {
    const auto cells = geometry.size();
    mpi::require(owned <= cells && (cells == 0 || cells - 1 <=
                 static_cast<std::size_t>(std::numeric_limits<LocalIndex>::max())),
                 "Polynomial stencil: invalid cell counts");
    mpi::require(std::isfinite(options.relative_rank_tolerance) &&
                 options.relative_rank_tolerance > 0 && options.relative_rank_tolerance < 1,
                 "Polynomial stencil: invalid QR tolerance");
    mpi::require(!adjacency.offsets.empty(), "Polynomial stencil: missing adjacency offsets");
    const auto row_count = adjacency.offsets.size() - 1;
    mpi::require(owned <= row_count && row_count <= cells, "Polynomial stencil: invalid adjacency row count");
    mpi::require_csr<decltype(adjacency.offsets), decltype(adjacency.neighbours), true>(
                     adjacency.offsets, adjacency.neighbours, row_count, "Polynomial stencil: invalid adjacency CSR");
    for (const auto sample : adjacency.neighbours)
        mpi::require(static_cast<std::size_t>(sample) < cells, "Polynomial stencil: invalid adjacent cell index");
    for (std::size_t i = 0; i < cells; ++i) {
        const auto cell = geometry[i];
        const auto m = cell.second;
        mpi::require(math::isfinite(cell.centroid) && std::isfinite(m.xx) && std::isfinite(m.yy) &&
                     std::isfinite(m.zz) && std::isfinite(m.xy) && std::isfinite(m.xz) && std::isfinite(m.yz),
                     "Polynomial stencil: nonfinite cell geometry");
    }

    QuadraticStencil result;
    result.offsets.reserve(owned + 1);
    result.degree.reserve(owned);
    std::vector<std::size_t> visited(cells, std::numeric_limits<std::size_t>::max());
    std::vector<LocalIndex> queue;
    std::vector<detail::PolynomialRow> rows, weights;
    for (std::size_t cell = 0; cell < owned; ++cell) {
        const auto& base = geometry[cell];
        queue.clear();
        queue.push_back(static_cast<LocalIndex>(cell));
        visited[cell] = cell;
        std::size_t start = 0;
        weights.clear();
        auto degree = PolynomialDegree::Quadratic;

        for (std::size_t ring = 0; ring < options.max_rings && start < queue.size(); ++ring) {
            const auto end = queue.size();
            for (; start < end; ++start) {
                const auto source = static_cast<std::size_t>(queue[start]);

                // Keep samples without neighbour rows in the fit and end the search there.
                if (source >= row_count) continue;

                for (std::size_t j = adjacency.offsets[source]; j < adjacency.offsets[source + 1]; ++j) {
                    const auto neighbour = adjacency.neighbours[j];
                    const std::size_t local = static_cast<std::size_t>(neighbour);
                    if (visited[local] != cell) {
                        visited[local] = cell;
                        queue.push_back(neighbour);
                    }
                }
            }
            if (queue.size() == end)
                break;
            detail::stencil_weights(geometry, base, std::span(queue).subspan(1),
                                    9, options.relative_rank_tolerance, rows, weights);
            if (!weights.empty())
                break;
        }
        if (weights.empty()) {
            detail::stencil_weights(geometry, base, std::span(queue).subspan(1),
                                    3, options.relative_rank_tolerance, rows, weights);
            degree = weights.empty() ? PolynomialDegree::Constant : PolynomialDegree::Linear;
        }

        for (std::size_t j = 0; j < weights.size(); ++j) {
            result.samples.push_back(queue[j + 1]);
            Kokkos::Array<double, 9> weight{};
            std::copy(weights[j].begin(), weights[j].end(), &weight[0]);
            result.weights.push_back(weight);
        }
        result.offsets.push_back(result.samples.size());
        result.degree.push_back(degree);
    }
    return result;
}

} // namespace krona::numerics::reconstruction
