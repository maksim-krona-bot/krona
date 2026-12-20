#pragma once

#include <krona/execution/utils.hpp>
#include <krona/numerics/reconstruction/quadratic/stencil.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <type_traits>

namespace krona::numerics::reconstruction {

/// @brief Borrowable kernel inputs of a fixed polynomial fit, in local cell order.
/// @tparam Space Memory space of the stored arrays.
/// @tparam WeightReal Storage precision of the precomputed fit weights.
template <class Space, class WeightReal = GeometryReal>
struct QuadraticStencilView {
    using memory_space = Space;
    Kokkos::View<const std::size_t*, Space> offsets;                ///< CSR row offsets indexed by owned cell ID.
    Kokkos::View<const LocalIndex*, Space> samples;                 ///< Local cell indices of weighted stencil samples.
    Kokkos::View<const Kokkos::Array<WeightReal, 9>*, Space> weights; ///< Nine fitting weights per stencil sample.
};

/// @brief Stores prepared sample indices and weights for use by the reconstruction kernels.
/// @tparam Exec Kokkos execution space used for uploads and coefficient fitting.
/// @tparam WeightReal Storage precision of the weights after upload. The host fit uses double.
/// @details Construct once per geometry and local cell ordering. Each upload completes before
/// construction returns, so the host stencil can be released afterwards.
template <class Exec, class WeightReal = GeometryReal>
class QuadraticPlan {
    static_assert(std::is_floating_point_v<WeightReal>);

    using Space = typename Exec::memory_space;
    using WeightRow = Kokkos::Array<WeightReal, 9>;
    Kokkos::View<std::size_t*, Space> offsets_; ///< Device CSR row offsets indexed by owned cell ID.
    Kokkos::View<LocalIndex*, Space> samples_;  ///< Device sample cell indices.
    Kokkos::View<WeightRow*, Space> weights_;   ///< Device fitting weights converted to WeightReal.
    std::size_t value_entries_ = 0;             ///< Minimum cell-average field length referenced by samples_.

    /// @brief Allocates a device view and fills an independent host mirror from input.
    /// @tparam View Destination Kokkos view type.
    /// @tparam Input Contiguous host sequence matching view's length.
    /// @tparam Convert Optional element conversion functor.
    /// @param view Output device view allocated with exec.
    /// @param input Source host sequence.
    /// @param exec Execution-space instance used for allocation.
    /// @param label Kokkos allocation label.
    /// @param convert Element converter applied while populating the mirror.
    /// @return Populated host mirror ready for deep_copy into view.
    template <class View, class Input, class Convert = std::identity>
    static auto setup(View& view, const Input& input, const Exec& exec, const char* label, Convert convert = {}) {
        view = View(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, std::string(label)), input.size());
        auto mirror = Kokkos::create_mirror(Kokkos::WithoutInitializing, view);
        for (std::size_t i = 0; i < input.size(); ++i)
            mirror(i) = convert(input[i]);
        return mirror;
    }

    /// @brief Converts one row of double fitting weights into WeightReal with overflow checks.
    /// @param weights Host row of nine double weights.
    /// @return Converted WeightRow.
    static WeightRow convert_weights(const Kokkos::Array<double, 9>& weights) {
        if constexpr (std::is_same_v<WeightReal, double>) {
            return weights;
        } else {
            WeightRow row{};
            for (std::size_t j = 0; j < row.size(); ++j) {
                mpi::require(std::abs(weights[j]) <= std::numeric_limits<WeightReal>::max(),
                             "Polynomial plan: weight is not representable in storage precision");
                row[j] = static_cast<WeightReal>(weights[j]);
            }
            return row;
        }
    }

public:
    /// @brief Validates and uploads weights from build_quadratic_stencil.
    /// @param stencil Host quadratic stencil built for the mesh.
    /// @param exec Execution-space instance used for allocations and upload copies.
    QuadraticPlan(const QuadraticStencil& stencil, const Exec& exec)
        : value_entries_(stencil.owned_cells()) {
        mpi::require_csr<decltype(stencil.offsets), decltype(stencil.samples), true>(
            stencil.offsets, stencil.samples, stencil.owned_cells(), "Polynomial plan: invalid stencil CSR");
        mpi::require(stencil.samples.size() == stencil.weights.size(),
                     "Polynomial plan: inconsistent stencil storage");
        for (const auto sample : stencil.samples) {
            mpi::require(sample >= 0, "Polynomial plan: negative sample index");
            const auto row = static_cast<std::size_t>(sample);
            mpi::require(row < std::numeric_limits<std::size_t>::max(), "Polynomial plan: sample index overflow");
            value_entries_ = std::max(value_entries_, row + 1);
        }

        const auto offsets = setup(offsets_, stencil.offsets, exec, "polynomial/offsets");
        const auto samples = setup(samples_, stencil.samples, exec, "polynomial/samples");
        const auto weights = setup(weights_, stencil.weights, exec, "polynomial/weights", convert_weights);
        execution::complete(exec, [&] {
            Kokkos::deep_copy(exec, offsets_, offsets);
            Kokkos::deep_copy(exec, samples_, samples);
            Kokkos::deep_copy(exec, weights_, weights);
        });
    }

    /// @brief Returns the number of owned cells covered by this plan.
    /// @return Number of CSR rows.
    std::size_t owned_cells() const { return offsets_.extent(0) - 1; }

    /// @brief Returns the minimum input cell-average extent referenced by this plan.
    /// @return One past the largest sample index (or owned_cells()).
    std::size_t required_value_entries() const { return value_entries_; }

    /// @brief Returns a non-owning device view of the uploaded stencil arrays.
    /// @return QuadraticStencilView borrowing this plan's allocations.
    QuadraticStencilView<Space, WeightReal> view() const { return {offsets_, samples_, weights_}; }
};

} // namespace krona::numerics::reconstruction
