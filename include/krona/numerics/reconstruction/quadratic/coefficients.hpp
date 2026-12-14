#pragma once

#include <krona/fields/field_storage.hpp>
#include <krona/numerics/reconstruction/detail/validation.hpp>
#include <krona/numerics/reconstruction/limiter_types.hpp>
#include <krona/numerics/reconstruction/quadratic/plan.hpp>
#include <krona/numerics/reconstruction/schemes/polynomial.hpp>

#include <array>
#include <string>
#include <utility>

namespace krona::numerics::reconstruction {

namespace detail {

/// @brief Accesses stored gradients or Hessians by cell and variable.
template <class Field, std::size_t Components, bool Hessian>
struct DerivativeFieldView {
    using memory_space = typename Field::memory_space;
    using Real = std::remove_const_t<typename Field::value_type>;
    static constexpr std::size_t components = Components;
    Kokkos::Array<Field, Components> fields;

    KOKKOS_INLINE_FUNCTION std::size_t size() const { return fields[0].size(); }
    KOKKOS_INLINE_FUNCTION auto operator()(std::size_t cell, std::size_t component) const {
        const auto& field = fields[component];
        if constexpr (Hessian)
            return SymmetricTensor<Real>{field(cell, 3), field(cell, 4), field(cell, 5),
                                         field(cell, 6), field(cell, 7), field(cell, 8)};
        else
            return Vector<Real>{field(cell, 0), field(cell, 1), field(cell, 2)};
    }
};

} // namespace detail

/// @brief Holds the fitted first and second derivatives for each reconstructed variable.
/// @tparam Exec Execution space that owns the destination memory.
/// @tparam Components Number of variables in the input field.
/// @tparam Real Precision used to store the computed derivatives.
template <class Exec, std::size_t Components, class Real = ComputeReal>
class QuadraticCoefficients {
    static_assert(Components > 0 && std::is_floating_point_v<Real>);
    using Field = fields::FieldStorage<Real, 9, Exec>;
    using Gradients = detail::DerivativeFieldView<typename Field::const_view_type, Components, false>;
    using Hessians = detail::DerivativeFieldView<typename Field::const_view_type, Components, true>;
    using Variables = std::make_index_sequence<Components>;
    std::array<Field, Components> fields_;

    template <std::size_t... C>
    QuadraticCoefficients(const Exec& exec, std::size_t cells, std::index_sequence<C...>)
        : fields_{Field("polynomial/derivatives_" + std::to_string(C), cells, fields::FieldLocation::Cell, exec)...} {}

    template <class Fields, std::size_t... C>
    static auto make_views(Fields& storage, std::index_sequence<C...>) {
        return Kokkos::Array<decltype(storage[0].view()), Components>{storage[C].view()...};
    }

public:
    /// @brief Allocates derivatives for each local cell and variable, including any ghost cells.
    QuadraticCoefficients(const Exec& exec, std::size_t cells)
        : QuadraticCoefficients(exec, cells, Variables{}) {}

    std::size_t size() const { return fields_[0].size(); }

    /// @brief Borrows one field per variable in input order for fitting or halo exchange.
    /// @details The nine components are gx, gy, gz, Hxx, Hyy, Hzz, Hxy, Hxz, Hyz.
    /// Keep this object alive until kernels and exchanges using the views finish.
    auto field_views() & { return make_views(fields_, Variables{}); }
    auto field_views() const & { return make_views(fields_, Variables{}); }
    auto field_views() const && = delete;

    Gradients gradients() const & { return {field_views()}; }
    Gradients gradients() const && = delete;
    Hessians hessians() const & { return {field_views()}; }
    Hessians hessians() const && = delete;

    /// @brief Binds fitted coefficients to the existing mean-preserving evaluation formula.
    /// @param moments Cell moment provider from the same geometry snapshot used to fit.
    /// @details The formula borrows the coefficient fields.
    template <class Moments>
    auto formula(Moments moments) const & {
        detail::require_accessible<Exec, Moments>();
        if constexpr (requires { moments.size(); })
            mpi::require(moments.size() >= size(), "Polynomial coefficients: moment extent is too short");
        const auto derivatives = field_views();
        return Quadratic{Gradients{derivatives}, Hessians{derivatives}, moments};
    }
    template <class Moments>
    auto formula(Moments) const && = delete;
};

namespace detail {

/// @brief Applies stored geometry to the cell-average differences for one owned cell.
template <class Arithmetic, class Stencil, class Values, class Fields>
struct FitCellPolynomial {
    Stencil stencil;
    Values values;
    Fields derivatives;

    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell) const {
        const auto begin = stencil.offsets(cell);
        const auto end = stencil.offsets(cell + 1);
        for (std::size_t component = 0; component < Values::components; ++component) {
            Kokkos::Array<Arithmetic, 9> fit{};
            const auto base = static_cast<Arithmetic>(values(cell, component));
            for (std::size_t slot = begin; slot < end; ++slot) {
                const auto sample = static_cast<std::size_t>(stencil.samples(slot));
                const auto difference = static_cast<Arithmetic>(values(sample, component)) - base;
                const auto& weights = stencil.weights(slot);
                for (std::size_t i = 0; i < 9; ++i)
                    fit[i] += static_cast<Arithmetic>(weights[i]) * difference;
            }
            const auto& field = derivatives[component];
            using Stored = typename Fields::value_type::value_type;
            for (int i = 0; i < 9; ++i)
                field(cell, i) = static_cast<Stored>(fit[i]);
        }
    }
};

} // namespace detail

/// @brief Queues the fit of a mean-preserving polynomial from current cell averages.
/// @tparam Arithmetic Accumulation type for the dot products against the prepared weights.
/// @tparam WeightReal Storage type deduced from the plan.
/// @param exec Execution instance ordering the work with field updates and consumers.
/// @param plan Fixed geometry and indices for the reconstruction.
/// @param values Owned and imported cell averages in the plan's local ordering.
/// @param output Fitted derivatives of the owned cells in range.
/// @param range Half-open owned cell interval to fit. The default covers all owned cells.
/// @details There is no fence. Complete any input halo updates before the kernel reads those
/// entries and keep the backing arrays alive through completion. Linear and constant fallbacks
/// store zero Hessians; the constant fallback also stores a zero gradient.
template <class Arithmetic = AccumulationReal, class Exec, class Values, std::size_t Components, class Real,
          class WeightReal>
void compute_quadratic_coefficients_async(const Exec& exec, const QuadraticPlan<Exec, WeightReal>& plan, Values values,
                                          QuadraticCoefficients<Exec, Components, Real>& output,
                                          CellRange range = {}) {
    static_assert(std::is_floating_point_v<Arithmetic> && Values::components == Components);
    mpi::require(Kokkos::is_initialized() && !Kokkos::is_finalized(), "Polynomial fit: inactive Kokkos");
    if (range.end == std::numeric_limits<std::size_t>::max())
        range.end = plan.owned_cells();
    mpi::require(range.begin <= range.end && range.end <= plan.owned_cells(), "Polynomial fit: invalid cell range");
    if (range.begin == range.end)
        return;
    detail::validate_values<Exec>(values, plan.required_value_entries());
    mpi::require(output.size() >= range.end, "Polynomial fit: coefficient extent is too short");

    const auto stencil = plan.view();
    const auto derivatives = output.field_views();
    using Kernel = detail::FitCellPolynomial<Arithmetic, decltype(stencil), Values, decltype(derivatives)>;
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    mpi::guarded([&] {
        Kokkos::parallel_for("reconstruction/fit_quadratic", Policy(exec, range.begin, range.end),
                             Kernel{stencil, values, derivatives});
    });
}

} // namespace krona::numerics::reconstruction
