#pragma once

#include <krona/mesh/device/aux_storage.hpp>
#include <krona/numerics/reconstruction/quadratic.hpp>
#include <krona/numerics/reconstruction/quadratic/host/mesh_stencil.hpp>

#include <array>

namespace krona::solvers::detail {

namespace rec = numerics::reconstruction;

/// @brief Holds the mesh data and coefficients used to reconstruct cell fields.
/// @tparam Exec Execution space that fits and evaluates the polynomials.
/// @tparam Components Number of field components that share the same fit weights.
/// @tparam Storage Value type of the fitted gradients and Hessians.
/// @tparam WeightReal Value type of the fit weights stored in the plan.
template<class Exec, std::size_t Components, class Storage, class WeightReal = GeometryReal>
class QuadraticWorkspace {
    /// @brief Counts of constant, linear, and quadratic fits over the owned cells.
    using Counts = std::array<std::size_t, 3>;

    mesh::host::MeshAuxGeometry host_moments_;                           ///< Owns the moments borrowed by moments_ in host memory.
    mesh::device::AuxGeometryStorage<Exec> moments_;                     ///< Makes cell second moments available when evaluating the reconstruction.
    Counts counts_{};                                                    ///< Local counts by polynomial degree, from zero to two.
    rec::QuadraticPlan<Exec, WeightReal> plan_;                          ///< Stencils and fit weights shared by all components.
    rec::QuadraticCoefficients<Exec, Components, Storage> coefficients_; ///< Fitted gradients and Hessians in local cell order.

    static auto make_plan(const mesh::host::MeshPart& host, const mesh::host::MeshAuxGeometry& moments,
                          const Exec& exec, Counts& counts) {
        const auto neighbours = mesh::host::build_aux_connectivity(host, mesh::AuxConnType::CellCellsByFace);
        const auto stencil = rec::build_mesh_quadratic_stencil(host, neighbours, moments);
        for (auto degree : stencil.degree)
            ++counts[static_cast<std::size_t>(degree)];
        return rec::QuadraticPlan<Exec, WeightReal>(stencil, exec);
    }

public:
    QuadraticWorkspace(const mesh::host::MeshPart& host, const Exec& exec)
        : host_moments_(mesh::host::build_aux_geometry(host, mesh::AuxGeomType::CellSecondMoments)),
          moments_(host_moments_, exec), plan_(make_plan(host, host_moments_, exec, counts_)),
          coefficients_(exec, static_cast<std::size_t>(host.n_cells)) {}

    [[nodiscard]] auto formula() const { return coefficients_.formula(moments_.view().cell_second_moments); }
    [[nodiscard]] auto derivative_fields() { return coefficients_.field_views(); }
    [[nodiscard]] Counts degree_counts() const noexcept { return counts_; }

    /// @brief Fits the derivatives of owned cells.
    template<class Values>
    void fit_async(const Exec& exec, Values values) {
        rec::compute_quadratic_coefficients_async(exec, plan_, values, coefficients_);
    }
};

} // namespace krona::solvers::detail
