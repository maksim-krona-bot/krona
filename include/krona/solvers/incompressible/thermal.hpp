#pragma once

#include <krona/solvers/incompressible/options.hpp>
#include <krona/solvers/incompressible/thermal_options.hpp>
#include <krona/solvers/scalar/solver.hpp>
#include <krona/transport/incompressible/boundary/temperature_boundary.hpp>
#include <krona/transport/transient/mass.hpp>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstddef>

namespace krona::solvers::incompressible {

/// @brief Scales a face-integrated mass flow rate view by a constant specific heat capacity `c_p`.
/// @tparam View Readable rank-one view of signed face mass flow rates (`extent >= n_faces`).
/// @tparam Real Floating-point type used for the scaling product.
/// @details Adapts the shared face field directly to `solvers::scalar::Solver` in enthalpy units
/// (`rho * c_p * u * T`), so `boundary::scalar::FixedFlux` accepts physical heat-flux density directly.
template<class View, class Real = ComputeReal>
struct ScaledFaceMassFlux {
    View values;          ///< Signed face-integrated mass flow rates `m_f`.
    Real scale = Real{1}; ///< Constant positive multiplier (`c_p`).

    /// @brief Evaluates `scale * m_f` for a centroid face or boundary context.
    /// @tparam Context Interior or boundary face context exposing `.face`.
    /// @param c Context whose face index selects the stored mass flow rate.
    /// @return Scaled convective rate `scale * values(c.face)`.
    template<class Context>
    KOKKOS_INLINE_FUNCTION Real operator()(const Context& c) const {
        return scale * static_cast<Real>(values(static_cast<std::size_t>(c.face)));
    }
};

/// @brief Optional constant-`c_p` thermal equation adapter reusing `solvers::scalar::Solver`.
/// @tparam Exec Kokkos execution space shared with `SimpleSolver` and the temperature boundary manager.
/// @tparam Real Arithmetic type used by the energy transport and time operators.
/// @tparam Storage Value type stored in the temperature field.
/// @tparam Layout Kokkos layout of the borrowed temperature `FieldView`.
/// @details Wraps `solvers::scalar::Solver` with zero duplicated discretization code, coupling to
/// the shared face field via `ScaledFaceMassFlux` (`c_p * m_f`) and constant cell heat capacity
/// `rho * c_p * V_P`. Requires MPI tags disjoint from the flow solver's tags.
template<class Exec = execution::ExecutionSpace, class Real = ComputeReal,
         class Storage = StorageReal, class Layout = Kokkos::LayoutLeft>
class ThermalCoupling {
    using Space = typename Exec::memory_space;

public:
    using scalar_solver_type = solvers::scalar::Solver<Exec, Real, Storage, Layout>; ///< Reused scalar solver type.
    using MassFlux = fields::FieldView<const Storage, 1, Space, Layout>;             ///< Shared signed face flux in local mesh order.
    using Field = typename scalar_solver_type::Field;                                ///< Borrowed writable temperature field view.

    /// @brief Constructs the coupled energy solver and checks tag separation against `flow_options`.
    /// @param host Host mesh partition matching the flow solver.
    /// @param mesh Device mesh view matching the flow solver.
    /// @param connectivity Device `CellFaces` auxiliary connectivity.
    /// @param geometry Device auxiliary geometry metrics.
    /// @param halo_plan Host halo peer plan matching `mesh`.
    /// @param temperature Extended temperature field.
    /// @param gradient Independent extended temperature gradient.
    /// @param mass_flux Shared face flux updated by the flow equation before every energy solve.
    /// @param thermal_options Heat capacity and scalar solver controls.
    /// @param flow_options Flow solver options used to verify MPI tags do not overlap.
    /// @param comm Communicator of the partition.
    /// @param exec Execution space instance shared with the flow solver and temperature boundary manager.
    ThermalCoupling(const mesh::host::MeshPart& host,
                    mesh::device::MeshView<Space> mesh,
                    mesh::device::AuxConnectivityView<Space> connectivity,
                    mesh::device::AuxGeometryView<Space> geometry,
                    mesh::host::HaloPlanView halo_plan,
                    Field temperature, typename scalar_solver_type::Gradient gradient,
                    MassFlux mass_flux, ThermalOptions thermal_options,
                    const Options& flow_options,
                    mpi::CommView comm,
                    Exec exec = {})
        : cp_(static_cast<Real>(thermal_options.heat_capacity)),
          rho_(static_cast<Real>(flow_options.density)),
          volumes_(mesh.geometry.cell_volume), flux_{mass_flux.component(0), cp_},
          solver_(host, mesh, connectivity, geometry, halo_plan, temperature, gradient,
                  checked(std::move(thermal_options), flow_options), comm, exec) {
        mpi::require(mass_flux.size() == static_cast<std::size_t>(mesh.sizes.n_faces) &&
                         (!mass_flux.size() || mass_flux.component(0).data()),
                     "Thermal coupling: expected one mass flux per face");
    }

    ThermalCoupling(const ThermalCoupling&) = delete;
    ThermalCoupling& operator=(const ThermalCoupling&) = delete;
    ThermalCoupling(ThermalCoupling&&) = delete;
    ThermalCoupling& operator=(ThermalCoupling&&) = delete;

    /// @brief Records the initial temperature and cell heat capacities `rho * c_p * V_P` for transient runs.
    /// @param initial_time Physical time of the initial temperature field.
    void initialize_history(Real initial_time = Real{0}) {
        const transport::transient::DensityVolumeMass<decltype(volumes_), Real> mass{volumes_, rho_ * cp_};
        solver_.initialize_history(mass, initial_time);
    }

    /// @brief Solves the steady energy equation using the latest corrected mass flux.
    /// @tparam Boundary Finalized scalar boundary manager or `temperature_boundary_view`.
    /// @tparam Conductivity Face thermal conductivity provider (`lambda >= 0`).
    /// @tparam Source Device-callable volumetric heat-source density provider (`q'''`).
    /// @param boundary Scalar temperature conditions for diffusion and incoming convection.
    /// @param conductivity Thermal conductivity provider wrapped in `transport::IsotropicDiffusion`.
    /// @param source Volumetric heat-source density provider (defaults to zero).
    /// @return Evaluation time and linear iteration counts from `solvers::scalar::Solver`.
    template<class Boundary, class Conductivity,
             class Source = transport::balance::UniformSource<Real>>
    [[nodiscard]] solvers::scalar::StepResult<Real> solve_steady(
        const Boundary& boundary,
        const Conductivity& conductivity, const Source& source = {}) {
        return solver_.solve_steady(boundary, flux_, transport::IsotropicDiffusion{conductivity}, source,
                                    transport::incompressible::TemperatureBoundaryInflow{});
    }

    /// @brief Advances the transient energy equation one fixed step using the latest mass flux.
    /// @tparam Boundary Finalized scalar boundary manager or `temperature_boundary_view`.
    /// @tparam Conductivity Face thermal conductivity provider (`lambda >= 0`).
    /// @tparam Source Device-callable volumetric heat-source density provider (`q'''`).
    /// @param boundary Scalar temperature conditions for diffusion and incoming convection.
    /// @param conductivity Thermal conductivity provider wrapped in `transport::IsotropicDiffusion`.
    /// @param source Volumetric heat-source density provider (defaults to zero).
    /// @return Accepted time and linear iteration counts from `solvers::scalar::Solver`.
    template<class Boundary, class Conductivity,
             class Source = transport::balance::UniformSource<Real>>
    [[nodiscard]] solvers::scalar::StepResult<Real> advance(
        const Boundary& boundary,
        const Conductivity& conductivity, const Source& source = {}) {
        const transport::transient::DensityVolumeMass<decltype(volumes_), Real> mass{volumes_, rho_ * cp_};
        return solver_.advance(boundary, flux_, transport::IsotropicDiffusion{conductivity}, mass, source,
                               transport::incompressible::TemperatureBoundaryInflow{});
    }

    /// @brief Returns direct read/write access to the underlying `solvers::scalar::Solver`.
    /// @return Reference to the wrapped scalar solver.
    [[nodiscard]] scalar_solver_type& scalar_solver() noexcept { return solver_; }

    /// @brief Returns direct read-only access to the underlying `solvers::scalar::Solver`.
    /// @return Const reference to the wrapped scalar solver.
    [[nodiscard]] const scalar_solver_type& scalar_solver() const noexcept { return solver_; }

    /// @brief Returns the configured constant specific heat capacity `c_p`.
    /// @return Positive `c_p` converted to `Real`.
    [[nodiscard]] Real heat_capacity() const noexcept { return cp_; }

private:
    Real cp_;                                           ///< Constant positive specific heat capacity `c_p`.
    Real rho_;                                          ///< Constant positive density `rho` shared with the flow solver.
    Kokkos::View<const GeometryReal*, Space> volumes_;  ///< Borrowed cell volume view used for `rho * c_p * V_P`.
    ScaledFaceMassFlux<typename MassFlux::view_type, Real> flux_; ///< Reads the shared flux without copying face data.
    scalar_solver_type solver_;                         ///< Reused scalar transport solver for temperature.

    /// @brief Validates heat capacity, quadrature mode, and MPI tag separation from `flow_options`.
    /// @param thermal Thermal options to validate.
    /// @param flow Flow options whose tags must not collide with the thermal tags.
    /// @return Validated scalar solver options.
    static solvers::scalar::Options checked(ThermalOptions thermal, const Options& flow) {
        const Real cp = static_cast<Real>(thermal.heat_capacity);
        const Real rho = static_cast<Real>(flow.density);
        mpi::require(std::isfinite(cp) && cp > Real{0},
                     "Incompressible thermal: heat capacity must be finite and positive");
        mpi::require(std::isfinite(rho) && rho > Real{0},
                     "Incompressible thermal: flow density must be finite and positive");
        mpi::require(thermal.scalar.convection_quadrature == numerics::face_quadrature::Scheme::Centroid,
                     "Incompressible thermal: centroid quadrature is required for face-integrated mass fluxes");
        mpi::require(thermal.scalar.field_tag >= 0 && thermal.scalar.gradient_tag >= 0 &&
                         thermal.scalar.field_tag != thermal.scalar.gradient_tag,
                     "Incompressible thermal: MPI tags must be nonnegative and distinct");
        for (int tag : flow.mpi_tags()) {
            mpi::require(thermal.scalar.field_tag != tag && thermal.scalar.gradient_tag != tag,
                         "Incompressible thermal: MPI tags must not collide with flow solver tags");
        }
        return thermal.scalar;
    }
};

} // namespace krona::solvers::incompressible
