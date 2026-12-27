#pragma once

#include <krona/transport/compressible/detail/primitive.hpp>
#include <krona/transport/detail/component_pack.hpp>
#include <krona/transport/euler/boundary.hpp>
#include <krona/transport/euler/detail/stencil_data.hpp>
#include <krona/transport/euler/reconstruction.hpp>
#include <krona/transport/euler/state.hpp>
#include <krona/transport/euler/status.hpp>

namespace krona::transport::euler::detail {

/// @brief Keeps the input primitive and its prepared Riemann state together.
/// @tparam R Scalar type of both states.
template<class R>
struct CellState {
    flow::Primitive<R, true> primitive; ///< Primitive state `(p, u, v, w, T)`.
    numerics::riemann::State<R> state;  ///< Corresponding Riemann state produced by the state law.
};

/// @brief Shared state preparation and face flux evaluation used by the assembly kernels.
/// @tparam R Scalar used to evaluate traces and fluxes.
/// @tparam Reconstruction Bound face formulas and primitive field pack.
/// @tparam StateLaw Converts a primitive to a state the Riemann solver can use.
/// @tparam Solver Computes flux per unit area for the supplied normal.
/// @tparam Flags Writable batch diagnostics.
template<class R, class Reconstruction, class StateLaw, class Solver, class Flags>
struct Physics {
    Reconstruction reconstruction; ///< Bound face reconstruction formulas and primitive values.
    StateLaw state_law;            ///< Primitive-to-Riemann-state conversion policy.
    Solver solver;                 ///< Riemann solver returning unit-area fluxes.
    Flags flags;                   ///< Writable diagnostics for errors and fallback counts.

    /// @brief Converts a primitive state into a Riemann state via `state_law`.
    /// @param q Primitive state `(p, u, v, w, T)`.
    /// @return Prepared Riemann state, or an invalid default state on failure.
    KOKKOS_INLINE_FUNCTION auto prepare(flow::Primitive<R, true> q) const {
        return prepare_state(state_law, q);
    }

    /// @brief Reads a cell-centre primitive state and prepares its Riemann state.
    /// @param cell Local cell index.
    /// @return Paired primitive and Riemann states at `cell`.
    KOKKOS_INLINE_FUNCTION auto base(std::size_t cell) const {
        const auto q = compressible::detail::read_primitive<R>(reconstruction.values(), cell);
        return CellState<R>{q, prepare(q)};
    }

    /// @brief Converts a reconstructed primitive array, falling back to the whole cell state if invalid.
    /// @param values Reconstructed primitives `{p, u, v, w, T}`.
    /// @param cell Fallback cell-centre state (also provides the base thermodynamic state).
    /// @return Valid Riemann state for the face side (increments `ReconstructionFallbacks` on fallback).
    KOKKOS_INLINE_FUNCTION auto reconstructed(const Kokkos::Array<R, 5>& values, const CellState<R>& cell) const {
        const auto result = prepare(primitive(values));
        if (state_valid(result)) return result;
        flags.add(ReconstructionFallbacks);
        return cell.state;
    }

    /// @brief Prepares both cell-centred states in owner-to-neighbour order.
    /// @tparam Space Memory space of the borrowed mesh arrays.
    /// @param data Owner, neighbour and normal arrays.
    /// @param f Local face ID.
    /// @param cell Cell whose row is being assembled.
    /// @param current Prepared state of that row's cell, reused across all its faces.
    /// @return `SidePair` with owner state in `left` and neighbour state in `right`.
    template<class Space>
    KOKKOS_INLINE_FUNCTION auto inner_bases(const StencilData<Space>& data, std::size_t f, std::size_t cell,
                                            const CellState<R>& current) const {
        const std::size_t owner = static_cast<std::size_t>(data.owner(f));
        const std::size_t neighbour = static_cast<std::size_t>(data.neighbour(f));
        return numerics::reconstruction::SidePair{owner == cell ? current : base(owner),
                                                  neighbour == cell ? current : base(neighbour)};
    }

    /// @brief Checks both base cell states before evaluating inner-face samples.
    /// @param left Owner cell state.
    /// @param right Neighbour cell state.
    /// @return True if both states are valid; otherwise flags `BadState`.
    KOKKOS_INLINE_FUNCTION bool valid_inner_bases(const CellState<R>& left, const CellState<R>& right) const {
        if (!state_valid(left.state) || !state_valid(right.state)) {
            flags.set(BadState);
            return false;
        }
        return true;
    }

    /// @brief Evaluates the oriented flux density at an inner face centroid or quadrature point.
    /// @tparam Space Memory space of the common face normals.
    /// @tparam Point A face index or a FacePoint locating the reconstruction sample.
    /// @param data Mesh views supplying the common normal of the face.
    /// @param face Local index used to read the normal.
    /// @param point Location used to evaluate both reconstructed states.
    /// @param left Prepared owner cell state.
    /// @param right Prepared neighbour cell state.
    /// @return Riemann solver result oriented from owner to neighbour.
    template<class Space, class Point>
    KOKKOS_INLINE_FUNCTION auto inner_flux(const StencilData<Space>& data, std::size_t face, const Point& point,
                                           const CellState<R>& left, const CellState<R>& right) const {
        auto l = left.state, r = right.state;
        if constexpr (!std::is_same_v<typename Reconstruction::inner_formula, numerics::reconstruction::FirstOrder>) {
            const auto traces = reconstruction.template interior<R>(point);
            l = reconstructed(traces.left, left);
            r = reconstructed(traces.right, right);
        }
        const auto result = solver(l, r, numerics::riemann::Vector<R>{static_cast<R>(data.nx(face)), 
                                                                      static_cast<R>(data.ny(face)), 
                                                                      static_cast<R>(data.nz(face))});
        check_flux(result);
        return result;
    }

    /// @brief Evaluates the oriented flux at the centroid of an inner face.
    /// @tparam Space Memory space of the mesh arrays.
    /// @param data Owner, neighbour, and normal arrays.
    /// @param f Local face index.
    /// @param cell Cell whose row is being assembled.
    /// @param current Prepared state of `cell`, reused across its incident faces.
    /// @return Riemann solver result oriented from owner to neighbour.
    template<class Space>
    KOKKOS_INLINE_FUNCTION auto inner(const StencilData<Space>& data, std::size_t f, std::size_t cell,
                                      const CellState<R>& current) const {
        namespace ri = numerics::riemann;
        const std::size_t owner = static_cast<std::size_t>(data.owner(f));
        const std::size_t neighbour = static_cast<std::size_t>(data.neighbour(f));
        const auto left = owner == cell ? current : base(owner);
        const auto right = neighbour == cell ? current : base(neighbour);
        if (!valid_inner_bases(left, right)) return ri::Result<R>{{}, R{0}, ri::Status::InvalidState};
        return inner_flux(data, f, f, left, right);
    }

    /// @brief Flags invalid Riemann results and counts solver fallbacks.
    /// @param result Result returned by the Riemann solver.
    KOKKOS_INLINE_FUNCTION void check_flux(const numerics::riemann::Result<R>& result) const {
        if (!result.valid()) flags.set(BadFlux);
        else if (result.used_fallback()) flags.add(RiemannFallbacks);
    }

    /// @brief Builds the exterior primitive state for the boundary Riemann problem.
    /// @tparam Model Physical boundary model, or a provider of a model for each face.
    /// @tparam Condition Concrete boundary condition assigned to this face's patch.
    /// @tparam Closure Callable that supplies the exterior state, such as EvaluatedExterior.
    /// @param c Face geometry and time used to evaluate the boundary condition.
    /// @param condition Boundary condition to apply, such as SlipWall or PressureOutlet.
    /// @param model Shared model passed directly to the closure unless it provides at(c, condition).
    /// @param closure Chooses how to obtain the exterior state from the boundary condition.
    /// @param inside Owner state reconstructed to the face, or the cell-centre state after fallback.
    /// @param face Previously prepared boundary value, used by closures such as PreparedExterior.
    /// @return Exterior primitive state (p, u, v, w, T) for the right side of the Riemann problem.
    template<class Model, class Condition, class Closure>
    KOKKOS_INLINE_FUNCTION auto exterior(const boundary::FaceContext<R>& c, const Condition& condition,
                                         const Model& model, const Closure& closure,
                                         flow::Primitive<R, true> inside,
                                         flow::Primitive<R, true> face) const {
        if constexpr (requires { model.at(c, condition); })
            return closure(c, condition, inside, face, model.at(c, condition));
        else
            return closure(c, condition, inside, face, model);
    }

    /// @brief Selects the interior state for a boundary sample.
    /// @tparam Point A face index or a FacePoint locating the reconstruction sample.
    /// @param point Location at which to evaluate the interior trace.
    /// @param current Owner's cell-centre primitive values and prepared Riemann state.
    /// @return Primitive values and the corresponding Riemann state on the interior side.
    template<class Point>
    KOKKOS_INLINE_FUNCTION CellState<R> boundary_trace(const Point& point, const CellState<R>& current) const {
        if constexpr (!std::is_same_v<typename Reconstruction::boundary_formula, numerics::reconstruction::FirstOrder>) {
            // Reconstruct the owner's primitive values at the face and prepare them for the solver.
            const auto q = primitive(reconstruction.template boundary<R>(point));
            const auto candidate = prepare(q);
            if (state_valid(candidate)) return {q, candidate};

            // Reject the whole reconstructed state if any of its values are unusable.
            flags.add(ReconstructionFallbacks);
        }

        // First order and rejected reconstructions both use the cell-centre state.
        return current;
    }

    /// @brief Loads a physical-face slot only when the consuming policy needs it.
    /// @tparam Read Whether the policy uses the prepared face argument.
    /// @param slot Index of the face value in the extended primitive pack.
    /// @return Loaded primitive face state, or a default placeholder when `Read` is false.
    template<bool Read>
    KOKKOS_INLINE_FUNCTION auto prepared_face(std::size_t slot) const {
        if constexpr (Read) return compressible::detail::read_primitive<R>(reconstruction.values(), slot);
        else return flow::Primitive<R, true>{};
    }

    /// @brief Evaluates the outward flux density at the supplied boundary sample.
    /// @tparam Model Physical boundary model, optionally with face-specific data.
    /// @tparam Condition Condition assigned to the face's patch.
    /// @tparam Closure Policy that produces the exterior state.
    /// @tparam Point A face index or a FacePoint locating the reconstruction sample.
    /// @param c Face context with geometry and time.
    /// @param condition Typed condition to evaluate.
    /// @param model Model used by the closure.
    /// @param closure Policy used to build the exterior trace.
    /// @param current Owner's prepared cell-centre state.
    /// @param point Location at which to evaluate the interior trace.
    /// @return Riemann solver result oriented along the outward boundary normal.
    template<class Model, class Condition, class Closure, class Point>
    KOKKOS_INLINE_FUNCTION auto boundary_flux(const boundary::FaceContext<R>& c, const Condition& condition,
                                              const Model& model, const Closure& closure, const CellState<R>& current,
                                              const Point& point) const {
        namespace ri = numerics::riemann;
        const auto trace = boundary_trace(point, current);
        const auto face = prepared_face<uses_prepared_face<Closure>>(c.extended_index);
        const auto outside = exterior(c, condition, model, closure, trace.primitive, face);
        const auto right = prepare(outside);
        if (!state_valid(right)) {
            flags.set(BadBoundary);
            return ri::Result<R>{{}, R{0}, ri::Status::InvalidState};
        }
        const auto result = solver(trace.state, right, ri::Vector<R>{c.nx, c.ny, c.nz});
        check_flux(result);
        return result;
    }
};

} // namespace krona::transport::euler::detail
