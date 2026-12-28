#pragma once

#include <krona/boundary/gradient.hpp>
#include <krona/boundary/physical/evaluate.hpp>
#include <krona/math/matrix3.hpp>
#include <krona/transport/viscous/heat_flux.hpp>

namespace krona::transport::viscous::detail {

namespace physical = boundary::physical;

/// @brief True for isothermal, adiabatic, and prescribed heat-flux walls.
/// @tparam Condition Sampled numeric boundary condition type.
/// @tparam R Scalar type of the condition parameters.
template<class Condition, class R>
inline constexpr bool no_slip_wall = std::is_same_v<Condition, physical::IsothermalWall<R>> ||
    std::is_same_v<Condition, physical::AdiabaticWall<R>> || std::is_same_v<Condition, physical::HeatFluxWall<R>>;

/// @brief True for slip walls and symmetry planes.
/// @tparam Condition Sampled numeric boundary condition type.
/// @tparam R Scalar type of the condition parameters.
template<class Condition, class R>
inline constexpr bool slip_wall = std::is_same_v<Condition, physical::SlipWall<R>> ||
    std::is_same_v<Condition, physical::Symmetry>;

/// @brief Prepared boundary face data and the slopes used in wall linearization.
/// @tparam R Scalar type used for face physics and derivative slopes.
template<class R>
struct BoundaryFace {
    FaceData<R> data;                       ///< Face data used to evaluate the viscous flux.
    math::Matrix3<R> velocity_owner;        ///< Derivative of face velocity with respect to owner-cell velocity.
    math::Matrix3<R> normal_gradient_owner; ///< Derivative of the outward normal velocity gradient with respect to owner-cell velocity.
    R thermal_gradient_owner = 0;           ///< Derivative of the outward normal temperature gradient with respect to owner-cell temperature.
    bool first_order = false;               ///< Whether this face dropped the explicit extrapolation from the owner.
};

/// @brief Error sink used during boundary reconstruction attempts.
struct TrialErrors {
    bool* bad; ///< Set to true when boundary evaluation fails.

    /// @brief Records a boundary evaluation failure.
    KOKKOS_INLINE_FUNCTION void fail(physical::Error, const char*) const { *bad = true; }

    /// @brief Reports whether a failure was recorded.
    /// @return True if `fail()` was called.
    KOKKOS_INLINE_FUNCTION bool failed() const { return *bad; }
};

/// @brief Replaces just the outward normal derivative of a cell gradient.
/// @tparam R Scalar type of the gradient and normal.
/// @param gradient Cell gradient vector whose tangential part is kept.
/// @param n Outward unit face normal.
/// @param derivative Prescribed outward normal derivative.
/// @return Adjusted face gradient vector.
template<class R>
KOKKOS_INLINE_FUNCTION Vector<R> wall_gradient(Vector<R> gradient, Vector<R> n, R derivative) {
    return krona::boundary::face_gradient(gradient, n, derivative);
}

/// @brief Attempts to build viscous boundary face data for one reconstruction order.
/// @tparam R Scalar type used for states, gradients, and material properties.
/// @tparam Condition Typed boundary condition from the patch manager.
/// @tparam Model Physical boundary model active on this face.
/// @tparam Properties Molecular viscosity and thermal conductivity policy.
/// @param context Face geometry and evaluation time.
/// @param condition Condition assigned to this boundary patch.
/// @param model Physical model used to evaluate non-wall boundary traces.
/// @param owner Owner cell primitive state `(p, u, v, w, T)`.
/// @param gradients Frozen Cartesian gradients in the owner cell.
/// @param properties Property policy evaluated when `frozen` is null.
/// @param bulk Uniform bulk viscosity.
/// @param result Output boundary face data and analytic wall slopes.
/// @param first_order If true, drops tangential extrapolation from the owner cell.
/// @param frozen Optional frozen material used during Jacobian finite-difference probes.
/// @return True when face state, material coefficients, and gradients are all valid.
template<class R, class Condition, class Model, class Properties>
KOKKOS_INLINE_FUNCTION bool try_boundary_reconstruction(const boundary::FaceContext<R>& context,
    const Condition& condition, const Model& model, State<R> owner, Gradients<R> gradients,
    const Properties& properties, R bulk, BoundaryFace<R>& result, bool first_order, const Material<R>* frozen) {
    const auto n = physical::normal(context);
    const Vector<R> tangent{context.tx, context.ty, context.tz};
    const auto du = first_order ? Vector<R>{} : gradients.velocity_increment(tangent);
    const R dt = first_order ? R{0} : gradients.temperature.dot(tangent);
    
    const auto numeric = physical::sample_condition(condition, context);
    using Numeric = std::remove_cvref_t<decltype(numeric)>;

    State<R> face = owner;
    Vector<R> velocity_normal{}; // dV/dn_f = (du/dn, dv/dn, dw/dn)_f
    R temperature_normal = 0;    // dT/dn_f
    R heat = 0;
    bool heat_prescribed = false;
    bool bad = false;

    if constexpr (no_slip_wall<Numeric, R>) {
        const auto velocity = physical::no_slip_relation(context, numeric.velocity, du);
        result.normal_gradient_owner = velocity.gradient_owner;
        face.velocity = velocity.face_value(owner.velocity);
        velocity_normal = velocity.normal_gradient(owner.velocity);

        if constexpr (std::is_same_v<Numeric, physical::IsothermalWall<R>>) {
            const auto thermal = physical::wall_temperature_relation(numeric, context, dt, boundary::scalar::NoFluxLaw{});
            face.temperature = thermal.face_value(owner.temperature);
            temperature_normal = thermal.normal_gradient(owner.temperature);
            result.thermal_gradient_owner = thermal.gradient_owner;
        } else {
            if constexpr (std::is_same_v<Numeric, physical::HeatFluxWall<R>>) heat = numeric.flux;
            heat_prescribed = true;
            // Reconstruct the face temperature only when evaluating material coefficients.
            if (!frozen) {
                const R thermal_derivative = wall_temperature_gradient(heat, owner, properties);
                if (!Kokkos::isfinite(thermal_derivative)) return false;
                if (!first_order) face.temperature += dt + context.distance * thermal_derivative;
            }
        }
    } else if constexpr (slip_wall<Numeric, R>) {
        Vector<R> wall{};
        if constexpr (std::is_same_v<Numeric, physical::SlipWall<R>>) wall = numeric.velocity;
        const auto velocity = physical::slip_relation(context, wall, du);
        result.normal_gradient_owner = velocity.gradient_owner;
        result.velocity_owner = velocity.value_owner;
        face.velocity = velocity.face_value(owner.velocity);
        face.temperature += dt;
        velocity_normal = velocity.normal_gradient(owner.velocity);
        heat_prescribed = true;
    } else {
        face = physical::evaluate_face(condition, context, owner, model, boundary::scalar::NoFluxLaw{},
                                  physical::Corrections<>{}, TrialErrors{&bad});
        if (bad) return false;

        // The far field uses zero normal viscous gradients independently of the inviscid trace.
        // A pressure-outlet backflow uses its characteristic inlet trace.
        bool extrapolate_diffusion = std::is_same_v<Numeric, physical::SupersonicOutlet> ||
                                     std::is_same_v<Numeric, physical::FarField<R>>;
        if constexpr (std::is_same_v<Numeric, physical::PressureOutlet<R>>) {
            const R face_normal_speed = face.velocity.dot(n);
            extrapolate_diffusion = face_normal_speed >= R{0};
            if constexpr (Model::compressible && requires { model.thermodynamic(owner).sound_speed; }) {
                if (face_normal_speed < R{0}) {
                    const R sound_speed = static_cast<R>(model.thermodynamic(owner).sound_speed);
                    const R roundoff = physical::detail::outlet_normal_roundoff(owner.velocity, sound_speed);
                    extrapolate_diffusion = face_normal_speed >= -roundoff;
                }
            }
        }
        if (extrapolate_diffusion) {
            face.velocity = owner.velocity + du;
            face.temperature = owner.temperature + dt;
            heat_prescribed = true;
        } else {
            velocity_normal = (face.velocity - owner.velocity - du) / context.distance;
            temperature_normal = (face.temperature - owner.temperature - dt) / context.distance;
        }
    }

    if (!valid(face) || !math::isfinite(velocity_normal) || !Kokkos::isfinite(heat)) return false;
    const Material<R> material = frozen ? *frozen : Material<R>{properties.template evaluate<R>(face), bulk};
    result.data = {n, face.velocity,
        {wall_gradient(gradients.u, n, velocity_normal.x), 
         wall_gradient(gradients.v, n, velocity_normal.y),
         wall_gradient(gradients.w, n, velocity_normal.z), 
         wall_gradient(gradients.temperature, n, temperature_normal)},
        material, heat, heat_prescribed, slip_wall<Numeric, R>};
    result.first_order = first_order;
    return material.molecular.valid() && valid(result.data.gradients);
}

/// @brief Prepares a viscous face, retrying with cell-centred inputs if extrapolation is inadmissible.
/// @tparam R Scalar type used for states, gradients, and material properties.
/// @tparam Condition Typed boundary condition from the patch manager.
/// @tparam Model Physical boundary model active on this face.
/// @tparam Properties Molecular viscosity and thermal conductivity policy.
/// @param context Face geometry and evaluation time.
/// @param condition Condition assigned to this boundary patch.
/// @param model Physical model used to evaluate non-wall boundary traces.
/// @param owner Owner cell primitive state `(p, u, v, w, T)`.
/// @param gradients Frozen Cartesian gradients in the owner cell.
/// @param properties Property policy evaluated when `base` is null.
/// @param bulk Uniform bulk viscosity.
/// @param result Output boundary face data and analytic wall slopes.
/// @param base When non-null, reuses its reconstruction order and frozen material for a Jacobian probe.
/// @return True when valid boundary face data were produced.
template<class R, class Condition, class Model, class Properties>
KOKKOS_INLINE_FUNCTION bool prepare_boundary(const boundary::FaceContext<R>& context, const Condition& condition,
    const Model& model, State<R> owner, Gradients<R> gradients, const Properties& properties, R bulk,
    BoundaryFace<R>& result, const BoundaryFace<R>* base = nullptr) {
    if (!positive(context.distance) || !valid(owner) || !valid(gradients)) return false;

    if (base)
        return try_boundary_reconstruction(context, condition, model, owner, gradients, properties, bulk,
                                           result, base->first_order, &base->data.material);
    return try_boundary_reconstruction<R>(context, condition, model, owner, gradients, properties, bulk,
                                          result, false, nullptr) ||
           try_boundary_reconstruction<R>(context, condition, model, owner, gradients, properties, bulk,
                                          result, true, nullptr);
}

} // namespace krona::transport::viscous::detail