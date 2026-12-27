#pragma once

#include <krona/boundary/physical/characteristics.hpp>
#include <krona/diagnostics/abort_errors.hpp>
#include <krona/flow/conservative.hpp>
#include <krona/flow/primitive.hpp>
#include <krona/thermodynamics/constant_density.hpp>
#include <type_traits>

namespace krona::boundary::physical {

/// @brief Supplies EOS results and the characteristic closure for compressible boundaries.
/// @tparam EOS Equation of state used to convert pressure and temperature or density and internal energy.
/// @tparam Characteristics Policy for characteristic inlets and pressure outlets.
template<class EOS,class Characteristics = NoCharacteristics>
struct Compressible {
    static constexpr bool compressible = true, thermal = true;
    static constexpr bool has_characteristics = !std::is_same_v<Characteristics,NoCharacteristics>;
    EOS eos;                         ///< Equation of state copied into boundary kernels.
    Characteristics characteristics; ///< Policy for characteristic inlets, outlets, and far-field faces.

    /// @brief Checks the EOS parameters and its compatibility with the characteristic policy on the host.
    void validate() const {
        eos.validate();
        if constexpr (has_characteristics) characteristics.validate(eos);
    }
    /// @brief Evaluates the thermodynamic state from pressure and temperature.
    /// @tparam Real Arithmetic type of the state.
    /// @param s Primitive state whose pressure and temperature are passed to the EOS.
    /// @return Thermodynamic state returned by eos.from_pT().
    template<class Real>
    KOKKOS_INLINE_FUNCTION auto thermodynamic(flow::Primitive<Real,true> s) const
    { return eos.from_pT(s.pressure,s.temperature); }

    /// @brief Forms mass, momentum and total-energy densities from a primitive state.
    /// @tparam Real Arithmetic and storage type of one state.
    /// @param s Primitive state to convert.
    /// @return Conservative state computed from the EOS density and internal energy.
    template<class Real>
    KOKKOS_INLINE_FUNCTION flow::Conservative<Real> conservative(flow::Primitive<Real,true> s) const {
        const auto q = thermodynamic(s);
        return flow::to_conservative<Real>(static_cast<Real>(q.density), s.velocity, static_cast<Real>(q.internal_energy));
    }

    /// @brief Recovers pressure and temperature using the specific internal energy and density.
    /// @tparam Real Arithmetic and storage type of one state.
    /// @tparam Errors Diagnostic handler accepting a physical Error and message.
    /// @param s Conservative densities to convert.
    /// @param errors Optional handler for a failed conservative split.
    /// @return Primitive state recovered via flow::try_split_conservative() and eos.from_rhoe().
    /// @details On failure the handler receives Error::Interior. Discard the result on that path.
    template<class Real, class Errors = diagnostics::AbortErrors>
    KOKKOS_INLINE_FUNCTION flow::Primitive<Real,true> primitive(flow::Conservative<Real> s,
                                                                const Errors& errors = {}) const {
        flow::InternalEnergyState<Real> recovered;
        if (!flow::try_split_conservative(s, recovered)) {
            errors.fail(Error::Interior, "Physical boundary: invalid conservative state");
            return {};
        }
        const auto q = eos.from_rhoe(recovered.density, recovered.internal_energy);
        return {q.pressure, recovered.velocity, q.temperature};
    }
};
template<class EOS,class C> Compressible(EOS,C)->Compressible<EOS,C>;
template<class EOS> Compressible(EOS)->Compressible<EOS,NoCharacteristics>;

/// @brief Supplies the density of an incompressible fluid with an optional thermal equation.
/// @tparam Material Density law with a host validation method.
/// @tparam Thermal True to supply the actual temperature to the density law.
template<class Material,bool Thermal = false>
struct Incompressible {
    static constexpr bool compressible = false, thermal = Thermal, has_characteristics = false;
    Material material; ///< Material density law copied into boundary kernels.
    /// @brief Checks the parameters of the material law on the host.
    void validate() const { material.validate(); }

    /// @brief Evaluates the material density for one primitive state.
    /// @tparam Real Arithmetic type of the state and returned density.
    /// @param s State with the temperature when the model is thermal.
    /// @return Density from material.density(T), or material.density(0) when nonthermal.
    template<class Real>
    KOKKOS_INLINE_FUNCTION Real density(flow::Primitive<Real,Thermal> s) const {
        if constexpr (Thermal) return material.density(s.temperature);
        else return material.density(Real{0});
    }
};

} // namespace krona::boundary::physical
