#pragma once

#include <krona/numerics/reconstruction/mesh.hpp>
#include <krona/numerics/reconstruction/reconstruction.hpp>
#include <krona/transport/compressible/config.hpp>

namespace krona::solvers::compressible::detail {

namespace rec = numerics::reconstruction;
namespace ct = transport::compressible;

/// @brief Selects the local TVD ratio law without specializing the face kernel for each law.
struct TvdLimiter {
    ct::RatioLimiter kind; ///< Slope limiter selected for this reconstruction.

    /// @brief Applies the selected limiter to a slope ratio.
    /// @tparam R Arithmetic type of the ratio and factor.
    /// @param ratio Ratio of the upstream and downstream slopes.
    /// @return Factor used to limit the trace increment.
    template<class R>
    KOKKOS_INLINE_FUNCTION R operator()(R ratio) const {
        switch (kind) {
            case ct::RatioLimiter::Minmod: return rec::tvd::Minmod{}(ratio);
            case ct::RatioLimiter::Superbee: return rec::tvd::Superbee{}(ratio);
            case ct::RatioLimiter::MonotonizedCentral: return rec::tvd::MonotonizedCentral{}(ratio);
            case ct::RatioLimiter::VanLeer: return rec::tvd::VanLeer{}(ratio);
            case ct::RatioLimiter::VanAlbada: return rec::tvd::VanAlbada{}(ratio);
            case ct::RatioLimiter::Koren: return rec::tvd::Koren{}(ratio);
        }
        return R{0};
    }
};

/// @brief Supplies the optional transverse correction for line-based schemes.
struct SkewCorrection {
    bool enabled; ///< Enables the transverse correction when true.

    /// @brief Computes the optional shift from the line trace to the face point.
    /// @tparam R Arithmetic type of the trace increment.
    /// @tparam G Gradient vector type.
    /// @tparam V Geometry vector type.
    /// @param gradient Cell gradient used for the correction.
    /// @param offset Offset from the donor cell centre to the face point.
    /// @param span Vector along the line between cell centres.
    /// @param fraction Fraction of the line span at the trace.
    /// @return Transverse correction, or zero when disabled.
    template<class R, class G, class V>
    KOKKOS_INLINE_FUNCTION R operator()(G gradient, V offset, V span, R fraction) const {
        if (enabled) return rec::LinearSkewCorrection{}.template operator()<R>(gradient, offset, span, fraction);
        return R{0};
    }
};

/// @brief Selects the inner and boundary traces for schemes using standalone gradients.
/// @tparam R Arithmetic type of the reconstruction controls.
/// @tparam Gradients Descriptor supplying the cell derivatives.
/// @tparam Visitor Host callable that accepts the two bound traces.
/// @param options Controls the reconstruction, limiter and skew correction.
/// @param gradients Supplies owned and ghost primitive gradients.
/// @param visit Called with the inner trace and the boundary owner trace.
template<class R, class Gradients, class Visitor>
void with_gradient_traces(const ct::ReconstructionOptions& options, Gradients gradients, const Visitor& visit) {
    const SkewCorrection skew{options.skew_correction};
    const auto linear = rec::Trace{rec::PointSides{}, rec::Linear{gradients}};
    switch (options.method) {
        case ct::ReconstructionMethod::Linear:
            return visit(linear, linear);
        case ct::ReconstructionMethod::MusclKappa:
            return visit(rec::Trace{rec::LineSides{}, rec::MusclKappa{gradients, static_cast<R>(options.kappa), skew}},
                         linear);
        case ct::ReconstructionMethod::Tvd:
            // Use the owner cell at physical faces, where the TVD slope limiter is unavailable.
            return visit(rec::Trace{rec::LineSides{},
                rec::Tvd{gradients, TvdLimiter{options.tvd_limiter}, rec::DarwishMoukalled{}, skew}},
                rec::Trace{rec::CellSides{}, rec::FirstOrder{}});
        case ct::ReconstructionMethod::FirstOrder:
        case ct::ReconstructionMethod::Quadratic:
            mpi::fatal("Steady flow: expected a reconstruction using the standalone gradients");
    }
    mpi::fatal("Steady flow: unknown reconstruction");
}

} // namespace krona::solvers::compressible::detail
