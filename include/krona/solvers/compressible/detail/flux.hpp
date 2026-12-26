#pragma once

#include <krona/mpi/error.hpp>
#include <krona/numerics/riemann/flux.hpp>
#include <krona/numerics/riemann/hll.hpp>
#include <krona/numerics/riemann/hllc.hpp>
#include <krona/transport/compressible/config.hpp>

namespace krona::solvers::compressible::detail {

/// @brief Selects the configured residual flux within a single Riemann kernel type.
template<class Real>
struct NumericalFlux {
    transport::compressible::Flux kind;
    numerics::riemann::Roe<Real> roe{static_cast<Real>(1.4)};

    template<class R>
    KOKKOS_INLINE_FUNCTION numerics::riemann::Result<R> operator()(numerics::riemann::State<R> left,
        numerics::riemann::State<R> right, numerics::riemann::Vector<R> normal) const {
        namespace ri = numerics::riemann;
        using Flux = transport::compressible::Flux;
        switch (kind) {
            case Flux::Hllc: return ri::Hllc{}(left, right, normal);
            case Flux::Hll: return ri::Hll{}(left, right, normal);
            case Flux::Rusanov: return ri::Rusanov{}(left, right, normal);
            case Flux::Roe: return roe(left, right, normal);
        }
        return {{}, R{0}, ri::Status::InvalidState};
    }
};

/// @brief Constructs the device-callable dispatcher and validates Roe's gamma on the host.
template<class Real, class EOS>
NumericalFlux<Real> make_numerical_flux(transport::compressible::Flux flux, const EOS& eos) {
    if (flux != transport::compressible::Flux::Roe)
        return {flux};
    if constexpr (requires { static_cast<Real>(eos.gamma); })
        return {flux, numerics::riemann::Roe<Real>{static_cast<Real>(eos.gamma)}};
    else
        mpi::fatal("Steady flow: Roe requires a calorically perfect EOS with a gamma member");
}

} // namespace krona::solvers::compressible::detail