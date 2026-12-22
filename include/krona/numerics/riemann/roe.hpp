#pragma once

#include <krona/numerics/riemann/hll.hpp>
#include <krona/mpi/error.hpp>
#include <cmath>

namespace krona::numerics::riemann {

/// @brief Five-wave Roe solver for a gas with constant gamma and p = (gamma - 1) rho e.
/// @tparam Parameter Scalar type used to store gamma. Flux arithmetic uses the state scalar type.
/// @details The waves are two acoustic waves, one contact wave and two tangential shear waves.
template<class Parameter=ComputeReal>
struct Roe {
    Parameter gamma;        ///< Ratio of specific heats shared by both states.
    bool entropy_fix=true,  ///< Smooth the acoustic dissipation near a sonic wave.
         fallback=true;     ///< Try HLL when Roe cannot construct a usable fan or flux.

    /// @brief Sets up the solver on the host and validates the ratio of specific heats.
    /// @param g Finite ratio of specific heats greater than one.
    /// @param entropy Whether to enable the acoustic entropy fix.
    /// @param use_fallback Whether to try HLL with Davis bounds if Roe's fan or flux fails.
    explicit Roe(Parameter g,bool entropy=true,bool use_fallback=true)
        : gamma(g),entropy_fix(entropy),fallback(use_fallback) {
        mpi::require(std::isfinite(gamma) && gamma>Parameter{1},
                     "Roe: gamma must be finite and greater than one");
    }

    /// @brief Computes the numerical flux per unit area and reports whether HLL was used.
    /// @tparam R Scalar type of the states and result.
    /// @param l Prepared Euler state on the left side, consistent with gamma.
    /// @param r Prepared Euler state on the right side, consistent with gamma.
    /// @param n Unit normal pointing from left to right.
    /// @return Result containing the Roe (or fallback HLL) flux density and CFL speed, or a failure status.
    template<class R>
    KOKKOS_INLINE_FUNCTION Result<R> operator()(State<R> l,State<R> r,Vector<R> n) const {
        const R l_total_e=l.internal_energy+R{0.5}*l.velocity.norm2();
        const R r_total_e=r.internal_energy+R{0.5}*r.velocity.norm2();
        const flow::Conservative<R> cl{l.density,l.velocity*l.density,l.density*l_total_e};
        const flow::Conservative<R> cr{r.density,r.velocity*r.density,r.density*r_total_e};
        const auto status=detail::input_status(l,r,cl,cr,n);
        if(status!=Status::Success) return detail::failure<R>(status);
        const R g=static_cast<R>(gamma);
        const R p_over_rho_l=l.pressure/l.density,p_over_rho_r=r.pressure/r.density;
        const R tol=R{128}*(Kokkos::epsilon_v<R>+static_cast<R>(Kokkos::epsilon_v<Parameter>));
        if(!compatible(l,g,p_over_rho_l,tol)||!compatible(r,g,p_over_rho_r,tol))
            return detail::failure<R>(Status::IncompatibleModel);

        // Roe weights the velocity and total enthalpy by the square roots of the densities.
        const R rl=Kokkos::sqrt(l.density),rr=Kokkos::sqrt(r.density),inv_sum=R{1}/(rl+rr);
        const R wl=rl*inv_sum,wr=rr*inv_sum,rho=rl*rr;
        const auto u=l.velocity*wl+r.velocity*wr;
        const R hl=l_total_e+p_over_rho_l;
        const R hr=r_total_e+p_over_rho_r;
        const R h=wl*hl+wr*hr,un=u.dot(n),kinetic=R{0.5}*u.norm2();
        const R a2=(g-R{1})*(h-kinetic);
        if(!Kokkos::isfinite(a2)||!(a2>R{0})) return fail(l,r,n);

        // Split the jump into acoustic contributions from pressure and normal velocity,
        // a contact contribution from density, and shear contributions from tangential velocity.
        const R a=Kokkos::sqrt(a2),dp=r.pressure-l.pressure;
        const R inv_a2=R{1}/a2,inv_2a2=R{0.5}*inv_a2;
        const auto du=r.velocity-l.velocity;
        const R dun=du.dot(n),rho_a_dun=rho*a*dun;
        const R am=(dp-rho_a_dun)*inv_2a2,ap=(dp+rho_a_dun)*inv_2a2;
        const R ac=r.density-l.density-dp*inv_a2;
        const flow::Conservative<R> minus{am,(u-n*a)*am,(h-a*un)*am};
        const flow::Conservative<R> plus{ap,(u+n*a)*ap,(h+a*un)*ap};

        // Check density and internal energy in the two states just inside the acoustic waves.
        if(!positive(cl+minus)||!positive(cr-plus)) return fail(l,r,n);

        // The contact and both shear waves travel at the same speed, so group them in the flux.
        const R ul=l.velocity.dot(n),ur=r.velocity.dot(n);
        const R lm=acoustic(un-a,ul-l.sound_speed,ur-r.sound_speed);
        const R lp=acoustic(un+a,ul+l.sound_speed,ur+r.sound_speed),lc=Kokkos::abs(un);
        const auto du_tan=du-n*dun;
        const flow::Conservative<R> middle{ac,u*ac+du_tan*rho,
                                           kinetic*ac+rho*u.dot(du_tan)};
        const auto diss=wave_flux(minus,lm)+wave_flux(middle,lc)+wave_flux(plus,lp);
        const flow::Flux<R> fl{l.density*ul,cl.momentum*ul+n*l.pressure,(cl.total_energy_density+l.pressure)*ul};
        const flow::Flux<R> fr{r.density*ur,cr.momentum*ur+n*r.pressure,(cr.total_energy_density+r.pressure)*ur};
        const R max_speed=Kokkos::max(Kokkos::max(Kokkos::abs(ul)+l.sound_speed,Kokkos::abs(ur)+r.sound_speed),
                                      Kokkos::max(lm,lp));
        auto result=detail::finish((fl+fr-diss)*R{0.5},max_speed);
        return result.valid()?result:fail(l,r,n);
    }
private:
    /// @brief Compares values using a precomputed combined rounding tolerance.
    /// @tparam R Floating-point arithmetic type.
    /// @param x,y Finite values to compare.
    /// @param tol Combined relative rounding tolerance.
    /// @return True if x and y agree within tol.
    template<class R> KOKKOS_INLINE_FUNCTION static bool close(R x,R y,R tol) {
        return Kokkos::isfinite(x)&&Kokkos::isfinite(y)&&Kokkos::abs(x-y)<=
            tol*Kokkos::max(Kokkos::abs(x),Kokkos::abs(y));
    }

    /// @brief Checks the pressure and sound speed relations needed by the Roe linearization.
    /// @tparam R Floating-point arithmetic type.
    /// @param s Candidate Euler state.
    /// @param g Ratio of specific heats converted to R.
    /// @param p_over_rho Precomputed `s.pressure / s.density`.
    /// @param tol Precomputed combined relative rounding tolerance.
    /// @return True if pressure and sound speed match ideal-gas relations for g.
    template<class R> KOKKOS_INLINE_FUNCTION static bool compatible(State<R> s,R g,R p_over_rho,R tol) {
        return Kokkos::isfinite(g)&&g>R{1}&&close(s.pressure,(g-R{1})*s.density*s.internal_energy,tol)&&
            close(s.sound_speed*s.sound_speed,g*p_over_rho,tol);
    }

    /// @brief Checks finite densities, positive mass density and positive internal energy density.
    /// @tparam R Floating-point arithmetic type.
    /// @param q Intermediate conservative state to validate.
    /// @return True if q is finite with positive density and internal energy.
    template<class R> KOKKOS_INLINE_FUNCTION static bool positive(flow::Conservative<R> q)
    { return detail::finite(q)&&q.density>R{0}&&q.total_energy_density-R{0.5}*q.momentum.norm2()/q.density>R{0}; }

    /// @brief Computes |lambda| with optional Harten-type entropy smoothing near a sonic wave.
    /// @tparam R Floating-point arithmetic type.
    /// @param lambda Roe-averaged acoustic eigenvalue.
    /// @param left Left-state characteristic speed.
    /// @param right Right-state characteristic speed.
    /// @return Smoothed wave speed magnitude.
    template<class R> KOKKOS_INLINE_FUNCTION R acoustic(R lambda,R left,R right) const {
        const R value=Kokkos::abs(lambda);
        if(!entropy_fix) return value;
        // Use a smooth quadratic near zero when the acoustic wave spreads across the fan.
        const R width=Kokkos::max(R{0},Kokkos::max(lambda-left,right-lambda));
        return value<width?R{0.5}*(value*(value/width)+width):value;
    }

    /// @brief Invokes HLL fallback with Davis wave speeds when Roe rejects its fan or flux.
    /// @tparam R Floating-point arithmetic type.
    /// @param l Left Riemann state.
    /// @param r Right Riemann state.
    /// @param n Unit normal from left to right.
    /// @return Fallback HLL result or Status::InvalidFan when fallback is disabled.
    template<class R> KOKKOS_INLINE_FUNCTION Result<R> fail(State<R> l,State<R> r,Vector<R> n) const
    { return detail::hll_fallback(l,r,n,DavisSpeeds{},fallback); }
};

} // namespace krona::numerics::riemann
