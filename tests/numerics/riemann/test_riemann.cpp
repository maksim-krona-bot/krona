#include <harness/runner.hpp>
#include <krona/flow/flux.hpp>
#include <krona/numerics/riemann/flux.hpp>
#include <array>
#include <vector>

namespace r = krona::numerics::riemann;
namespace flow = krona::flow;
using krona::test::check;
using krona::test::near;
using krona::test::Exec;

/// @brief Builds an ideal-gas state from density, velocity and pressure.
/// @tparam R Scalar arithmetic type.
/// @param rho Density.
/// @param u Velocity x-component.
/// @param p Static pressure.
/// @param v Velocity y-component.
/// @param w Velocity z-component.
/// @return Constructed ideal-gas Riemann state.
template<class R> auto state(R rho,R u,R p,R v=0,R w=0)
{ return r::ideal_gas_from_rhop(krona::thermodynamics::IdealGas<R>{},rho,r::Vector<R>{u,v,w},p); }

/// @brief Compares every conservative flux component against a reference.
/// @tparam R Scalar arithmetic type.
/// @param a Computed flux.
/// @param b Reference flux.
/// @param tol Absolute tolerance per component.
template<class R> void compare(krona::flow::Flux<R> a,krona::flow::Flux<R> b,R tol)
{
    near(a.mass,b.mass,tol,"mass flux"); near(a.energy,b.energy,tol,"energy flux");
    near(a.momentum.x,b.momentum.x,tol,"x momentum");
    near(a.momentum.y,b.momentum.y,tol,"y momentum");
    near(a.momentum.z,b.momentum.z,tol,"z momentum");
}

/// @brief Checks consistency, orientation, rotation, area scaling and invalid inputs.
/// @tparam R Scalar arithmetic type.
/// @tparam Solver Riemann solver functor type.
/// @param solver Riemann solver instance under test.
template<class R,class Solver> void invariants(Solver solver)
{ 
    const R tol=R{512}*Kokkos::epsilon_v<R>;
    const auto l=state<R>(R{1},static_cast<R>(0.3),R{1},static_cast<R>(0.2),static_cast<R>(-0.1));
    const auto q=state<R>(static_cast<R>(0.4),static_cast<R>(-0.2),static_cast<R>(0.3),static_cast<R>(-0.3),static_cast<R>(0.4));
    const r::Vector<R> n{static_cast<R>(0.6),static_cast<R>(0.8),0};

    // Equal states recover physical flux; swapping states and normal reverses its sign.
    const auto same=solver(l,l,n),forward=solver(l,q,n),reverse=solver(q,l,-n);
    check(same.valid()&&forward.valid()&&reverse.valid(),"valid fluxes");
    compare(same.flux,r::physical_flux(l,n),tol);
    compare(forward.flux,reverse.flux*R{-1},tol);

    // Rotate states and normal together; only the momentum flux vector rotates.
    auto rotate=[](r::Vector<R> v){return r::Vector<R>{v.z,v.x,v.y};};
    auto lr=l,qr=q; lr.velocity=rotate(l.velocity);qr.velocity=rotate(q.velocity);
    auto rotated=solver(lr,qr,rotate(n));auto expected=forward.flux;expected.momentum=rotate(expected.momentum);
    compare(rotated.flux,expected,tol);

    // Face area scales integrated flux but must not scale the reported wave speed.
    const auto area=r::integrated_flux(solver,l,q,n*R{3});
    compare(area.flux,forward.flux*R{3},tol*R{3});
    near(area.max_signal_speed,forward.max_signal_speed,tol,"area does not scale speed");
    check(!solver(l,q,r::Vector<R>{2,0,0}).valid(),"nonunit normal rejected");
    auto bad=l;bad.density=0;check(!solver(bad,q,n).valid(),"invalid density rejected");
}

/// @brief Applies shared flux invariants to all four solvers in float and double.
void consistency(const Exec&)
{
    invariants<double>(r::Rusanov{});invariants<double>(r::Hll<>{});
    invariants<double>(r::Hllc<>{});invariants<double>(r::Roe{1.4});
    invariants<float>(r::Rusanov{});invariants<float>(r::Hll<>{});
    invariants<float>(r::Hllc<>{});invariants<float>(r::Roe{1.4f});
}

/// @brief Checks stationary/moving contacts, tangential jumps and an exact stationary shock.
void contacts(const Exec&)
{
    // A contact carries density and tangential jumps while pressure and normal speed agree.
    for(double u: {0.,0.7,-0.7}) {
        const auto l=state(1.,u,1.,0.3,-0.2),q=state(2.,u,1.,-0.4,0.8);
        const auto exact=r::physical_flux(u>=0?l:q,r::Vector<double>{1,0,0});
        compare(r::Hllc<>{}(l,q,{1,0,0}).flux,exact,1.e-12);
        compare(r::Roe{1.4}(l,q,{1,0,0}).flux,exact,1.e-12);
    }

    // These shock states have the same exact mass, momentum and energy flux.
    const auto l=state(1.,2.,1.),q=state(24./11.,11./12.,19./6.);
    compare(r::Roe{1.4}(l,q,{1,0,0}).flux,krona::flow::Flux<double>{2.,{5.,0,0},11.},1.e-12);
}

/// @brief Supplies reversed wave bounds to exercise invalid-fan diagnostics.
struct InvalidSpeeds {
    /// @brief Returns a lower bound larger than the upper bound.
    /// @tparam R Scalar arithmetic type.
    /// @return Inverted wave speed bounds `{1, -1}`.
    template<class R> KOKKOS_INLINE_FUNCTION r::WaveSpeeds<R> operator()(r::State<R>,r::State<R>,r::Vector<R>)const
    {return {R{1},R{-1}};}
};

/// @brief Checks rarefaction fallback, strict rejection, EOS mismatch and Roe's entropy fix.
void fallback(const Exec&)
{
    const auto l=state(1.,-2.,0.4),q=state(1.,2.,0.4);

    // HLL supplies the reference fallback flux for this strong rarefaction.
    const auto h=r::Hll<>{}(l,q,{1,0,0});
    const auto c=r::Hllc<>{}(l,q,{1,0,0}),roe=r::Roe{1.4}(l,q,{1,0,0});
    check(c.used_fallback()&&roe.used_fallback(),"rarefaction fallback reported");
    compare(c.flux,h.flux,1.e-12);compare(roe.flux,h.flux,1.e-12);
    check(!r::Hllc<>{r::DavisSpeeds{},false}(l,q,{1,0,0}).valid(),"strict HLLC");
    check(!r::Roe{1.4,true,false}(l,q,{1,0,0}).valid(),"strict Roe");

    // Invalid model data and wave bounds must retain their specific failure statuses.
    auto incompatible=l;incompatible.internal_energy+=10;
    check(r::Roe{1.4}(incompatible,q,{1,0,0}).status==r::Status::IncompatibleModel,"EOS mismatch");
    check(r::Hll<InvalidSpeeds>{}(l,q,{1,0,0}).status==r::Status::InvalidFan,"invalid HLL bounds");
    check(r::Hllc<InvalidSpeeds>{}(l,q,{1,0,0}).status==r::Status::InvalidFan,"invalid HLLC bounds");
    check(!r::integrated_flux(r::Rusanov{},l,q,r::Vector<double>{}).valid(),"zero area rejected");

    // This admissible transonic fan activates the acoustic entropy correction directly.
    const auto tl=state(1.,0.8,1.),tr=state(1.,1.6,1.);
    const auto fixed=r::Roe{1.4}(tl,tr,{1,0,0}),raw=r::Roe{1.4,false}(tl,tr,{1,0,0});
    check(fixed.valid()&&raw.valid()&&!fixed.used_fallback(),"entropy-fix fan is admissible");
    check(std::abs(fixed.flux.mass-raw.flux.mass)>1.e-4,"acoustic entropy correction is active");
}

/// @brief Checks EOS conversion and the different energy-reference contracts of HLLC and Roe.
void eos(const Exec&)
{
    const krona::thermodynamics::IdealGas<double> gas{};
    const auto q=r::from_pT(gas,101325.,300.,r::Vector<double>{12.,-2.,1.});
    const auto back=r::from_conservative(gas,r::conservative(q));
    near(back.pressure,q.pressure,1.e-9,"EOS round trip pressure");
    near(back.density,q.density,1.e-14,"EOS round trip density");

    // A shifted energy reference is allowed by HLLC but violates Roe's ideal-gas model.
    auto shifted=q;shifted.internal_energy-=1.e6;
    check(r::Hllc<>{}(shifted,shifted,{1,0,0}).valid(),"general energy reference allowed");
    check(r::Roe{1.4}(shifted,shifted,{1,0,0}).status==r::Status::IncompatibleModel,"Roe energy reference restriction");
}

/// @brief Evaluates identical-state fluxes inside a Kokkos kernel.
/// @tparam R Scalar arithmetic type.
/// @tparam Solver Riemann solver functor type.
/// @tparam Output Writable device view of `r::Result<R>`.
template<class R,class Solver,class Output>
struct Batch {
    Solver solver; ///< Solver functor evaluated at each index.
    Output out;    ///< Device output view receiving flux results.

    /// @brief Writes one flux result with an analytically known mass flux.
    /// @param i Work-item index.
    KOKKOS_INLINE_FUNCTION void operator()(int i)const
    {
        const r::State<R> q{R{1},{static_cast<R>(0.5),static_cast<R>(0.2),0},R{1},static_cast<R>(2.5),Kokkos::sqrt(static_cast<R>(1.4))};
        out(i)=solver(q,q,r::Vector<R>{1,0,0});
    }
};

/// @brief Runs a solver batch and checks status and mass flux after kernel completion.
/// @tparam R Scalar arithmetic type.
/// @tparam Solver Riemann solver functor type.
/// @param exec Execution-space instance running the batch kernel.
/// @param solver Riemann solver instance under test.
template<class R,class Solver> void launch(const Exec& exec,Solver solver)
{
    using View=Kokkos::View<r::Result<R>*,typename Exec::memory_space>;
    View output("flux",37);
    krona::test::complete(exec,[&]{Kokkos::parallel_for("riemann/batch",Kokkos::RangePolicy<Exec>(exec,0,37),
        Batch<R,Solver,View>{solver,output});});
    auto host=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},output);
    for(int i=0;i<37;++i){check(host(i).valid(),"device status");near(host(i).flux.mass,static_cast<R>(0.5),static_cast<R>(1.e-6),"device flux");}
}

/// @brief Exercises device-callable solvers with float and double arithmetic.
/// @param exec Execution-space instance running the batch kernels.
void device(const Exec& exec)
{
    launch<double>(exec,r::Rusanov{});launch<double>(exec,r::Hll<>{});
    launch<double>(exec,r::Hllc<>{});launch<double>(exec,r::Roe{1.4});
    launch<float>(exec,r::Rusanov{});launch<float>(exec,r::Hllc<>{});launch<float>(exec,r::Roe{1.4f});
}

/// @brief Samples exact Sod density using an independently known star pressure and velocity.
/// @param x Spatial coordinate in `[0, 1]`.
/// @param t Simulation time (`t > 0`).
/// @return Exact Sod density at `(x, t)`.
double exact_sod(double x,double t)
{
    constexpr double p=0.30313017805064685,u=0.9274526200489499,g=1.4;
    const double s=(x-0.5)/t,a=std::sqrt(g),astar=a*std::pow(p,(g-1)/(2*g));
    if(s<-a)return 1.;
    if(s<u-astar)return std::pow((2/(g+1)+(g-1)/(g+1)*(-s)/a),2/(g-1));
    if(s<u)return std::pow(p,1/g);
    const double shock=std::sqrt((g+1)/2*(p/0.125)+(g-1)/2*(0.1/0.125));
    if(s<shock)return 0.125*((p/0.1)+(g-1)/(g+1))/((g-1)/(g+1)*(p/0.1)+1);
    return 0.125;
}

/// @brief Evolves a Sod tube and checks positivity, density error and global conservation.
/// @tparam Solver Riemann solver functor type.
/// @param solver Riemann solver instance under test.
template<class Solver> void sod_run(Solver solver)
{
    constexpr int count=240;const double dx=1./count;
    std::vector<flow::Conservative<double>> q(count),next(count);
    std::vector<krona::flow::Flux<double>> flux(count+1);
    for(int i=0;i<count;++i)q[i]=r::conservative(i<count/2?state(1.,0.,1.):state(0.125,0.,0.1));
    const auto initial=q;double t=0; krona::flow::Flux<double> boundary{};
    const krona::thermodynamics::IdealGas<double> gas{};

    // Use face wave speeds for the CFL step and update cells by conservative flux differences.
    while(t<0.15){double speed=0;
        for(int f=0;f<=count;++f){const auto l=r::from_conservative(gas,q[f==0?0:f-1]);
            const auto rr=r::from_conservative(gas,q[f==count?count-1:f]);
            const auto result=solver(l,rr,r::Vector<double>{1,0,0});check(result.valid(),"Sod flux valid");
            flux[f]=result.flux;speed=std::max(speed,result.max_signal_speed);}
        const double dt=std::min(0.3*dx/speed,0.15-t);
        for(int i=0;i<count;++i){
            const auto transfer=(flux[i+1]-flux[i])*(dt/dx);
            next[i]=q[i]-flow::Conservative<double>{transfer.mass,transfer.momentum,transfer.energy};
            check(r::detail::valid(r::from_conservative(gas,next[i])),"positive Sod state");}
        boundary=boundary+(flux[count]-flux[0])*dt;q.swap(next);t+=dt;
    }

    // Account for boundary transport when comparing total conserved quantities.
    double error=0;flow::Conservative<double> change{};
    for(int i=0;i<count;++i){error+=dx*std::abs(q[i].density-exact_sod((i+0.5)*dx,t));change=change+(q[i]-initial[i])*dx;}
    check(error<0.025,"Sod density L1 error");
    const auto balance=change+flow::Conservative<double>{boundary.mass,boundary.momentum,boundary.energy};
    near(balance.density,0.,2.e-13,"total mass balance");
    near(balance.momentum.x,0.,2.e-13,"total x momentum balance");
    near(balance.momentum.y,0.,2.e-13,"total y momentum balance");
    near(balance.momentum.z,0.,2.e-13,"total z momentum balance");
    near(balance.total_energy_density,0.,2.e-13,"total energy balance");
}

/// @brief Runs the Sod accuracy and conservation checks for all four solvers.
void sod(const Exec&){sod_run(r::Rusanov{});sod_run(r::Hll<>{});sod_run(r::Hllc<>{});sod_run(r::Roe{1.4});}

/// @brief Runs the selected flux case or the isolated invalid-gamma contract check.
/// @param argc Argument count passed from the runtime.
/// @param argv Argument vector passed from the runtime.
/// @return Exit code reported by the test harness.
int main(int argc,char**argv)
{
    // Keep the fatal case out of the default run of the successful cases.
    if (argc == 2 && std::string_view{argv[1]} == "reject_gamma") {
        const std::array cases{krona::test::Case{"reject_gamma", [](const Exec&) {
            (void)r::Roe{1.};
        }}};
        return krona::test::run(argc,argv,"numerics.riemann",cases);
    }
    const std::array cases{krona::test::Case{"consistency",consistency},krona::test::Case{"contacts",contacts},
        krona::test::Case{"fallback",fallback},krona::test::Case{"eos",eos},
        krona::test::Case{"device",device},krona::test::Case{"sod",sod}};
    return krona::test::run(argc,argv,"numerics.riemann",cases);
}
