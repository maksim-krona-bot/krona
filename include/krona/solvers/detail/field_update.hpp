#pragma once

#include <krona/boundary/fill_gradient.hpp>
#include <krona/transport/detail/component_pack.hpp>

namespace krona::solvers::detail {

/// @brief Checks caller-owned value and derivative storage once at binding time.
/// @tparam Exec Execution space that reads and writes the fields.
/// @tparam Values Writable field or pack in component order.
/// @tparam Gradients Writable field or pack in component-major Cartesian order.
/// @param values Solution fields.
/// @param gradients Independent extended gradient fields.
/// @param size Number of local cells including ghosts plus the local boundary face count.
template<class Exec, class Values, class Gradients>
void validate_fields(const Values& values, const Gradients& gradients, std::size_t size) {
    const auto q = fields::pack(values);
    const auto g = fields::pack(gradients);
    static_assert(decltype(g)::components == 3 * decltype(q)::components);
    mpi::require(q.size() >= size && g.size() >= size, "Solver: values and gradients require boundary slots");
    transport::detail::validate_component_storage<Exec, true>(q, size);
    transport::detail::validate_component_storage<Exec, true>(g, size);
    transport::detail::reject_exact_alias(q, g);
}

/// @brief Publishes consistent accepted fields without changing any owned solution values.
/// @details Each solver supplies its own sample and derivative stages. The final fill reads
/// the current gradients after exchange. The caller controls the update time and BC model.
/// @tparam Exchange Halo exchange type shared by both stages.
/// @tparam Prepare Callable computing provisional samples and owned gradients.
/// @tparam Finish Callable filling the final face values and gradients.
/// @param values Exchange for the accepted primary variables.
/// @param gradients Exchange for their Cartesian derivatives.
/// @param prepare Owned gradient stage after the value exchange.
/// @param finish Boundary stage after the gradient exchange.
template<class Exchange, class Prepare, class Finish>
void update_fields(Exchange& values, Exchange& gradients, const Prepare& prepare, const Finish& finish) {
    values.exchange();
    prepare();
    gradients.exchange();
    finish();
}

} // namespace krona::solvers::detail
