#pragma once

#include <krona/boundary/context.hpp>
#include <krona/flow/primitive_fields.hpp>

namespace krona::boundary::physical {

using flow::NoTemperature;
using flow::PrimitiveViews;
using flow::primitive_components;
using flow::primitive_views;

/// @brief Adapts primitive fields so the manager can use the owner cell as its interior state.
/// @tparam Views Primitive component binding with a read() method.
template<class Views>
struct OwnerReader {
    Views fields; ///< Borrowed primitive views indexed by owned cell ID.
    
    /// @brief Checks enough field entries are readable for all owned cells.
    /// @tparam Exec Execution space that will read the fields.
    /// @param count Number of owned cells.
    template<class Exec>
    void validate(std::size_t count) const { fields.template validate<Exec>(count); }

    /// @brief Reads the adjacent owned cell's primitive state.
    /// @tparam Real Floating-point type of the face context and state.
    /// @tparam Condition Current patch condition, accepted to match the manager's reader interface.
    /// @param c Face context supplying the owner cell ID.
    /// @return Primitive state at c.owner cast to Real.
    template<class Real,class Condition>
    KOKKOS_INLINE_FUNCTION auto operator()(const FaceContext<Real>& c,const Condition&) const
    { return fields.template read<Real>(static_cast<std::size_t>(c.owner)); }
};

} // namespace krona::boundary::physical
