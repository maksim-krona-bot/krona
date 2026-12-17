#pragma once

#include <krona/transport/detail/component_pack.hpp>
#include <krona/transport/transient/history.hpp>

namespace krona::transport::transient::detail {

/// @brief Checks that a rank-one view is accessible and covers the requested prefix.
/// @tparam Exec Execution space that will access the view.
/// @tparam View Rank-one Kokkos view, possibly strided.
/// @param view Borrowed storage descriptor.
/// @param count Number of entries needed from index zero.
template<class Exec, class View>
void validate_view(const View& view, std::size_t count) {
    static_assert(Kokkos::is_view<View>::value && View::rank == 1);
    static_assert(Kokkos::SpaceAccessibility<Exec, typename View::memory_space>::accessible);
    mpi::require(view.extent(0) >= count && (count == 0 || (view.data() && view.stride(0) > 0)),
                 "Transient: invalid component extent or storage");
}

/// @brief Selects the native scalar coefficients or BSR blocks of a matrix target.
/// @tparam Target Matrix assembly view exposing values or blocks.
/// @param target Writable matrix descriptor.
/// @return Native coefficient or block view.
template<class Target>
auto matrix_values(const Target& target) {
    if constexpr (requires { target.blocks; }) return target.blocks;
    else return target.values;
}

/// @brief Checks writable matrix storage and its owned-cell diagonal map.
/// @tparam Exec Execution space that will write the coefficients.
/// @tparam Components Number of equations and unknowns in each block.
/// @tparam Target Scalar or block matrix view with a diagonal-entry map.
/// @param target Matrix assembly descriptor.
/// @param count Number of owned cells whose diagonal entries will be updated.
template<class Exec, std::size_t Components, class Target>
void validate_matrix(const Target& target, std::size_t count) {
    const auto values = matrix_values(target);
    using View = std::remove_cv_t<decltype(values)>;
    static_assert(Kokkos::SpaceAccessibility<Exec, typename View::memory_space>::accessible);
    static_assert(std::is_floating_point_v<typename View::value_type>);
    if constexpr (View::rank == 1) {
        static_assert(Components == 1);
        validate_view<Exec>(values, values.extent(0));
    } else {
        static_assert(View::rank == 3);
        mpi::require(values.extent(1) == Components && values.extent(2) == Components &&
                         (values.extent(0) == 0 || values.data()),
                     "Transient: incompatible diagonal block dimensions or storage");
    }
    validate_view<Exec>(target.entries.diagonal, count);
    mpi::require(target.entries.diagonal.extent(0) == count, "Transient: incompatible diagonal entry map");
}

/// @brief Leaves storage validation for custom providers to their callers.
/// @tparam Exec Execution space that will read the multiplier.
/// @tparam Mass Custom or uniform provider without an array contract.
/// @param mass Multiplier provider.
/// @param count Number of owned cells.
template<class Exec, class Mass>
void validate_mass([[maybe_unused]] const Mass& mass, [[maybe_unused]] std::size_t count) {}

/// @brief Checks the view of cell masses or volumes.
/// @tparam Exec Execution space that will read the multiplier.
/// @tparam View View supplying one value per cell.
/// @param mass Array-backed multiplier provider.
/// @param count Number of owned cells.
template<class Exec, class View>
void validate_mass(const CellMass<View>& mass, std::size_t count) {
    if constexpr (Kokkos::is_view<View>::value) validate_view<Exec>(mass.values, count);
}

/// @brief Checks the arrays used by a density-volume multiplier.
/// @tparam Exec Execution space that will read the arrays.
/// @tparam Volumes View of the cell volumes.
/// @tparam Density Uniform density scalar or view of cell densities.
/// @param mass Provider multiplying density by volume.
/// @param count Number of owned cells.
template<class Exec, class Volumes, class Density>
void validate_mass(const DensityVolumeMass<Volumes, Density>& mass, std::size_t count) {
    validate_view<Exec>(mass.volumes, count);
    if constexpr (!std::is_arithmetic_v<Density>)
        validate_view<Exec>(mass.density, count);
}

/// @brief Ends the validation walk through accepted time levels.
/// @tparam Exec Execution space that will access the fields.
/// @tparam Components Number of field components.
/// @tparam Output Writable component pack for the RHS or residual.
/// @param history Empty history tail.
/// @param output Destination being checked against inputs.
/// @param count Number of owned cells.
template<class Exec, int Components, class Output>
void validate_history([[maybe_unused]] NoHistory history, [[maybe_unused]] const Output& output,
                      [[maybe_unused]] std::size_t count) {}

/// @brief Checks each accepted level's inputs and rejects exact output aliases.
/// @tparam Exec Execution space that will access the fields.
/// @tparam Components Number of field components.
/// @tparam Level Descriptor of the newest remaining level.
/// @tparam Tail Older accepted descriptors.
/// @tparam Output Writable component pack for the RHS or residual.
/// @param history Level and tail to validate.
/// @param output Destination being checked against inputs.
/// @param count Number of owned cells.
template<class Exec, int Components, class Level, class Tail, class Output>
void validate_history(const History<Level, Tail>& history, const Output& output, std::size_t count) {
    validate_mass<Exec>(history.level.mass, count);
    const auto field = fields::pack(history.level.field);
    transport::detail::validate_pack<Exec, Components, false>(field, count);
    if (count != 0) transport::detail::reject_exact_alias(field, output);
    validate_history<Exec, Components>(history.tail, output, count);
}

} // namespace krona::transport::transient::detail
