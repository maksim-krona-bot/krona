#pragma once

#include <krona/linalg/vector.hpp>
#include <krona/fields/transfer.hpp>

namespace krona::linalg {

/// @brief Asynchronously packs the owned prefix of each input field into `vector` in cell-major order.
/// @details For a pack of `N` components, owned cell `i` maps to vector entries `[i*N, (i+1)*N)`.
///          Opens/joins an overwrite batch on `exec`; call `vector.commit()` before native use or freeing inputs.
/// @tparam Scalar Value type stored in `vector`.
/// @tparam Exec Kokkos execution space running the copy kernel.
/// @tparam Input Readable field view or `fields::ComponentPack` accessible from `Exec`.
/// @param vector Destination algebraic vector.
/// @param input Source field view or component pack.
/// @param exec Execution instance on which to queue the copy.
template<class Scalar, class Exec, class Input>
void copy_from_fields_async(Vector<Scalar, Exec>& vector, Input input, const Exec& exec = {}) {
    const auto values = vector.overwrite(exec);
    fields::copy_to_dofs_async(exec, input, Kokkos::subview(values, Kokkos::ALL(), 0));
}

/// @brief Asynchronously unpacks owned entries of `vector` into each destination field's owned prefix.
/// @details Preserves ghost/boundary tails. Destinations must not alias each other or `vector`.
///          Opens/joins a read batch on `exec`; call `vector.commit()` before switching instances or freeing buffers.
/// @tparam Scalar Value type stored in `vector`.
/// @tparam Exec Kokkos execution space running the copy kernel.
/// @tparam Output Writable field view or `fields::ComponentPack` accessible from `Exec`.
/// @param vector Source algebraic vector.
/// @param output Destination field view or component pack.
/// @param exec Execution instance on which to queue the copy.
template<class Scalar, class Exec, class Output>
void copy_to_fields_async(const Vector<Scalar, Exec>& vector, Output output, const Exec& exec = {}) {
    const auto values = vector.read(exec);
    fields::copy_from_dofs_async(exec, Kokkos::subview(values, Kokkos::ALL(), 0), output);
}

/// @brief Convenience overload packing multiple fields/components into `vector` asynchronously.
/// @tparam Scalar Value type stored in `vector`.
/// @tparam Exec Kokkos execution space running the copy kernel.
/// @tparam First First field or component view type.
/// @tparam Rest Remaining field or component view types (all sharing one memory space).
/// @param vector Destination algebraic vector.
/// @param exec Execution instance on which to queue the copy.
/// @param first First source field/component.
/// @param rest Remaining source fields/components.
template<class Scalar, class Exec, class First, class... Rest>
void copy_from_fields_async(Vector<Scalar, Exec>& vector, const Exec& exec, First first, Rest... rest)
{ copy_from_fields_async(vector, fields::pack(first, rest...), exec); }

/// @brief Convenience overload unpacking `vector` into multiple fields/components asynchronously.
/// @tparam Scalar Value type stored in `vector`.
/// @tparam Exec Kokkos execution space running the copy kernel.
/// @tparam First First writable field or component view type.
/// @tparam Rest Remaining writable field or component view types (all sharing one memory space).
/// @param vector Source algebraic vector.
/// @param exec Execution instance on which to queue the copy.
/// @param first First destination field/component.
/// @param rest Remaining destination fields/components.
template<class Scalar, class Exec, class First, class... Rest>
void copy_to_fields_async(const Vector<Scalar, Exec>& vector, const Exec& exec, First first, Rest... rest)
{ copy_to_fields_async(vector, fields::pack(first, rest...), exec); }

/// @brief Blocking counterpart to `copy_from_fields_async(vector, input, exec)`: submits and commits.
/// @tparam Scalar Value type stored in `vector`.
/// @tparam Exec Kokkos execution space running the copy kernel.
/// @tparam Input Readable field view or `fields::ComponentPack`.
/// @param vector Destination algebraic vector.
/// @param input Source field view or component pack.
/// @param exec Execution instance on which to run and fence the copy.
template<class Scalar, class Exec, class Input>
void copy_from_fields(Vector<Scalar, Exec>& vector, Input input, const Exec& exec = {})
{ copy_from_fields_async(vector, input, exec); vector.commit(); }

/// @brief Blocking counterpart to `copy_to_fields_async(vector, output, exec)`: submits and commits.
/// @tparam Scalar Value type stored in `vector`.
/// @tparam Exec Kokkos execution space running the copy kernel.
/// @tparam Output Writable field view or `fields::ComponentPack`.
/// @param vector Source algebraic vector.
/// @param output Destination field view or component pack.
/// @param exec Execution instance on which to run and fence the copy.
template<class Scalar, class Exec, class Output>
void copy_to_fields(const Vector<Scalar, Exec>& vector, Output output, const Exec& exec = {})
{ copy_to_fields_async(vector, output, exec); vector.commit(); }

/// @brief Blocking convenience overload packing multiple fields/components into `vector`.
/// @tparam Scalar Value type stored in `vector`.
/// @tparam Exec Kokkos execution space running the copy kernel.
/// @tparam First First field or component view type.
/// @tparam Rest Remaining field or component view types.
/// @param vector Destination algebraic vector.
/// @param exec Execution instance on which to run and fence the copy.
/// @param first First source field/component.
/// @param rest Remaining source fields/components.
template<class Scalar, class Exec, class First, class... Rest>
void copy_from_fields(Vector<Scalar, Exec>& vector, const Exec& exec, First first, Rest... rest)
{ copy_from_fields_async(vector, exec, first, rest...); vector.commit(); }

/// @brief Blocking convenience overload unpacking `vector` into multiple fields/components.
/// @tparam Scalar Value type stored in `vector`.
/// @tparam Exec Kokkos execution space running the copy kernel.
/// @tparam First First writable field or component view type.
/// @tparam Rest Remaining writable field or component view types.
/// @param vector Source algebraic vector.
/// @param exec Execution instance on which to run and fence the copy.
/// @param first First destination field/component.
/// @param rest Remaining destination fields/components.
template<class Scalar, class Exec, class First, class... Rest>
void copy_to_fields(const Vector<Scalar, Exec>& vector, const Exec& exec, First first, Rest... rest)
{ copy_to_fields_async(vector, exec, first, rest...); vector.commit(); }

/// @brief Asynchronously packs one field into `vector` in cell-major order (`cell * N + component`).
/// @tparam Scalar Value type stored in `vector`.
/// @tparam Exec Kokkos execution space running the copy kernel.
/// @tparam Field Readable field view type.
/// @param vector Destination algebraic vector.
/// @param field Source field view.
/// @param exec Execution instance on which to queue the copy.
template<class Scalar, class Exec, class Field>
void copy_from_field_async(Vector<Scalar, Exec>& vector, Field field, const Exec& exec = {})
{ copy_from_fields_async(vector, field, exec); }

/// @brief Asynchronously unpacks `vector` into one field in cell-major order (`cell * N + component`).
/// @tparam Scalar Value type stored in `vector`.
/// @tparam Exec Kokkos execution space running the copy kernel.
/// @tparam Field Writable field view type.
/// @param vector Source algebraic vector.
/// @param field Destination field view.
/// @param exec Execution instance on which to queue the copy.
template<class Scalar, class Exec, class Field>
void copy_to_field_async(const Vector<Scalar, Exec>& vector, Field field, const Exec& exec = {})
{ copy_to_fields_async(vector, field, exec); }

/// @brief Blocking counterpart to `copy_from_field_async()`: submits and commits `vector`.
/// @tparam Scalar Value type stored in `vector`.
/// @tparam Exec Kokkos execution space running the copy kernel.
/// @tparam Field Readable field view type.
/// @param vector Destination algebraic vector.
/// @param field Source field view.
/// @param exec Execution instance on which to run and fence the copy.
template<class Scalar, class Exec, class Field>
void copy_from_field(Vector<Scalar, Exec>& vector, Field field, const Exec& exec = {})
{ copy_from_fields(vector, field, exec); }

/// @brief Blocking counterpart to `copy_to_field_async()`: submits and commits `vector`.
/// @tparam Scalar Value type stored in `vector`.
/// @tparam Exec Kokkos execution space running the copy kernel.
/// @tparam Field Writable field view type.
/// @param vector Source algebraic vector.
/// @param field Destination field view.
/// @param exec Execution instance on which to run and fence the copy.
template<class Scalar, class Exec, class Field>
void copy_to_field(const Vector<Scalar, Exec>& vector, Field field, const Exec& exec = {})
{ copy_to_fields(vector, field, exec); }

} // namespace krona::linalg
