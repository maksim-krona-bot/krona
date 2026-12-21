#pragma once

#include <mpi.h>

#include <climits>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace krona::mpi {

static_assert(CHAR_BIT == 8, "KRONA MPI requires 8-bit bytes");

namespace detail {

/// @brief Prefers fixed-width MPI integer handles when `T` matches a standard exact-width alias.
/// @details Falls back to the fundamental MPI handle `native` if no exact-width type matches `T`.
/// @tparam T Unqualified fundamental integer type.
/// @param native Fundamental `MPI_Datatype` corresponding to `T`.
/// @return Canonical predefined `MPI_Datatype` handle.
template<class T>
[[nodiscard]] inline MPI_Datatype integer_datatype(MPI_Datatype native) noexcept {
#ifdef INT8_MAX
    if constexpr (std::same_as<T, std::int8_t>) {
        return MPI_INT8_T;
    }
#endif
#ifdef UINT8_MAX
    if constexpr (std::same_as<T, std::uint8_t>) {
        return MPI_UINT8_T;
    }
#endif
#ifdef INT16_MAX
    if constexpr (std::same_as<T, std::int16_t>) {
        return MPI_INT16_T;
    }
#endif
#ifdef UINT16_MAX
    if constexpr (std::same_as<T, std::uint16_t>) {
        return MPI_UINT16_T;
    }
#endif
#ifdef INT32_MAX
    if constexpr (std::same_as<T, std::int32_t>) {
        return MPI_INT32_T;
    }
#endif
#ifdef UINT32_MAX
    if constexpr (std::same_as<T, std::uint32_t>) {
        return MPI_UINT32_T;
    }
#endif
#ifdef INT64_MAX
    if constexpr (std::same_as<T, std::int64_t>) {
        return MPI_INT64_T;
    }
#endif
#ifdef UINT64_MAX
    if constexpr (std::same_as<T, std::uint64_t>) {
        return MPI_UINT64_T;
    }
#endif
    return native;
}

/// @brief Specializations map supported unqualified C++ types to predefined `MPI_Datatype` handles.
/// @details Integer specializations use fundamental types (never fixed-width aliases) to avoid duplicate
///          specializations on platforms where aliases share a fundamental type.
/// @tparam T Unqualified C++ scalar, `std::byte`, `bool`, or `std::complex` type.
template<class T>
struct datatype_map {};

// Integer specializations use fundamental types, never their aliases.
#define KRONA_MPI_DETAIL_MAP(cpp_type, mpi_expression)              \
    template<> struct datatype_map<cpp_type> {                     \
        [[nodiscard]] static MPI_Datatype get() noexcept           \
        {                                                         \
            return mpi_expression;                                \
        }                                                         \
    };

KRONA_MPI_DETAIL_MAP(char, MPI_CHAR)
KRONA_MPI_DETAIL_MAP(wchar_t, MPI_WCHAR)
KRONA_MPI_DETAIL_MAP(std::byte, MPI_BYTE)

KRONA_MPI_DETAIL_MAP(signed char, integer_datatype<signed char>(MPI_SIGNED_CHAR))
KRONA_MPI_DETAIL_MAP(unsigned char, integer_datatype<unsigned char>(MPI_UNSIGNED_CHAR))
KRONA_MPI_DETAIL_MAP(short, integer_datatype<short>(MPI_SHORT))
KRONA_MPI_DETAIL_MAP(unsigned short, integer_datatype<unsigned short>(MPI_UNSIGNED_SHORT))
KRONA_MPI_DETAIL_MAP(int, integer_datatype<int>(MPI_INT))
KRONA_MPI_DETAIL_MAP(unsigned int, integer_datatype<unsigned int>(MPI_UNSIGNED))
KRONA_MPI_DETAIL_MAP(long, integer_datatype<long>(MPI_LONG))
KRONA_MPI_DETAIL_MAP(unsigned long, integer_datatype<unsigned long>(MPI_UNSIGNED_LONG))
KRONA_MPI_DETAIL_MAP(long long, integer_datatype<long long>(MPI_LONG_LONG_INT))
KRONA_MPI_DETAIL_MAP(unsigned long long,
                     integer_datatype<unsigned long long>(MPI_UNSIGNED_LONG_LONG))

KRONA_MPI_DETAIL_MAP(float, MPI_FLOAT)
KRONA_MPI_DETAIL_MAP(double, MPI_DOUBLE)
KRONA_MPI_DETAIL_MAP(long double, MPI_LONG_DOUBLE)

#ifdef MPI_CXX_BOOL
KRONA_MPI_DETAIL_MAP(bool, MPI_CXX_BOOL)
#endif
#ifdef MPI_CXX_FLOAT_COMPLEX
KRONA_MPI_DETAIL_MAP(std::complex<float>, MPI_CXX_FLOAT_COMPLEX)
#endif
#ifdef MPI_CXX_DOUBLE_COMPLEX
KRONA_MPI_DETAIL_MAP(std::complex<double>, MPI_CXX_DOUBLE_COMPLEX)
#endif
#ifdef MPI_CXX_LONG_DOUBLE_COMPLEX
KRONA_MPI_DETAIL_MAP(std::complex<long double>, MPI_CXX_LONG_DOUBLE_COMPLEX)
#endif

#undef KRONA_MPI_DETAIL_MAP

} // namespace detail

/// @brief Types with a predefined `MPI_Datatype` mapping via `datatype<T>()`.
/// @details Strips top-level `const` and references; rejects `volatile` and unmapped types.
///          Supports `char`, `wchar_t`, `std::byte`, signed/unsigned integers, floating-point types,
///          and—when provided by the MPI header—`bool` and `std::complex` of `float`, `double`, or `long double`.
/// @tparam T Candidate value type (may be `const`- or reference-qualified).
template<class T>
concept MpiDatatype =
    !std::is_volatile_v<std::remove_reference_t<T>> &&
    requires {
        { detail::datatype_map<std::remove_cvref_t<T>>::get() } noexcept -> std::same_as<MPI_Datatype>;
    };

/// @brief Returns the predefined `MPI_Datatype` handle corresponding to `T`.
/// @details The returned handle is borrowed from MPI—never commit or free it.
///          Only pass it to MPI calls while MPI is active. Valid `MPI_Op` pairings are checked separately
///          (see `MpiReduction`).
/// @tparam T Type satisfying `MpiDatatype`.
/// @return Borrowed predefined `MPI_Datatype` handle.
template<MpiDatatype T>
[[nodiscard]] inline MPI_Datatype datatype() noexcept {
    return detail::datatype_map<std::remove_cvref_t<T>>::get();
}
 
} // namespace krona::mpi
