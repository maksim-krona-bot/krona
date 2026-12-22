#pragma once

#include <krona/execution/types.hpp>
#include <krona/linalg/indices.hpp>

#include <Tpetra_Core.hpp>
#include <Tpetra_CrsGraph.hpp>
#include <Tpetra_CrsMatrix.hpp>
#include <Tpetra_BlockCrsMatrix.hpp>
#include <Tpetra_Map.hpp>
#include <Tpetra_MultiVector.hpp>
#include <Tpetra_Operator.hpp>
#include <Tpetra_Vector.hpp>
#include <Teuchos_DefaultMpiComm.hpp>

#include <type_traits>

#ifndef HAVE_TPETRA_INST_INT_LONG_LONG
#error "KRONA linalg requires Tpetra ETI for int/long long ordinals"
#endif
#if defined(KRONA_EXECUTION_SPACE_SERIAL) && !defined(HAVE_TPETRA_INST_SERIAL)
#error "Tpetra Serial ETI is missing"
#elif defined(KRONA_EXECUTION_SPACE_OPENMP) && !defined(HAVE_TPETRA_INST_OPENMP)
#error "Tpetra OpenMP ETI is missing"
#elif defined(KRONA_EXECUTION_SPACE_CUDA) && !defined(HAVE_TPETRA_INST_CUDA)
#error "Tpetra CUDA ETI is missing"
#elif defined(KRONA_EXECUTION_SPACE_HIP) && !defined(HAVE_TPETRA_INST_HIP)
#error "Tpetra HIP ETI is missing"
#endif

namespace krona::linalg { 

namespace detail {
/// @brief Always-false helper used to trigger a clear `static_assert` for unsupported execution spaces.
/// @tparam Exec Candidate Kokkos execution space.
template<class> inline constexpr bool unsupported_node = false;
/// @brief Maps a Kokkos execution space to its matching Tpetra node type.
/// @tparam Exec Kokkos execution space with an enabled Tpetra ETI.
template<class Exec> struct NativeNode {
    static_assert(unsupported_node<Exec>, "Enable Tpetra ETI for the requested execution space");
};
#ifdef HAVE_TPETRA_INST_SERIAL
/// @brief Tpetra node mapping for `Kokkos::Serial`.
template<> struct NativeNode<Kokkos::Serial> { using type = Tpetra::KokkosCompat::KokkosSerialWrapperNode; };
#endif
#ifdef HAVE_TPETRA_INST_OPENMP
/// @brief Tpetra node mapping for `Kokkos::OpenMP`.
template<> struct NativeNode<Kokkos::OpenMP> { using type = Tpetra::KokkosCompat::KokkosOpenMPWrapperNode; };
#endif
#ifdef HAVE_TPETRA_INST_CUDA
/// @brief Tpetra node mapping for `Kokkos::Cuda`.
template<> struct NativeNode<Kokkos::Cuda> { using type = Tpetra::KokkosCompat::KokkosCudaWrapperNode; };
#endif
#ifdef HAVE_TPETRA_INST_HIP
/// @brief Tpetra node mapping for `Kokkos::HIP`.
template<> struct NativeNode<Kokkos::HIP> { using type = Tpetra::KokkosCompat::KokkosHIPWrapperNode; };
#endif
} // namespace detail

/// @brief Tpetra map and graph type aliases shared across matrix scalar precisions.
/// @tparam Exec Kokkos execution space with a matching Tpetra explicit instantiation.
template<class Exec = execution::ExecutionSpace>
struct IndexTypes {
    using execution_space = Exec;                                            ///< Kokkos execution space.
    using local_ordinal_type = LocalOrdinal;                                 ///< Native local index type (`int`).
    using global_ordinal_type = GlobalOrdinal;                               ///< Native global ID type (`long long`).
    // Named nodes match Trilinos' ETI, including optional CUDA/HIP shared allocations.
    using node_type = typename detail::NativeNode<Exec>::type;               ///< Tpetra KokkosCompat node type matching `Exec`.
    using memory_space = typename node_type::memory_space;                   ///< Native memory space selected by Tpetra's node.
    // A map links local positions to global IDs. The graph records which columns each row uses.
    using map_type = Tpetra::Map<LocalOrdinal, GlobalOrdinal, node_type>;    ///< Tpetra row/column map type.
    using graph_type = Tpetra::CrsGraph<LocalOrdinal, GlobalOrdinal, node_type>; ///< Tpetra finalized CSR graph type.
};

/// @brief Native Tpetra matrix, vector, and operator type aliases for a given scalar and execution space.
/// @tparam Scalar Coefficient and vector precision (`float` or `double`, with matching Tpetra ETI).
/// @tparam Exec Kokkos execution space with a matching Tpetra explicit instantiation.
/// @details Tpetra uses `int` local indices and `long long` global IDs regardless of the mesh index widths.
template<class Scalar = SolverReal, class Exec = execution::ExecutionSpace>
struct Types : IndexTypes<Exec> {
    static_assert(std::is_same_v<Scalar, float> || std::is_same_v<Scalar, double>);
#ifndef HAVE_TPETRA_INST_FLOAT
    static_assert(!std::is_same_v<Scalar, float>, "Tpetra float ETI is missing");
#endif
#ifndef HAVE_TPETRA_INST_DOUBLE
    static_assert(!std::is_same_v<Scalar, double>, "Tpetra double ETI is missing");
#endif
    using scalar_type = Scalar;                                                          ///< Stored scalar precision.
    using node_type = typename IndexTypes<Exec>::node_type;                              ///< Tpetra KokkosCompat node type.
    using matrix_type = Tpetra::CrsMatrix<Scalar, LocalOrdinal, GlobalOrdinal, node_type>; ///< Native scalar CSR matrix type.
    using block_matrix_type = Tpetra::BlockCrsMatrix<Scalar, LocalOrdinal, GlobalOrdinal, node_type>; ///< Native fixed-block BSR matrix type.
    using vector_type = Tpetra::Vector<Scalar, LocalOrdinal, GlobalOrdinal, node_type>;  ///< Native single-column vector type.
    using multivector_type = Tpetra::MultiVector<Scalar, LocalOrdinal, GlobalOrdinal, node_type>; ///< Native multivector type used by Belos.
    using operator_type = Tpetra::Operator<Scalar, LocalOrdinal, GlobalOrdinal, node_type>; ///< Native linear operator interface.
};

} // namespace krona::linalg
