#include <harness/runner.hpp>

#include <krona/linalg/runtime.hpp>
#include <krona/mpi/context.hpp>

/// @brief Checks startup and shutdown when the application owns MPI and the algebra runtime starts Kokkos.
/// @param argc Argument count passed from the runtime.
/// @param argv Argument vector passed from the runtime.
/// @return `EXIT_SUCCESS` when ownership invariants hold across runtime creation and destruction.
int main(int argc, char** argv)
{
    const krona::mpi::Runtime mpi(argc, argv);
    return krona::mpi::guarded([&] {
        krona::test::check(!Kokkos::is_initialized(), "test: Kokkos was already initialized");
        {
            const krona::linalg::Runtime algebra(krona::mpi::CommView::world());
            krona::test::check(Kokkos::is_initialized(), "test: the algebra runtime did not start Kokkos");
        }
        krona::test::check(Kokkos::is_finalized(), "test: the algebra runtime did not finalize owned Kokkos");
        krona::test::check(krona::mpi::is_active(), "test: the algebra runtime finalized borrowed MPI");
        return 0;
    });
}
