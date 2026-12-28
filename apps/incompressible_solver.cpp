#include "incompressible_solver/driver.hpp"

#include <krona/mpi/runtime.hpp>

/// @brief Owns MPI while the SIMPLE driver executes collectively.
/// @param argc Argument count including the program name.
/// @param argv Original command-line arguments.
/// @return Process exit status.
int main(int argc, char** argv) {
    krona::mpi::Runtime runtime{argc, argv, krona::mpi::ThreadLevel::funneled};
    auto communicator = krona::mpi::Comm::duplicate(krona::mpi::CommView::world());
    return krona::apps::incompressible_solver::run(argc, argv, communicator.view());
}
