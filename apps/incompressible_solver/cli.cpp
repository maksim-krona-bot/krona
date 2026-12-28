#include "cli.hpp"

namespace krona::apps::incompressible_solver {

void usage(std::FILE* stream) noexcept {
    std::fprintf(stream, "KRONA steady and transient incompressible flow solver\n\n"
        "Usage:\n  mpirun -np N %s <mesh.h5> <flow.toml> <bc.toml> [options]\n  %s --help\n\n",
        program, program);
    std::fputs("Options:\n"
               "  --outdir=<dir>             Override the HDF5 output directory from TOML.\n"
               "  -v, --verbose              Summary diagnostics.\n"
               "  -vv                        SIMPLE iteration diagnostics.\n"
               "  -h, --help                 Show this help.\n"
               "  --                         End options; remaining arguments are paths.\n"
               "\n"
               "Named options also accept --option value.\n"
               "Use the MPI size that produced mesh.h5.\n",
               stream);
}

} // namespace krona::apps::incompressible_solver
