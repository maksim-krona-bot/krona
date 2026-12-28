#include "cli.hpp"

namespace krona::apps::scalar_transport {

/// @brief Prints help without accessing files.
void usage(std::FILE* stream) noexcept {
    std::fputs("KRONA scalar convection-diffusion solver\n"
               "\n"
               "Usage:\n"
               "  mpirun -np N krona_scalar_transport <mesh.h5> <transport.toml> <bc.toml> [options]\n"
               "  krona_scalar_transport --help\n"
               "\n"
               "Options:\n"
               "  --field=<name>             Select a scalar (default: phi).\n"
               "  --outdir=<dir>             Override the HDF5 output directory from TOML.\n"
               "  -v, --verbose              Summary diagnostics.\n"
               "  -vv                        Step and iteration diagnostics.\n"
               "  -h, --help                 Show this help.\n"
               "  --                         End options; remaining arguments are paths.\n"
               "\n"
               "Named options also accept --option value.\n"
               "Use the MPI size that produced mesh.h5.\n",
               stream);
}

} // namespace krona::apps::scalar_transport
