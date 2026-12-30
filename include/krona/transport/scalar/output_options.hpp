#pragma once

#include <filesystem>

namespace krona::transport::scalar {

/// @brief Controls where and when the application writes field snapshots.
struct OutputOptions {
    bool gradients = false;          ///< Include Cartesian gradients in field snapshots.
    std::filesystem::path directory; ///< Destination for HDF5 snapshots.
    int every = 0;                   ///< Accepted transient steps between snapshots. Zero writes only the final field.
};

} // namespace krona::transport::scalar
