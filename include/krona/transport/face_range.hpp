#pragma once

#include <krona/config.hpp>
#include <krona/mpi/error.hpp>

namespace krona::transport {

/// @brief Half-open interval of local face indices.
/// Inner-face calls accept faces between two owned cells and faces at MPI interfaces.
struct FaceRange {
    LocalIndex begin = 0; ///< First face to include.
    LocalIndex end = -1;  ///< First face to exclude. Use -1 to go through the last inner face.
};

/// @brief Resolves the open end and checks both bounds against the local inner-face count.
/// @param faces Requested interval. An end of -1 includes the remaining inner faces.
/// @param count Number of internal and MPI interface faces.
/// @return Explicit half-open face range, possibly empty.
[[nodiscard]] inline FaceRange checked_inner_range(FaceRange faces, LocalIndex count) {
    if (faces.end == -1) faces.end = count;
    mpi::require(faces.begin >= 0 && faces.end >= faces.begin && faces.end <= count,
                 "Transport: invalid inner face range");
    return faces;
}

} // namespace krona::transport
