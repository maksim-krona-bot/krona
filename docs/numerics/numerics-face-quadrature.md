# Face quadrature

`<krona/numerics/face_quadrature/scheme.hpp>` defines `numerics::face_quadrature::Scheme`. The scalar and compressible solvers support `Centroid` and `Gauss`. SIMPLE uses `Centroid`.

`krona::numerics::face_quadrature` provides face-integration points and area weights for Kokkos kernels—either a single face-centroid point (`CentroidRule`) or higher-order triangle/quad rules built once on the host and uploaded to the device (`FaceQuadratureStorage` / `PreparedRule`).

Include `<krona/numerics/face_quadrature.hpp>` and link `krona::face_quadrature`.

| Header | Main API | Purpose |
| --- | --- | --- |
| `krona/numerics/face_quadrature/rule.hpp` | `Sample`, `Point`, `CentroidRule<Geometry>` | Point types and the 1-point centroid rule. |
| `krona/numerics/face_quadrature/host/mesh_rule.hpp` | `FaceQuadratureData`, `build_face_quadrature()` | Host builder generating CSR points/weights from `host::MeshPart`. |
| `krona/numerics/face_quadrature/storage.hpp` | `FaceQuadratureStorage<Exec>`, `PreparedRule<Space>` | Device storage and non-owning kernel view borrowing mesh normals. |

## Contents

- [1. Quick start](#1-quick-start)
- [2. Supported face rules and cut-face ordering](#2-supported-face-rules-and-cut-face-ordering)
- [3. Device rule interface](#3-device-rule-interface)
- [4. Validation, upload, and lifetime](#4-validation-upload-and-lifetime)

## 1. Quick start

```cpp
#include <krona/numerics/face_quadrature.hpp>

namespace fq = krona::numerics::face_quadrature;

// Setup (once per mesh / face ordering):
const fq::FaceQuadratureData host_data = fq::build_face_quadrature(host_mesh);
const fq::FaceQuadratureStorage storage(host_data, exec); // Uploads and fences.
const auto rule = storage.view(device_mesh.geometry);

// Inside a Kokkos kernel over local faces:
const std::size_t count = rule.point_count(face);
for (std::size_t slot = 0; slot < count; ++slot) {
    const fq::Point q = rule.point(face, slot);
    // Evaluate at face_centroid + q.offset with unit normal q.normal and weight q.weight.
}
```

For standard single-point face integration, construct `fq::CentroidRule{device_mesh.geometry}` instead—no host build or extra allocation needed.

The returned rule can also be passed directly to `reconstruction::QuadratureFaceChecks` (see [NUMERICS-RECONSTRUCTION.md](numerics-reconstruction.md#3-prepare-and-use-cell-factors)) or the Euler operator (see [TRANSPORT-EULER.md](../transport/transport-euler.md)).

## 2. Supported face rules and cut-face ordering

`build_face_quadrature(host_mesh)` builds one nonempty CSR row per local face in the mesh's existing face order:

| Face type | Points per face | Rule |
| --- | --- | --- |
| Triangle (`CellType::TRI`, 3 nodes) | **6** | Dunavant degree-4 rule (two symmetric 3-point orbits). |
| Parallelogram quad (`CellType::QUAD`, 4 nodes) | **4** | 2×2 tensor Gauss rule (bilinear term `mixed ≈ 0`). |
| General convex / warped quad (`CellType::QUAD`, 4 nodes) | **9** | 3×3 tensor Gauss rule (exact for quartics on planar quads). |

- **Offsets and weights:** `Sample::offset` is measured from `mesh.face_centroid_{x,y,z}` in `GeometryReal`. `Sample::weight` is the area weight including the surface Jacobian.
- **Warped quads:** weights project the bilinear area vector onto the canonical face normal (`area_vector / ||area_vector||`), preserving the mesh's flux area.
- **MPI cut-face consistency:** vertices are ordered starting at the node with the smallest `node_gid`, stepping toward the neighbor with the smaller `node_gid`. Both ranks sharing a partition face get identical `offset` and `weight` in every slot, even with reversed winding or different local node IDs.

**Required `host::MeshPart` fields:** `n_faces`, `n_nodes`, `node_gid`, `node_x/y/z`, `face_type`, `face_centroid_x/y/z`, `face_nodes_offsets`, and `face_nodes`.

## 3. Device rule interface

Both `CentroidRule` and `PreparedRule` are lightweight, copy-by-value kernel views exposing the same interface:

| Method | Return |
| --- | --- |
| `size()` | Number of local faces (`0` for an empty partition). |
| `point_count(face)` | Number of quadrature points on `face` (always `1` for `CentroidRule`). |
| `point(face, slot)` | `Point{offset, normal, weight}` (`offset` and `normal` are `math::Vector3<GeometryReal>`, `weight` is `GeometryReal`). |

- `CentroidRule{geometry}` borrows `face_area` and `face_normal_{x,y,z}`. It returns `offset = {0, 0, 0}`, the owner unit normal, and `weight = face_area(face)`.
- `PreparedRule<Space>` (from `storage.view(geometry)`) stores device `offsets` and `points` alongside borrowed `face_normal_{x,y,z}` views. Its `normal` is always the mesh's outward owner normal.

## 4. Validation, upload, and lifetime

- **Host build checks:** non-negative `n_faces` / `n_nodes`, consistent node/face array lengths, valid CSR `face_nodes_offsets`, triangle (3-node) or quad (4-node) faces only, positive finite area, non-folded quad Jacobian (`minimum >= -64*eps * area`), finite offsets, and strictly positive finite weights.
- **Upload behavior:** `FaceQuadratureStorage(data, exec)` validates that `data.offsets` is nonempty, starts at `0`, ends at `data.points.size()`, and is strictly increasing (at least one point per face). It uploads `"face_quadrature/offsets"` and `"face_quadrature/points"` and **fences `exec`** before returning, so `host_data` can be freed immediately.
- **Borrowed normals:** `storage.view(geometry)` checks that `geometry.face_normal_{x,y,z}` each have length equal to the face count. Keep both `storage` and the normal arrays alive until all kernels using the `PreparedRule` finish.
- **Empty meshes:** `n_faces == 0` is supported and produces a rule with `size() == 0`.
