# KRONA Mesh Generator

Define a mesh in TOML and write it to a three-dimensional CGNS file with `HEXA_8` volume cells and `QUAD_4` boundary elements.

Four geometry modes are available:

| Mode | Top-level sections | When to use it |
|---|---|---|
| 3D macro blocks (default) | `[mesh]`, `[[blocks]]`, optional `[[edges]]`, `[[faces]]`, `[[boundaries]]` | General multi-block meshes, straight or curved |
| 2D extrusion | `[mesh]`, `[[blocks]]`, `[extrude]`, optional `[[edges]]`, `[[boundaries]]` | Sweeping a 2D quad profile along a straight vector |
| 2D revolution | `[mesh]`, `[[blocks]]`, `[revolve]`, optional `[[edges]]`, `[[boundaries]]` | Axisymmetric sectors or full 360° bodies off the axis |
| O-grid primitives | optional `[mesh]`, `[[primitives]]` | Cylinders, frustums, pipes, spheres, and objects in boxes |

`[extrude]`, `[revolve]`, and `[[primitives]]` are mutually exclusive. All three expand into standard 3D macro blocks, edges, faces, and boundaries before validation and topology construction.

## Contents

- [1. Complete example: unit cube](#1-complete-example-unit-cube)
- [2. Configuration fields](#2-configuration-fields)
- [3. Vertex order, local axes, and faces](#3-vertex-order-local-axes-and-faces)
- [4. Cell spacing: grading](#4-cell-spacing-grading)
- [5. Connecting multiple blocks](#5-connecting-multiple-blocks)
- [6. Curved edges and face surfaces](#6-curved-edges-and-face-surfaces)
- [7. Extruding and revolving 2D profiles](#7-extruding-and-revolving-2d-profiles)
- [8. Built-in O-grid primitives](#8-built-in-o-grid-primitives)
- [9. Contracts and limitations](#9-contracts-and-limitations)
- [10. CGNS output](#10-cgns-output)
- [11. Fixing configuration errors](#11-fixing-configuration-errors)
- [12. Module API and execution](#12-module-api-and-execution)

## 1. Complete example: unit cube

This configuration describes `0 <= x, y, z <= 1`. It produces **10 × 8 × 6 = 480 cells** and **11 × 9 × 7 = 693 nodes**, with a separate patch for each side.

```text
   v7 ---------- v6
  /|            /|
 / |           / |
v4 ---------- v5 |
|  |          |  |
|  v3 --------|- v2
| /           | /
|/            |/
v0 ---------- v1

Local axes: xi = v0 -> v1, eta = v0 -> v3, zeta = v0 -> v4.
For this cube, they coincide with +x, +y, and +z.
```

```toml
[mesh]
name = "Unit cube"
scale = 1.0
vertices = [
    [0.0, 0.0, 0.0], # 0
    [1.0, 0.0, 0.0], # 1
    [1.0, 1.0, 0.0], # 2
    [0.0, 1.0, 0.0], # 3
    [0.0, 0.0, 1.0], # 4
    [1.0, 0.0, 1.0], # 5
    [1.0, 1.0, 1.0], # 6
    [0.0, 1.0, 1.0], # 7
]

[[blocks]]
name = "cube"
vertices = [0, 1, 2, 3, 4, 5, 6, 7]
cells = [10, 8, 6]
# Omitting grading_type and grading gives uniform spacing.

[[boundaries]]
name = "bottom"
faces = [[0, 3, 2, 1]]

[[boundaries]]
name = "front"
faces = [[0, 1, 5, 4]]

[[boundaries]]
name = "right"
faces = [[1, 2, 6, 5]]

[[boundaries]]
name = "back"
faces = [[2, 3, 7, 6]]

[[boundaries]]
name = "left"
faces = [[3, 0, 4, 7]]

[[boundaries]]
name = "top"
faces = [[4, 5, 6, 7]]
```

Change `mesh.vertices` to change the shape or dimensions. Change `cells` to change the resolution. Add `grading_type` and `grading` to a block to control its spacing.

## 2. Configuration fields

The allowed top-level sections are `[mesh]`, `[[blocks]]`, `[[edges]]`, `[[faces]]`, `[[boundaries]]`, `[extrude]`, `[revolve]`, and `[[primitives]]` (see the mode table above for valid combinations). Unknown keys and incorrect value types are errors. Type names (`grading_type`, curve `type`, surface `type`, primitive `type`) are case-sensitive and lowercase.

Sections `[[edges]]` and `[[faces]]` are covered in [Section 6](#6-curved-edges-and-face-surfaces); `[extrude]` and `[revolve]` in [Section 7](#7-extruding-and-revolving-2d-profiles); `[[primitives]]` in [Section 8](#8-built-in-o-grid-primitives).

### `[mesh]`: shared geometry

| Field | Meaning | Required / default |
|---|---|---|
| `name` | Diagnostic name; does not set the output filename or CGNS zone name | Optional; `"Mesh"` |
| `scale` | Multiplier applied to every coordinate and length: `p = scale × p_input`. Must be finite and strictly positive | Optional; `1.0` |
| `vertices` | Nonempty array of points `[x, y, z]` (`[x, y]` is also accepted in `[extrude]`/`[revolve]` modes). Coordinates must be numeric and finite before and after scaling | Required in block and sweep modes; disallowed in `[[primitives]]` mode |

In `[[primitives]]` mode, `[mesh]` itself is optional and accepts only `name` and `scale`. Direction vectors (`axis`, `normal`) are never multiplied by `scale`.

A vertex index is its position in `mesh.vertices`, **starting at 0**. Every block, edge curve, face surface, and boundary patch refers to this shared list. 

`scale = 0.001` converts coordinates specified in millimetres to metres.

### `[[blocks]]`: one volume block

Repeat this section for each block. At least one block is required (except in `[[primitives]]` mode).

| Field | Meaning | Required / default |
|---|---|---|
| `name` | Diagnostic name | Optional; `"block_0"`, `"block_1"`, … |
| `vertices` | Exactly 8 distinct indices into `mesh.vertices`, in `HEXA_8` order | Required |
| `cells` | Exactly 3 positive integers `[N_xi, N_eta, N_zeta]`: cell counts along the local axes | Required |
| `grading_type` | Exactly 3 strings: one spacing type per local axis | Optional; `["uniform", "uniform", "uniform"]` |
| `grading` | Exactly 3 finite numbers: parameters for the corresponding spacing types | Optional; `[1.0, 1.0, 1.0]` |
| `grading_shift` | Exactly 3 finite numbers: inflection shifts for shifted tanh types | Optional; `[1.0, 1.0, 1.0]` |

`cells = [10, 8, 6]` means 480 cells. An isolated block has `(10 + 1) × (8 + 1) × (6 + 1)` nodes. Shared nodes between blocks are counted once.

Counts and indices must be TOML integers: `10` is valid; `10.0` is not. Every axis needs at least one cell. In `[extrude]` and `[revolve]` modes, `[[blocks]]` describes 2D quads with 4 vertices and 2-element `cells`/`grading*` arrays (see [Section 7](#7-extruding-and-revolving-2d-profiles)).

### `[[boundaries]]`: one boundary patch

Repeat this section for each patch. One patch may contain several outer faces from different blocks. In `[extrude]` and `[revolve]` modes, use `edges` instead of `faces` (see [Section 7](#7-extruding-and-revolving-2d-profiles)).

| Field | Meaning | Required / default |
|---|---|---|
| `name` | Unique patch name, also used in CGNS | Optional; `"patch_0"`, `"patch_1"`, … |
| `faces` | Nonempty array of faces. Each face contains 4 distinct indices into `mesh.vertices`, ordered around its perimeter | Required for each patch |

Patch names must occupy **1–32 UTF-8 bytes**, contain neither `/` nor a null character, and differ from `.` and `..`. The names `Volume_HEXA`, `GridCoordinates`, `ZoneBC`, and `ZoneType` are reserved. All patch names, including automatically assigned names, must be unique.

Boundary patches are optional. **All unlisted outer macro faces are collected into one automatic patch**, normally named `patch_automatic`. Its faces are written as outward-oriented `QUAD_4` elements with a matching `BC_t` entry, just like an explicit patch.

- If all outer faces are assigned explicitly, no automatic patch is created and no warning is printed.
- If `boundaries` is omitted entirely, the automatic patch contains the whole outer boundary.
- **Internal block interfaces are excluded.**
- If `patch_automatic` is already an explicit patch name, the generator uses the first unused name from `patch_automatic_1`, `patch_automatic_2`, and so on. Explicit patches are kept separate.
- Rank 0 of the supplied communicator prints one warning with the number of added macro faces, boundary quads, and the chosen patch name. Other ranks print no such warning.

For the cube in Section 1, removing all `[[boundaries]]` sections produces one automatic patch containing all 6 outer macro faces and 376 boundary quads:

```text
[KRONA warning] 6 unassigned outer macro face(s) (376 boundary quads) were added to patch 'patch_automatic'.
```

Automatic assignment supplies a named boundary group. Assign its physical boundary conditions in the solver, or add explicit patches to distinguish its faces.

## 3. Vertex order, local axes, and faces

A position in `blocks.vertices` is a **local vertex number**. The value at that position is an **index into the shared vertex list**. For example, in `[1, 8, 9, 2, 5, 11, 10, 6]`, local vertex 0 is shared vertex 1.

The eight local positions follow this order:

| Local vertex | xi | eta | zeta |
|---|---|---|---|
| v0 | 0 | 0 | 0 |
| v1 | 1 | 0 | 0 |
| v2 | 1 | 1 | 0 |
| v3 | 0 | 1 | 0 |
| v4 | 0 | 0 | 1 |
| v5 | 1 | 0 | 1 |
| v6 | 1 | 1 | 1 |
| v7 | 0 | 1 | 1 |

The local directions are **xi: v0 → v1**, **eta: v0 → v3**, and **zeta: v0 → v4**. These coincide with `x`, `y`, and `z` only when the block is oriented that way. The entries in `cells`, `grading_type`, and `grading` always follow **xi, eta, zeta**.

When all edges are straight and all faces use the default Coons patch, the eight corners define a trilinear map from `[0, 1]^3` to the physical block (straight edges, bilinear faces). Adding curved edges or analytic surfaces switches that block to 3D Gordon–Hall transfinite interpolation (see [Section 6](#6-curved-edges-and-face-surfaces)). Skewed blocks are allowed, provided the map preserves positive volume orientation.

### Selecting a face

The numbers below are **local**. Replace each number with the corresponding entry from `blocks.vertices` when writing `boundaries.faces`.

| Side | Location | Vertices in outward order | Number of boundary quads |
|---|---|---|---|
| Bottom | zeta = 0 | `[0, 3, 2, 1]` | `N_xi × N_eta` |
| Front | eta = 0 | `[0, 1, 5, 4]` | `N_xi × N_zeta` |
| Right | xi = 1 | `[1, 2, 6, 5]` | `N_eta × N_zeta` |
| Back | eta = 1 | `[2, 3, 7, 6]` | `N_xi × N_zeta` |
| Left | xi = 0 | `[3, 0, 4, 7]` | `N_eta × N_zeta` |
| Top | zeta = 1 | `[4, 5, 6, 7]` | `N_xi × N_eta` |

Vertices must follow the perimeter. A cyclic shift or reversed traversal is accepted: `[0, 3, 2, 1]`, `[3, 2, 1, 0]`, and `[0, 1, 2, 3]` identify the same face. A crossed order such as `[0, 2, 3, 1]` is invalid. The generator orients the output boundary quads outward regardless of the accepted input traversal.

## 4. Cell spacing: grading

Along an axis with N cells, the generator computes **N + 1 node coordinates**: `s[0] = 0`, …, `s[N] = 1`. The N intervals between consecutive nodes define the cells. “Start” and “end” refer to the local axis direction from Section 3.

| `grading_type` | Meaning of `grading` | Where cells are smaller | Effect of the parameter |
|---|---|---|---|
| `"uniform"` | Ignored; any finite number is accepted | Equal spacing | Use `1.0` for clarity |
| `"geometric"` | `r > 0`: last-cell width divided by first-cell width along this axis | Near the start for `r > 1`; near the end for `0 < r < 1` | `r = 1` gives uniform spacing. Moving r further from 1 increases the size contrast |
| `"tanh_start"` | `delta > 0`: dimensionless clustering strength | Near the start, `s = 0` | Larger delta gives stronger clustering |
| `"tanh_end"` | `delta > 0`: dimensionless clustering strength | Near the end, `s = 1` | Larger delta gives stronger clustering |
| `"tanh_both"` | `delta > 0`: dimensionless, symmetric clustering strength | Near both ends, `s = 0` and `s = 1` | Larger delta makes the end cells smaller relative to the central cells |
| `"tanh_shifted_start"` | `delta > 0`: dimensionless clustering strength; uses `grading_shift` | Near the start, `s = 0`, for `shift >= 1` | Larger delta gives stronger clustering |
| `"tanh_shifted_end"` | `delta > 0`: dimensionless clustering strength; uses `grading_shift` | Near the end, `s = 1`, for `shift >= 1` | Larger delta gives stronger clustering |
| `"sinh_start"` | `delta > 0`: dimensionless clustering strength | Near the start, `s = 0` | Larger delta gives stronger clustering |
| `"sinh_end"` | `delta > 0`: dimensionless clustering strength | Near the end, `s = 1` | Larger delta gives stronger clustering |
| `"cosine"` | `0 < beta <= 1`: blend between uniform and cosine spacing | Near both ends | `beta = 1` is pure cosine; `beta` near 0 is almost uniform |

### `grading_shift`

Optional per-axis array, default `[1.0, 1.0, 1.0]`. Used only by the shifted tanh types. It sets the position of the tanh inflection point (the widest cells) in the normalized coordinate `s`:

- `tanh_shifted_start`: the inflection point is at `s = shift`;
- `tanh_shifted_end`: the inflection point is at `s = 1 - shift`.

`shift = 1` reproduces `tanh_start` / `tanh_end`. Values above 1 move the inflection point outside the block and weaken the clustering for the same `delta`. For
`tanh_shifted_start`, `shift = 0.5` is equivalent to `tanh_both` with half the `delta`.

**For geometric grading, r is the ratio of the last and first cell widths.** For N > 1, consecutive cell widths have ratio `alpha = r^(1 / (N - 1))`.

For example, N = 4 and r = 8 give:

```text
Cell widths:      [1/15, 2/15, 4/15, 8/15]
Node coordinates: [0,    1/15, 3/15, 7/15, 1]

Last width / first width = 8.
Each width / previous width = 2.
```

The tanh parameter controls the distribution shape. The first-cell width and physical layer thickness also depend on the cell count and block geometry; delta does not prescribe either directly. As delta approaches zero, spacing approaches uniform. The implementation uses exactly uniform spacing for `0 < delta <= 1e-8`; delta = 0 is invalid.

### Example: clustering toward two walls

Add these fields to the cube's existing `[[blocks]]` section, immediately after `cells`:

```toml
# Fields of the existing cube block.
grading_type = ["uniform", "tanh_both", "uniform"]
grading = [1.0, 2.5, 1.0]
```

Spacing stays uniform along xi and zeta. Along eta, nodes cluster toward eta = 0 and eta = 1: the cube walls at `y = 0` and `y = 1`.

**Setting `grading` alone leaves all types as `uniform`, so the parameters have no effect.** Setting `grading_type` alone uses parameter `1.0` on every axis, including tanh axes.

With one cell along an axis, only the two endpoints exist. Grading cannot move them, but its parameter must still satisfy the validity rules.

## 5. Connecting multiple blocks

Adjacent blocks connect through **the same shared vertex indices**. Equal coordinates with different indices do not merge nodes.

The following views show the bottom and top layers of two adjacent blocks. In both views, +x points right and +y points up.

```text
Bottom: z = 0                      Top: z = 1

v3 ----------- v2 ----------- v9   v7 ----------- v6 ----------- v10
|              |              |    |              |              |
|     left     |    right     |    |     left     |    right     |
|              |              |    |              |              |
v0 ----------- v1 ----------- v8   v4 ----------- v5 ----------- v11

Shared face: [1, 2, 6, 5]. It is internal, not a boundary patch.
```

This complete example covers `0 <= x <= 2` and `0 <= y, z <= 1`. There are 8 cells along x in the left block and 10 in the right block. Both have a 12 × 6 subdivision of the shared face. The result has **1296 cells and 1729 unique nodes**.

```toml
[mesh]
name = "Two-block channel"
vertices = [
    [0.0, 0.0, 0.0], # 0
    [1.0, 0.0, 0.0], # 1
    [1.0, 1.0, 0.0], # 2
    [0.0, 1.0, 0.0], # 3
    [0.0, 0.0, 1.0], # 4
    [1.0, 0.0, 1.0], # 5
    [1.0, 1.0, 1.0], # 6
    [0.0, 1.0, 1.0], # 7
    [2.0, 0.0, 0.0], # 8
    [2.0, 1.0, 0.0], # 9
    [2.0, 1.0, 1.0], # 10
    [2.0, 0.0, 1.0], # 11
]

[[blocks]]
name = "left"
vertices = [0, 1, 2, 3, 4, 5, 6, 7]
cells = [8, 12, 6]

[[blocks]]
name = "right"
vertices = [1, 8, 9, 2, 5, 11, 10, 6]
cells = [10, 12, 6]

[[boundaries]]
name = "inlet"
faces = [[3, 0, 4, 7]]

[[boundaries]]
name = "outlet"
faces = [[8, 9, 10, 11]]

[[boundaries]]
name = "walls"
faces = [
    [0, 3, 2, 1],   # Left block: bottom.
    [1, 2, 9, 8],   # Right block: bottom.
    [4, 5, 6, 7],   # Left block: top.
    [5, 11, 10, 6], # Right block: top.
    [0, 1, 5, 4],   # Left block: front.
    [1, 8, 11, 5],  # Right block: front.
    [2, 3, 7, 6],   # Left block: back.
    [9, 2, 6, 10],  # Right block: back.
]
```

The shared face `[1, 2, 6, 5]` **is omitted** from `boundaries`. Cell counts along the face and node positions **must agree**. The cell count perpendicular to the face may differ.

### Rotated local axes

In the same example, replace the right block's `vertices` and `cells` fields with:

```toml
# Replacement fields of the existing right block.
vertices = [2, 9, 10, 6, 1, 8, 11, 5]
cells = [10, 6, 12]
```

Its local directions become **xi = +x, eta = +z, zeta = -y**. Counts 12 and 6 move with their directions. The physical geometry and boundary patches stay the same.

Grading along shared directions must also agree. To use geometric grading with ratio 3 along +y in the left block:

| Block | `grading_type` | `grading` |
|---|---|---|
| `left`: eta = +y | `["uniform", "geometric", "uniform"]` | `[1.0, 3.0, 1.0]` |
| Rotated `right`: zeta = -y | `["uniform", "uniform", "geometric"]` | `[1.0, 1.0, 0.3333333333333333]` |

When an axis direction is reversed, use these equivalent distributions:

| Original distribution | Same physical spacing along the reversed axis |
|---|---|
| `uniform` | `uniform` |
| `geometric`, r | `geometric`, `1/r` |
| `tanh_start`, delta | `tanh_end`, same delta |
| `tanh_end`, delta | `tanh_start`, same delta |
| `tanh_both`, delta | `tanh_both`, same delta |

For N cells, reversal means `s_reverse[i] = 1 - s_forward[N - i]`. The generator compares node positions; matching type names alone does not establish matching spacing.

## 6. Curved edges and face surfaces

By default, macro edges are straight lines and macro faces are 2D Coons patches interpolated from their four bounding edges. Use `[[edges]]` to curve edges and `[[faces]]` to snap faces onto analytic surfaces. Any block with at least one curved edge or non-Coons face is evaluated with 3D Gordon–Hall transfinite interpolation (`P_F - P_E + P_V`), matching all six faces and twelve edges exactly.

### `[[edges]]`: curved macro edges

Allowed in 3D block mode and in `[extrude]`/`[revolve]` 2D modes. At most one entry is allowed per unordered macro edge; reversing `vertices` reverses the curve parameter `s -> 1 - s`. Adjacent blocks sharing an edge automatically share its curve.

| Field | Meaning | Required / default |
|---|---|---|
| `vertices` | Two distinct vertex indices `[v0, v1]` matching an edge of at least one block | Required |
| `type` | `"line"`, `"arc"`, `"polyline"`, or `"spline"` | Required |
| `point` | Intermediate point on the arc (scaled; `[x, y]` allowed in 2D modes) | `"arc"` 3-point form |
| `center` | Circle center (scaled; `[x, y]` allowed in 2D modes) | `"arc"` center form |
| `normal` | 3D axis vector for CCW right-hand sweep from `v0` to `v1` (unscaled) | Optional; `"arc"` center form only |
| `points` | Ordered array of interior control points (scaled; `[x, y]` allowed in 2D modes) | Optional; `"polyline"` and `"spline"` |

| Curve `type` | Rules and parameterization |
|---|---|
| `"line"` | Straight segment from `v0` to `v1`. |
| `"arc"` (with `point`) | Do not combine with `center` or `normal`. `v0`, `point`, and `v1` must be distinct and non-collinear (`\|(pm - p0) × (p1 - p0)\| > 1e-12 · \|pm - p0\| · \|p1 - p0\|`). Sweeps `v0 → point → v1` with `0 < sweep < 2π`. Parameterized by angle (exact arc length). |
| `"arc"` (with `center`) | Do not combine with `point`. Endpoints must be distinct, at positive distance from `center`, and equidistant within relative tolerance `1e-6`. Without `normal`, takes the minor arc (`< 180°`; 180° arcs are rejected as ambiguous). With `normal`, the vector must be nonzero and perpendicular to both endpoint radii within `1e-6`, sweeping CCW with `0 < sweep < 2π`. |
| `"polyline"` | Piecewise-linear path through `[v0, points..., v1]`. No duplicate consecutive points (each segment length must be positive). Parameterized by cumulative arc length so grading matches physical distance. Empty `points` reduces to `"line"`. |
| `"spline"` | Natural cubic spline (zero second derivative at both ends) through `[v0, points..., v1]`. No duplicate consecutive points. Uses chord-length knots and cumulative arc-length reparameterization. Empty `points` reduces to `"line"`. |

```toml
[[edges]]
vertices = [0, 1]
type = "spline"
points = [[1.0, 0.15, 0.0], [2.0, 0.35, 0.0], [3.0, 0.15, 0.0]]

[[edges]]
vertices = [0, 3]
type = "arc"
center = [0.0, 0.0, 0.0]
normal = [0.0, 0.0, 1.0]
```

### `[[faces]]`: analytic face surfaces

Allowed in 3D block mode only (rejected in `[extrude]`, `[revolve]`, and `[[primitives]]` modes). At most one entry is allowed per macro face.

| Field | Meaning | Required / default |
|---|---|---|
| `vertices` | Four distinct indices following the perimeter of an existing block face (cyclic shift or reversal accepted) | Required |
| `type` | `"coons"`, `"sphere"`, `"cylinder"`, or `"cone"` (`"revolved"` is generated automatically by `[revolve]` and rejected in TOML) | Required |
| `center` | Sphere center `[x, y, z]` (scaled) | `"sphere"` |
| `origin` | Point on the axis `[x, y, z]` (scaled) | `"cylinder"`, `"cone"` |
| `end_point` | End center `[x, y, z]`, distinct from `origin` (scaled) | `"cone"` |
| `axis` | Nonzero axis direction `[ax, ay, az]` (unscaled) | `"cylinder"` |
| `radius` | Radius (`> 0` for sphere/cylinder; `>= 0` for cone at `origin`; scaled) | `"sphere"`, `"cylinder"`, `"cone"` |
| `end_radius` | Radius at `end_point` (`>= 0`, `radius + end_radius > 0`; scaled) | `"cone"` |

`"coons"` leaves the face as the default 2D Coons patch. `"sphere"`, `"cylinder"`, and `"cone"` radially project the Coons patch onto the analytic surface:

- **Boundary consistency:** all four corners and sample points `t = 0.25, 0.5, 0.75` along all four bounding edges must lie on the surface within `1e-5 × max(max_edge_len, |radius|)`. Attach matching `"arc"` curves to curved edges.
- **No singularities:** projection points must not land on the sphere center, on the cylinder/cone axis (unless `target_r = 0`), or past a cone apex (`target_r < 0`).

```toml
[[faces]]
vertices = [0, 3, 7, 4]
type = "cylinder"
origin = [0.0, 0.0, 0.0]
axis = [0.0, 0.0, 1.0]
radius = 0.5
```

Full examples live in `examples/mesh/generation/curved/`.

## 7. Extruding and revolving 2D profiles

Use `[extrude]` or `[revolve]` to describe a 2D multi-block cross-section instead of duplicating vertices and faces in 3D. Both modes share the same profile schema and reject `[[faces]]`.

| Section | Difference from 3D block mode |
|---|---|
| `[mesh]` | `vertices` accepts `[x, y]` (mapped to `[x, y, 0]`) or `[x, y, z]` |
| `[[blocks]]` | `vertices` has 4 indices in `(0,0), (1,0), (1,1), (0,1)` order; `cells` has 2 counts `[N_u, N_v]`; `grading_type`, `grading`, and `grading_shift` have 2 entries |
| `[[edges]]` | Optional; `point`, `center`, and `points` also accept `[x, y]` (`normal` stays 3D) |
| `[[boundaries]]` | Optional; use `edges = [[v0, v1], ...]` instead of `faces`. Each edge sweeps into a lateral face |

### `[extrude]`: linear sweep

Translates the profile by `vector` to create one layer of 3D blocks per quad block.

| Field | Meaning | Required / default |
|---|---|---|
| `vector` | Nonzero 3D displacement `[dx, dy, dz]` (scaled) | Required |
| `cells` | Positive cell count along the sweep | Optional; `1` |
| `grading_type` | Single grading name along the sweep | Optional; `"uniform"` |
| `grading` | Finite grading parameter | Optional; `1.0` |
| `grading_shift` | Finite shifted-tanh inflection | Optional; `1.0` |
| `start_patch` | Cap patch at the input profile (`""` leaves unassigned) | Optional; `"front"` |
| `end_patch` | Cap patch at the translated profile (`""` leaves unassigned; same name as `start_patch` merges both caps) | Optional; `"back"` |

**Conditions:**
- Each quad must satisfy `((p1 - p0) × (p3 - p0)) · vector > 0`. For an XY profile extruded along `+z`, order quad vertices counter-clockwise.
- Profile `[[edges]]` curves are duplicated onto both caps.

```toml
[mesh]
name = "ExtrudedBump"
vertices = [[0.0, 0.0], [4.0, 0.0], [4.0, 1.0], [0.0, 1.0]]

[[blocks]]
name = "channel"
vertices = [0, 1, 2, 3]
cells = [60, 20]

[[edges]]
vertices = [0, 1]
type = "spline"
points = [[1.0, 0.04], [2.0, 0.25], [3.0, 0.04]]

[[boundaries]]
name = "inlet"
edges = [[3, 0]]

[extrude]
vector = [0.0, 0.0, 0.2]
cells = 1
start_patch = "symmetry"
end_patch = "symmetry"
```

### `[revolve]`: axisymmetric sweep

Rotates the profile around a 3D axis using exact circumferential `"arc"` edges and exact `"revolved"` lateral faces.

| Field | Meaning | Required / default |
|---|---|---|
| `origin` | 3D point on the rotation axis (scaled) | Optional; `[0.0, 0.0, 0.0]` |
| `axis` | Nonzero 3D axis direction (unscaled) | Required |
| `angle_deg` | Signed sweep angle in `[-360, 360] \ {0}` degrees | Optional; `360.0` |
| `cells` | Total circumferential cell count across all sectors | Optional; `16` |
| `grading_type` | Single circumferential grading name | Optional; `"uniform"` |
| `grading` | Finite grading parameter | Optional; `1.0` |
| `grading_shift` | Finite shifted-tanh inflection | Optional; `1.0` |
| `start_patch` | Start cap patch for partial sweeps (unused at 360°; `""` leaves unassigned) | Optional; `"theta_min"` |
| `end_patch` | End cap patch for partial sweeps (unused at 360°; `""` leaves unassigned) | Optional; `"theta_max"` |

**Conditions:**
- **No vertex on the axis:** every profile vertex must lie strictly off the rotation axis. For solid cylinders, cones, or spheres that include the axis, use `[[primitives]]`.
- **Automatic sector splitting:** sweeps wider than `90°` are split into `ceil(|angle_deg| / 90)` sectors (full `360°` uses 4 seamless `90°` sectors with no duplicate seam nodes and no end caps).
- **Cells and grading:** `cells` must be at least the number of sectors; remainder cells are added one per sector starting at sector 0. Multi-sector sweeps (`|angle_deg| > 90°`) require `grading_type = "uniform"`.
- **Orientation:** each quad must satisfy `((p1 - p0) × (p3 - p0)) · (arc_normal × (p0 - origin)) > 0`, where `arc_normal` is `+unit_axis` for `angle_deg > 0` and `-unit_axis` for `angle_deg < 0`. Reverse the quad's vertex order or negate `angle_deg` if inverted.

```toml
[mesh]
name = "RevolvedNozzle"
vertices = [[0.0, 0.3], [4.0, 0.3], [4.0, 1.1], [0.0, 1.0]]

[[blocks]]
name = "nozzle"
vertices = [0, 1, 2, 3]
cells = [48, 16]

[[edges]]
vertices = [3, 2]
type = "spline"
points = [[0.8, 0.90], [1.5, 0.55], [2.3, 0.72], [3.2, 0.98]]

[revolve]
origin = [0.0, 0.0, 0.0]
axis = [1.0, 0.0, 0.0]
angle_deg = 360.0
cells = 32
```

Full examples live in `examples/mesh/generation/sweeps/`.

## 8. Built-in O-grid primitives

Use `[[primitives]]` to generate singularity-free multi-block meshes with exact curved edges and analytic surfaces directly from parameters. In this mode, `[mesh]` is optional and accepts only `name` and `scale`; do not mix `[[primitives]]` with `[[blocks]]`, `[[edges]]`, `[[faces]]`, `[[boundaries]]`, `[extrude]`, or `[revolve]`.

Repeating `[[primitives]]` appends independent, unconnected block sets into the same CGNS zone.

| `type` | Topology | Geometry parameters |
|---|---|---|
| `"cylinder"` | 5-block O-grid (core + 4 radial blocks) | Either `radius > 0` (uniform) **or** both `radius_start > 0` and `radius_end > 0` (tapered frustum). Uses `axis`, `length`, `core_fraction`. |
| `"annulus"` | 4-block ring O-grid | `inner_radius > 0` plus either `outer_radius > inner_radius` (pipe) **or** `outer_size = [Lx, Ly]` (cylinder in a rectangular channel; both half-extents must exceed `inner_radius`). Uses `axis`, `length`. |
| `"sphere"` | 7-block O-grid (inner cube + 6 frustum shells) | `radius > 0` and `core_fraction`. |
| `"spherical_shell"` | 6-block cubed-sphere shell | `inner_radius > 0` plus either `outer_radius > inner_radius` (shell) **or** `outer_size = [Lx, Ly, Lz]` (sphere in a box; all three half-extents must exceed `inner_radius`). |

### `[[primitives]]` parameters

All lengths, radii, `outer_size` values, and `origin`/`center` coordinates are multiplied by `mesh.scale`; `axis` is unscaled.

| Field | Applies to | Meaning | Default |
|---|---|---|---|
| `name` | All | Prefix for generated block names (`<name>_core`, `<name>_q0..3`, `<name>_shell0..5`) | `"prim_0"`, `"prim_1"`, … |
| `type` | All | `"cylinder"`, `"annulus"`, `"sphere"`, or `"spherical_shell"` | Required |
| `origin` or `center` | All | Start cap center (cyl/annulus) or sphere center (sphere/shell). Specify at most one | `[0.0, 0.0, 0.0]` |
| `axis` | `cylinder`, `annulus` | Nonzero axis direction | `[0.0, 0.0, 1.0]` |
| `length` | `cylinder`, `annulus` | Positive axial length | `1.0` |
| `core_fraction` | `cylinder`, `sphere` | Inner O-grid core fraction, strictly in `(0.1, 0.85)` | `0.5` |
| `cells_core` | All | Core side and per-quadrant circumferential cells (`> 0`) | `8` |
| `cells_radial` | All | Cells across each radial O-grid shell (`> 0`) | `8` |
| `cells_axial` | `cylinder`, `annulus` | Axial cells (`> 0`) | `8` |
| `radial_grading_type`, `radial_grading`, `radial_grading_shift` | All | Distribution from inner layer toward outer wall/box (`geometric < 1` clusters near outer wall; `> 1` near inner wall/core) | `"uniform"`, `1.0`, `1.0` |
| `axial_grading_type`, `axial_grading`, `axial_grading_shift` | `cylinder`, `annulus` | Distribution along `axis` | `"uniform"`, `1.0`, `1.0` |
| `start_patch`, `end_patch` | `cylinder`, `annulus` | Cap patch names (matching names merge; `""` leaves unassigned) | `"start"`, `"end"` |
| `wall_patch` | `cylinder`, `sphere` | Outer wall patch name | `"wall"` |
| `inner_patch`, `outer_patch` | `annulus`, `spherical_shell` | Inner and outer boundary patch names | `"inner"`, `"outer"` |

```toml
[mesh]
name = "CylinderInBox"

[[primitives]]
name = "cyl_wake"
type = "annulus"
origin = [0.0, 0.0, 0.0]
axis = [0.0, 0.0, 1.0]
length = 0.4
inner_radius = 0.5
outer_size = [8.0, 5.0]
cells_core = 16
cells_radial = 16
cells_axial = 1
radial_grading_type = "geometric"
radial_grading = 4.0 # fine cells near cylinder, larger toward box
start_patch = "symmetry"
end_patch = "symmetry"
inner_patch = "cylinder"
outer_patch = "farfield"
```

Full examples live in `examples/mesh/generation/primitives/`.

## 9. Contracts and limitations

### Geometry and connections

| Requirement | Generator check |
|---|---|
| Every macro vertex belongs to at least one block | Unused vertices are rejected |
| Each block references 8 distinct, existing vertices | Duplicate and out-of-range indices are rejected |
| Each set of eight vertices describes one block | A second block with the same vertex set is rejected, regardless of ordering |
| The block map preserves positive orientation | The Jacobian is sampled at 27 points (trilinear) or 125 points (curved), as described below |
| Edge curves and face surfaces are valid and unique | Curves/surfaces must reference existing entities, appear at most once each, and agree within `1e-5 × max(max_edge_len, |radius|)` |
| Shared edges have matching cell counts and node positions | Reversed directions are accounted for; normalized positions use tolerance `64 × epsilon(double)` |
| Shared faces have the same cyclic perimeter and matching subdivisions | Rotations, swapped axes, and reversed axes are accounted for |
| A macro face belongs to at most two blocks | A third block sharing that face is rejected |
| Each explicitly listed boundary face is a complete outer face of one block | Nonexistent faces and internal block interfaces are rejected |
| An outer face is assigned explicitly at most once | Repetition within one patch or across patches is rejected |
| Every outer face has an output patch | Unlisted faces are collected in one automatic patch; rank 0 prints a warning |

**Blocks must form a conforming mesh:** neighbours meet on complete faces using common vertex indices and matching subdivisions. Partial face interfaces, hanging nodes, and coincident surfaces with different indices are not connected automatically. Block interiors must not overlap; the generator does not perform a general geometric intersection search.

### Jacobian check

For a block map `p(xi, eta, zeta)`, let `p_xi`, `p_eta`, and `p_zeta` denote its three partial derivatives. The check uses their normalized scalar triple product:

```text
q = ((p_xi / |p_xi|) × (p_eta / |p_eta|)) · (p_zeta / |p_zeta|)
```

At every sample point, each derivative must have a finite, nonzero length, and `q` must be finite and **strictly greater than `64 × epsilon(double)`**, approximately `1.42e-14`. Normalization makes the tolerance independent of physical units.

- **Trilinear blocks** (straight edges, default Coons faces): analytic derivatives sampled at the **27** points `{0, 0.5, 1}^3`.
- **Curved blocks** (any curved edge or non-Coons face): finite-difference derivatives (`h = 1e-6`, central inside `[h, 1 - h]`, one-sided at boundaries) sampled at the **125** points `{0, 0.25, 0.5, 0.75, 1}^3`.

This samples the macro block. **It does not prove positive Jacobians between sample points or validate every generated cell.** Strongly deformed blocks need a separate check of the resulting mesh quality.

### Numerical and size limits

- `scale`, scaled coordinates, and all grading parameters must be finite. `NaN` and `Inf` are invalid.
- Geometric and tanh parameters must be strictly positive. A uniform parameter is ignored but must still be finite.
- Node positions must strictly increase: `0 = s[0] < s[1] < ... < s[N] = 1`. Generation fails if rounding in `double` collapses adjacent nodes.
- Computed sizes, sums, and products must fit `size_t`. On each axis, `N + 1` must fit the maximum size of a `double` array.

Output indices use the limit `L = 2^63 - 2`:

| Quantity | Limit |
|---|---|
| Total unique nodes | `Nnodes + 1 <= L` |
| Total volume cells | `8 × Ncells <= L` |
| Boundary quads in each patch, including the automatic patch | `4 × Nquads_patch <= L` |
| All volume and written boundary elements | `Ncells + sum(Nquads_patch) <= L` |

Passing size checks does not guarantee sufficient memory. Configuration, allocation, MPI, and CGNS errors handled by the generator terminate the MPI job through `mpi::fatal`.

## 10. CGNS output

| Object | Contents |
|---|---|
| `Base_3D` / `Zone1` | One three-dimensional unstructured zone containing all blocks |
| `CoordinateX`, `CoordinateY`, `CoordinateZ` | Node coordinates stored as `double`, with `scale` already applied |
| `Volume_HEXA` | All `HEXA_8` volume cells |
| Element section named after each boundary patch | That patch's outward-oriented `QUAD_4` elements |
| `BC_t` named after each patch, including the automatic patch | Boundary element range; `GridLocation = FaceCenter`, type `BCTypeUserDefined` |

CGNS node IDs start at **1**. Volume element IDs are `1 ... Ncells`; boundary element IDs follow them. These IDs are assigned by the generator. TOML references still use the original macro vertex indices starting at **0**.

Names such as `inlet`, `outlet`, and `walls` identify face groups. Physical boundary conditions for those groups are assigned in the solver.

Writing replaces the selected output file. A failed write may leave an incomplete file.

## 11. Fixing configuration errors

| Message / cause | What to change |
|---|---|
| `unexpected key` | Check the field name, the section it belongs to, and whether the section is allowed in the active mode |
| `mutually exclusive` / `cannot be combined` | Use only one of `[extrude]`, `[revolve]`, or `[[primitives]]`; do not mix `[[primitives]]` with manual blocks or `[[faces]]` with 2D sweeps |
| `Shared edge ... cell count mismatch` | Match the cell counts along the shared edge; permute `cells` entries when rotating a block |
| `Shared edge has incompatible grading` | Match node positions: check the axis direction, reciprocal geometric ratio, or `tanh_start` / `tanh_end` reversal |
| `Grading collapses adjacent nodes` | Move geometric r toward 1 or reduce tanh delta. Reduce the cell count if necessary |
| `Shifted tanh grading collapses` | Adjust `grading` or `grading_shift` so the shifted tanh span on `[0, 1]` stays nonzero and finite |
| `inverted or degenerate trilinear map` / `curved TFI map` | Check the eight-corner order, curve control points, and face surface geometry |
| `Arc center leaves a 180-degree arc ambiguous` | Add `normal` to the arc or switch to the 3-point `point` form |
| `not equidistant from the specified center` | Adjust `center` or vertex coordinates so both radii agree within relative tolerance `1e-6` |
| `deviates from the specified ... surface` | Attach matching `"arc"` edge curves along the curved edges of the `sphere`, `cylinder`, or `cone` face |
| `lies on the axis of revolution` | Move profile vertices strictly off the axis, or use a `[[primitives]]` cylinder/cone/sphere instead |
| `Multi-sector revolutions (> 90 deg) require uniform` | Set `grading_type = "uniform"` in `[revolve]`, or keep `|angle_deg| <= 90` |
| `inverted relative to extrusion vector` / `revolve direction` | Reverse the 2D quad's vertex order, or negate `vector` / `angle_deg` |
| `internal block face` | Remove the internal interface from boundary patches |
| `face ... absent` / `perimeter` | Use four shared indices of one existing outer block face, ordered around its perimeter |
| Warning: `unassigned outer macro face(s)` | Generation continues with an automatic patch. Add explicit patches if those faces need different boundary conditions |
| `Every macro vertex must be used` | Remove the unused vertex or include it in the intended block; update indices after removing a vertex |

## 12. Module API and execution

The generator uses host C++ and MPI. Its dependency chain contains the common
configuration utilities and parallel CGNS/HDF5; it does not link Kokkos.
`Vec3` stays local to the generator and is defined in `vec3.hpp`.

| File | Responsibility |
|---|---|
| `config.hpp` / `config.cpp` | Configuration types and TOML decoding through `toml_config::TomlReader` (expands sweeps and primitives) |
| `validation.cpp` | Local checks of coordinates, curves, surfaces, block Jacobians, grading values and patch names |
| `vec3.hpp` | Host-only Cartesian arithmetic, orthonormal basis construction, and Rodrigues rotation |
| `hex.hpp` | Shared HEXA_8 tables, face axes and perimeter helpers |
| `grading.hpp` | Normalized node distributions |
| `curve.hpp` / `curve.cpp` | Compiled line, circular arc, polyline, and natural cubic spline edge evaluators |
| `surface.hpp` / `surface.cpp` | Compiled Coons, sphere, cylinder, cone, and revolved face evaluators |
| `tfi.hpp` | Straight-edge trilinear interpolation, curved 3D Gordon–Hall TFI, and sampled Jacobian checks |
| `sweep.hpp` / `sweep.cpp` | 2D profile linear extrusion and axisymmetric revolution into 3D configs |
| `primitives.hpp` / `primitives.cpp` | Built-in O-grid cylinder, annulus, sphere, and spherical-shell generators |
| `topology.hpp` / `topology.cpp` | Shared entities, compiled geometry binding, deterministic IDs, coordinate queries and automatic patches |
| `writer.hpp` / `writer.cpp` | Bounded-buffer collective CGNS output (`KRONA_MESH_WRITE_BUFFER_BYTES`, default 64 MiB) |
| `apps/mesh_generator.cpp` | MPI lifetime and application entry point |
| `apps/mesh_generator/cli.*` | Argument parsing, help and CLI diagnostics |
| `apps/mesh_generator/driver.*` | Rank-zero action selection, configuration, topology and output |

### Example configurations

| Directory | Contents |
|---|---|
| `examples/mesh/generation/blocks/` | Straight multi-block cases (unit cube, graded channel, rotated blocks, ramp, step, wedge, plate, automatic boundary) |
| `examples/mesh/generation/curved/` | Manual `[[edges]]` and `[[faces]]` cases (curved spline duct, quarter pipe with cylinder faces) |
| `examples/mesh/generation/sweeps/` | `[extrude]` and `[revolve]` cases (extruded bump, diffuser wedge, 360° nozzle) |
| `examples/mesh/generation/primitives/` | `[[primitives]]` cases (cylinder, cone frustum, annulus pipe, cylinder in box, sphere, spherical shell, sphere in box) |

```cpp
#include <krona/mesh/generation/config.hpp>
#include <krona/mesh/generation/topology.hpp>
#include <krona/mesh/generation/writer.hpp>

// MPI is already active; comm is a live mpi::CommView.
const auto config = krona::mesh::generation::parse_generator_config("mesh.toml", comm);
krona::mesh::generation::MacroTopology topology;
topology.build(config, comm);
krona::mesh::generation::write("mesh.cgns", config, topology, comm);
```

| Operation | Inputs and result | Communication |
|---|---|---|
| `parse_generator_config(path, comm)` | Returns the same decoded 3D configuration on all ranks; expands `[extrude]`, `[revolve]`, and `[[primitives]]` and applies TOML `scale` once | Rank 0 reads the file; `toml_config::read_broadcast` distributes its text; each rank parses locally |
| `validate_generator_config(config)` | Validates values and sampled block geometry; C++ callers supply physical coordinates | None |
| `topology.build(config, comm)` | Builds matching topology on each rank; replacing previous topology is supported | None; comm selects rank 0 for warnings |
| `topology.get_node_id(block, i, j, k)` | Returns a one-based global node ID | None |
| `topology.get_cell_nodes(cell)` | Accepts a zero-based global cell ID and returns eight one-based node IDs | None |
| `topology.evaluate_node_coord(id, config)` | Returns one physical point | None |
| `topology.evaluate_node_coords(first, count, config, x, y, z)` | Fills three arrays of at least count entries; count zero accepts null pointers | None |
| `write(path, config, topology, comm)` | Replaces the output file with one unstructured CGNS zone | Collective metadata and data writes on every rank |

Keep `config` unchanged between topology construction, coordinate queries and
writing. Each rank must use matching configuration and topology, and the same
communicator and output path for collective output. Replicated configuration
and topology are retained on each rank; coordinates and connectivity are
produced in bounded chunks rather than stored for the full generated mesh.

### Application arguments

The application takes two positional paths: the input TOML file and output CGNS
file. It reads the input on rank 0 of its communicator and writes one shared
output file. Spaces inside a path must be preserved by the calling shell.

| Argument | Effect |
|---|---|
| `-v`, `--verbose` | Print mesh metadata, block/curved-edge/face-surface/patch counts and total cell count |
| `-vv` | Also print each block's subdivisions/grading and each patch's macro-face count |
| `-h`, `--help` | Print help and exit successfully |
| `--` | End option parsing; subsequent arguments are paths, including names beginning with `-` |

Options may appear before, between or after the paths until `--`. Repeated `-v`
keeps summary output; `-v` does not lower a level already selected by `-vv`.
Without verbosity flags, warnings and the completion message are still printed.
No arguments selects help. Missing, extra or empty paths and unknown options
return failure on every rank, with one diagnostic and help printed by rank 0.
Configuration and mesh I/O errors use the MPI fatal-error policy below.

### Blocking and error behavior

All operations are blocking on the calling host thread. Parsing and writing
contain MPI collectives; topology construction and coordinate queries are local.
A blocking collective is not an added MPI barrier. Ranks with empty write
intervals still participate in the same CGNS calls with null data pointers.

`parse_generator_config`, `validate_generator_config`, `build` and `write`
guard their complete operation with `mpi::guarded`. Invalid inputs terminate
through `mpi::fatal`; allocation and library exceptions are handled by the
same policy before MPI resource cleanup can unwind. There are no explicit
throw statements or local try/catch wrappers in the generator or its app.
