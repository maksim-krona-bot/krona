# Solver field snapshots

A field snapshot stores named arrays for one decomposed KRONA mesh. Keep the mesh file alongside its snapshots. Every mesh export writes a new decomposition ID. A snapshot copies that ID and checks it when loaded. The ID remains valid when the mesh file is renamed or when its blocks move to different MPI ranks. Use the mesh export that supplied the block layout when writing or reading fields.

Link `krona::mesh_io` for the mesh reader and `krona::solver_fields` for field I/O. The overload of `import_mesh_hdf5` that returns a `BlockLayout` requires a mesh with a decomposition ID. Earlier v2 meshes can still be loaded through the two-argument mesh reader. To create field snapshots for such a case, export the mesh with the current writer.

## Application snapshots

The three solver applications write their solution fields in `/fields/owned_cells` and `/fields/boundary_faces`. Each row holds one cell or one boundary face. Velocity components follow Cartesian order. MPI ghosts are omitted.

| Application | Fields in each group |
| --- | --- |
| `krona_scalar_transport` | The selected scalar, usually `phi`. |
| `krona_compressible_solver` | `pressure`, `velocity`, `temperature`. For the perfect gas, compute density as `pressure / (gas_constant * temperature)` using the configured specific gas constant. |
| `krona_incompressible_solver` | `pressure`, `velocity`, and `temperature` when the energy equation is active. SA-neg adds `nu_tilde`, `turbulent_viscosity` and `turbulent_viscosity_ratio`. |

[SA-neg](../solvers/solver-turbulence.md#run-from-toml) also writes three datasets only in `boundary_faces`.
The vector `wall_shear_stress` is the tangential stress exerted by the fluid on the wall in Pa.
The scalars `friction_velocity` and `y_plus` give the friction speed in m/s and the dimensionless owner height.
Non-wall rows contain zeros. Use patch labels to distinguish these rows from a wall at zero shear.
Restart reads `nu_tilde` and recomputes all five derived fields.

Set `gradients = true` in `[flow.output]` or `[scalars.<name>.output]` to include derivatives in both groups. The default is false. Append `_gradient` to the corresponding field name. A scalar has three columns in x, y, z order. Velocity has nine columns ordered by component first, then derivative axis, from du/dx through dw/dz. For SA-neg this adds `nu_tilde_gradient`. Derived quantities have no gradient datasets. Gradient computation runs regardless of this setting.

Each solver completes the accepted fields at the physical step time. Saving reads those fields without evaluating conditions, recomputing gradients or changing the next iteration. The values represent samples at boundary face centres. The numerical flux and its quadrature states are separate quantities. In particular, a velocity sample does not encode the corrected SIMPLE mass flux.

For restart the applications read owned values from `owned_cells` or the owned prefix of each block in `cells`. They rebuild boundary values using the active boundary configuration. A snapshot without boundary fields can also supply the initial state.

## Reusing application output buffers

Create one `krona::apps::SnapshotWriter` per mesh and register the fields before the time loop. Each call to `write` reads the current values at the registered addresses. The writer copies field names and borrows field storage. Keep the storage alive and update it in place. Create a new writer if the mesh or field addresses change.

```cpp
krona::apps::SnapshotWriter snapshot(exec, block);
snapshot.add_field("pressure", pressure.view());
snapshot.add_field("velocity", velocity.view());

for (const auto& step : steps) {
    advance(step);
    if (save(step)) snapshot.write(path_for(step), step, comm);
}
```

Use `add_boundary_field(name, field)` for a boundary-only array with one row per local boundary face, starting at row zero.

Registration allocates the host buffers needed by HDF5. A contiguous host scalar is read directly. Other host fields are packed into their output buffers. With separate device memory, contiguous scalars copy directly to the host. Strided and multi-component fields share one device buffer that grows during registration to fit the largest owned or boundary slice. The execution instance orders each copy before the next use of this buffer. The writer waits once before collective I/O.

The applications skip field registration when output is disabled. For a single snapshot or a different selection of fields, a local writer can register the desired fields and write once. The same storage lifetime rules apply. Reusing the writer avoids new field buffers during output. File creation and HDF5 metadata can still allocate memory.

## Host buffers

Each field has a name, location, component count and a typed host span. The supported element types are `float`, `double` and signed or unsigned 32-bit and 64-bit integers. Arrange multi-component fields with all components of one row contiguous. Read buffers match the saved element type, component count and local row count.

| Location | Rows in local mesh order |
| --- | --- |
| `OwnedCells` | The owned cell prefix with length `n_own`. |
| `Cells` | All `n_cells` entries, including the saved ghost copies of this block. |
| `BoundaryFaces` | Faces in `[n_inner_faces, n_faces)`. This is also the tail of an extended cell field, starting at `n_cells`. |

For example, to save an extended scalar held in a host span of doubles:

```cpp
namespace mesh_io = krona::io::solver_mesh;
namespace field_io = krona::io::solver_fields;

mesh_io::BlockLayout block;
const auto mesh = mesh_io::import_mesh_hdf5(mesh_path, comm, block);
const auto cells = static_cast<std::size_t>(mesh.n_cells);
const auto boundary = static_cast<std::size_t>(mesh.n_faces - mesh.n_inner_faces);

// extended_phi is a std::span<const double> supplied by the application.
const std::array output{
    field_io::WriteField{"phi", field_io::Location::Cells, 1, extended_phi.first(cells)},
    field_io::WriteField{"phi", field_io::Location::BoundaryFaces, 1,
                         extended_phi.subspan(cells, boundary)},
};
field_io::export_fields_hdf5("step_42.h5", block, comm, {42, 1.25, 0.125}, output);
```

Call `inspect_fields_hdf5` to discover the metadata and available fields. Pass a list of `ReadField` descriptors with mutable host spans to `import_fields_hdf5` to load the fields you select. Every rank calls the same operation with the same path and ordered field list. A rank with zero local rows passes an empty span of the corresponding type. The caller synchronizes host staging and copies to or from device storage.

Each write uses a new output path. The writer records completion after flushing the field data. Use a completed snapshot for reads. Applications choose when to write and which state to save. For example, a transient application can save its required history as additional named fields.

## HDF5 layout

| Path | Contents |
| --- | --- |
| `/meta/header` | Three unsigned 64-bit values containing the format marker, version and step. |
| `/meta/decomposition_id` | The 16-byte ID from the companion mesh. |
| `/meta/time` | Two 64-bit floating-point values containing physical time and the last accepted `dt`. Use zeros for a steady snapshot. |
| `/meta/complete` | One unsigned byte with value 1 for a completed snapshot. |
| `/fields/owned_cells/<name>` | Owned cell values. |
| `/fields/cells/<name>` | Owned and ghost cell values. |
| `/fields/boundary_faces/<name>` | Boundary face values. |

Field datasets have shape `[rows, components]`, including scalar fields with one component. Rows concatenate the mesh blocks in file order. The mesh directory supplies per-block counts. Owned rows use `n_own`, all-cell rows use `n_cells`, and boundary rows use `n_faces - n_inner_faces`.
