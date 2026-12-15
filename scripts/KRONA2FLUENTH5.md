# KRONA to Fluent CFF

`mesh_converters/krona2fluenth5.py` converts a partitioned, three-dimensional KRONA solver mesh to an Ansys Fluent HDF5 case (`.cas.h5`). It can also export a matching field snapshot to a companion data file (`.dat.h5`). It requires Python 3, NumPy and h5py.

```sh
python scripts/mesh_converters/krona2fluenth5.py mesh.h5
python scripts/mesh_converters/krona2fluenth5.py mesh.h5 --fields step_42.h5 -o step_42.cas.h5
python scripts/mesh_converters/krona2fluenth5.py mesh.h5 --scale 0.001 --bc inlet=velocity-inlet --bc outlet=pressure-outlet
```

## Command-line arguments

| Argument | Default | Contract |
| --- | --- | --- |
| `INPUT` | Required | KRONA solver mesh in HDF5 schema v2 with at least one owned volume cell. Mesh-only export accepts a mesh without a decomposition ID. |
| `-o PATH`, `--output PATH` | Input path with its last extension replaced by `.cas.h5` | Output case file. Its parent directory must exist. With `--fields`, `PATH` must end in `.cas.h5` and the converter writes a second file by replacing that suffix with `.dat.h5`. Successful export replaces the files it writes. Both inputs are protected from replacement. |
| `--fields SNAPSHOT.h5` | Off | Exports one completed KRONA field snapshot in HDF5 schema v1. The mesh and snapshot must have the same decomposition ID. Without this flag, the converter writes only the case file. |
| `--scale FACTOR` | `1.0` | Multiplies mesh coordinates before writing. Field values and time retain their stored values and units. |
| `--bc NAME=TYPE` | Inferred from the patch name and source type | Overrides the Fluent type of an existing KRONA patch. Repeat for multiple patches. Use `--bc inlet=velocity-inlet`, for example. |
| `-h`, `--help` | | Shows the command-line help. |

## Mesh mapping

All blocks are merged into one `fluid` cell zone. Fluent cell ID `i + 1` corresponds to KRONA global cell ID `i`. Nodes sharing a global ID are merged. Duplicate partition-interface faces collapse to a single interior face. The supported volume elements are tetrahedra, pyramids, prisms and hexahedra with triangular or quadrilateral faces.

Interior faces go into `interior-fluid`. Each nonempty boundary patch has its own face zone. Boundary faces without a patch go into `default-wall`. The case carries the mesh and zone types. Fluent materials, physical models and boundary-condition values are configured separately.

## Field mapping

The converter aligns snapshot rows with the cell and face IDs in the exported case. Each dataset must have shape `[rows, components]`, with the exact row count for its snapshot location and at least one component.

| Snapshot location | Fluent CFF output |
| --- | --- |
| `/fields/owned_cells` | Volume arrays in Fluent cell ID order. |
| `/fields/cells` | Volume arrays in Fluent cell ID order. Only the owned prefix of each KRONA block is exported. |
| `/fields/boundary_faces` | Face arrays with one CFF section per nonempty boundary zone, including `default-wall` when present. Each section uses the global face ID range of its zone. |

Cell and face arrays are independent. A field stored only on cells leaves the face data for that field absent. The converter writes no values on interior faces. Malformed fields cause export to fail.

| KRONA floating-point field | Components | Fluent CFF arrays |
| --- | --- | --- |
| `density` | 1 | `SV_DENSITY` |
| `pressure` | 1 | `SV_P` |
| `temperature` | 1 | `SV_T` |
| `velocity` | 3 | `SV_U`, `SV_V`, `SV_W` (stored x, y and z order) |

The standard names apply at either location. Pressure is copied as stored and the data file records zero operating pressure. Use zero operating pressure when interpreting absolute KRONA pressure in Fluent.

Other fields use `KRONA_` followed by their name with characters outside ASCII letters, digits and underscores replaced by underscores. Multicomponent fields add `_1`, `_2`, and so on. Name collisions receive numeric suffixes. For duplicate volume names that map to a standard variable, `owned_cells` takes precedence and the other copy uses a `KRONA_` name. The file preserves float32, float64 and signed or unsigned 32- and 64-bit integer storage. A reader may convert arrays to floating point. `step`, `time` and `dt` are saved in the data file as CFF `time-step`, `flow-time` and `physical-time-step`.

## Opening the result

In ParaView, open the `.cas.h5` file with the Fluent CFF reader. Keep the matching `.dat.h5` beside it. Boundary arrays require a reader with face-zone support and the corresponding face-reading option enabled. ParaView 5.13 exposes the volume arrays. The VTK 9.7 CFF reader also exposes the boundary arrays with `ReadFaces` enabled.

In Fluent, select **File → Read → Case & Data** and choose the `.cas.h5` file to open the same-name pair. This exporter has been checked with the ParaView and VTK CFF readers. Import and recognition of custom arrays in Ansys Fluent require validation in Fluent. The pair is intended for postprocessing. A Fluent solver restart requires a configured Fluent case and additional solver state.
