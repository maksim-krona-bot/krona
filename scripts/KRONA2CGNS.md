# KRONA to CGNS

`mesh_converters/krona2cgns.py` converts a partitioned KRONA solver mesh to one unstructured, three-dimensional CGNS zone in HDF5. It requires Python 3, NumPy and h5py.

```sh
python scripts/mesh_converters/krona2cgns.py mesh.h5
python scripts/mesh_converters/krona2cgns.py mesh.h5 --fields step_42.h5 --partition -o step_42.cgns
python scripts/mesh_converters/krona2cgns.py mesh.h5 --mode mixed --single --scale 0.001 -o mixed.cgns
```

## Command-line arguments

| Argument | Default | Contract |
| --- | --- | --- |
| `INPUT` | Required | KRONA solver mesh in HDF5 schema v2. The mesh must contain at least one owned volume cell. |
| `-o PATH`, `--output PATH` | Input path with its last extension replaced by `.cgns` | Output file. Its parent directory must exist. A successful conversion replaces a previous output at this path. Either input file is protected from replacement. |
| `--mode standard` | Yes | One volume element section per cell type, ordered TETRA, PYRA, PENTA, HEXA. Within each section, cells are in ascending KRONA global ID order. |
| `--mode mixed` | | One `MIXED` volume section. CGNS element ID `i + 1` corresponds to KRONA global cell ID `i`. |
| `--base NAME` | `Base` | CGNS base name. Supply a nonempty ASCII CGNS name. The converter uses the first 32 characters. |
| `--zone NAME` | `Zone` | CGNS zone name. Supply a nonempty ASCII CGNS name. The converter uses the first 32 characters. |
| `--scale FACTOR` | `1.0` | Multiplies mesh coordinates before writing. Field values retain their original units and values. |
| `--single` | Off | Writes coordinates as float32. By default coordinates use the geometry precision stored in the mesh. Each field retains its own floating-point precision. |
| `--partition` | Off | Adds the zero-based KRONA block ID for each volume cell as `PartitionId`. It appears in `Partitioning` for mesh-only exports and in `CellSolution` when using `--fields`. |
| `--fields SNAPSHOT.h5` | Off | Exports one completed KRONA field snapshot in HDF5 schema v1. Its decomposition ID must match the ID in `INPUT`. |
| `-h`, `--help` | | Shows the command-line help. |

## Mesh mapping

All blocks are merged into one zone. Each owned cell appears once. Owned cell IDs must be a permutation of `[0, n_cells)`. Nodes with the same global ID are merged, then connectivity is renumbered to the exported nodes. The supported volume elements are `TETRA_4`, `PYRA_5`, `PENTA_6` and `HEXA_8`. Boundary elements are `TRI_3` and `QUAD_4`.

Boundary faces are grouped by patch and face type in both modes. Labelled patches become `BC_t` nodes with a face range, and their family names are carried into CGNS. A source boundary type outside the script's CGNS type list becomes `UserDefined`. Faces without a patch are exported as boundary elements without a `BC_t` entry. This is a geometry export for external tools. Solver halo maps, internal face arrays and precomputed geometric metrics stay in the KRONA mesh.

## Field mapping

The field snapshot and mesh use the same block order and the same local order within each block. The converter checks their decomposition IDs and aligns each field row with the element numbering it writes to CGNS.

| Snapshot location | CGNS output |
| --- | --- |
| `/fields/owned_cells` | `CellSolution` at `CellCenter`. |
| `/fields/cells` | `CellSolution` at `CellCenter`. The owned prefix of each block supplies the volume values. |
| `/fields/boundary_faces` | `BoundaryFields`, a two-dimensional `ZoneSubRegion_t` at `FaceCenter`. The `PointRange` references the exported boundary elements, including unlabelled faces. |

Each snapshot dataset must have shape `[rows, components]`. A scalar becomes one `DataArray_t`. A field with multiple components becomes scalar arrays with suffixes `_1`, `_2`, and so on, in stored component order. Field names are kept where CGNS permits. Characters outside ASCII letters, digits and underscores become underscores. Names fit within CGNS's 32-character limit and receive numeric suffixes to resolve collisions with other fields or reserved names. Volume fields from `owned_cells` receive names first when a volume name occurs in both locations.

Float32 and float64 fields are written at their stored precision. Signed 32-bit and 64-bit integers retain their width. Unsigned integers are written as signed 64-bit values when all exported values fit. A value above the signed 64-bit maximum causes conversion to fail.

The `KronaSnapshot` descriptor records `step`, `time` and `dt`. A CGNS reader must support face-centered zone subregions to expose boundary field values. Mesh-only conversion also accepts v2 files without a decomposition ID.

## Unsteady visualization

A KRONA field snapshot stores the simulation time and time step size in `/meta/time`. The current CGNS export preserves this metadata in the `KronaSnapshot` descriptor. ParaView can play the exported files as a series using frame indices.

From the KRONA repository root, run the following Bash script. Set `mesh` and `snapshots_dir` to match your run.

```bash
#!/usr/bin/env bash
set -e
shopt -s nullglob

mesh=out/mesh/h5/mesh.h5
snapshots_dir=out/results
output_dir=out/results_cgns

snapshots=("$snapshots_dir"/step_*.h5)
if (( ${#snapshots[@]} == 0 )); then
    printf 'No step_*.h5 snapshots found in %s\n' "$snapshots_dir" >&2
    exit 1
fi

mkdir -p "$output_dir"
for snapshot in "${snapshots[@]}"; do
    name=${snapshot##*/}
    python3 scripts/mesh_converters/krona2cgns.py "$mesh" \
        --fields "$snapshot" -o "$output_dir/${name%.h5}.cgns"
done
```

For paraview visualization load data through View -> Python Shell:
```python 
from pathlib import Path
from paraview.simple import CGNSSeriesReader, GetAnimationScene, Show, Render

folder = Path("<full_path>/out/results_cgns")
files = sorted(folder.glob("step_*.cgns"),
               key=lambda p: int(p.stem.rsplit("_", 1)[1]))

series = CGNSSeriesReader(
    registrationName="KRONA series",
    FileNames=[str(p) for p in files],
    IgnoreReaderTime=1,
)
series.UpdatePipelineInformation()
GetAnimationScene().UpdateAnimationUsingDataTimeSteps()
print("Files:", len(files), "Frames:", list(series.TimestepValues))
Show(series)
Render()
```