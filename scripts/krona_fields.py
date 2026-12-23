"""Read owned cells from a KRONA solver mesh and exchange scalar snapshots."""

import h5py
import numpy as np

from mesh_converters.detail.krona_snapshot import (
    FIELDS_MAGIC, FIELDS_VERSION, decomposition_id, field_group, metadata_array,
    read_owned_field, snapshot_metadata,
)

MESH_MAGIC = 0x4b524f4e414d4553
MESH_VERSION = 2
# The columns are defined in src/io/solver_mesh/hdf5_detail.hpp.
CELLS, CELL_NODES, NODES, CELL_OFFSETS, OWNED = 0, 1, 2, 9, 13
DIRECTORY_COLUMNS = 19
HEXA = 3


class OwnedMesh:
    """Read cell data in snapshot row order from an open solver mesh."""

    def __init__(self, mesh):
        header = metadata_array(mesh, "header", 16, "u", 8)
        if (int(header[0]), int(header[1])) != (MESH_MAGIC, MESH_VERSION):
            raise ValueError(f"{mesh.filename}: expected a version 2 KRONA solver mesh")

        self.file = mesh
        self.id = decomposition_id(mesh)
        columns = mesh["partition/directory"]
        if (not isinstance(columns, h5py.Dataset) or
                columns.dtype.kind != "u" or columns.dtype.itemsize != 8 or
                columns.shape != (int(header[2]) * DIRECTORY_COLUMNS,)):
            raise ValueError(f"{mesh.filename}: invalid partition directory")
        self.counts = columns[:].astype(np.int64).reshape(-1, DIRECTORY_COLUMNS)
        self.starts = self.counts.cumsum(axis=0) - self.counts
        self.size = int(self.counts[:, OWNED].sum())
        if (self.size <= 0 or self.size != int(header[7]) or
                np.any(self.counts[:, OWNED] > self.counts[:, CELLS])):
            raise ValueError(f"{mesh.filename}: invalid owned cell counts")

    def cell_data(self, name):
        """Return one mesh array with ghost cells omitted."""
        values = self.file[f"cells/{name}"]
        return np.concatenate([
            values[start:start + owned]
            for start, owned in zip(self.starts[:, CELLS], self.counts[:, OWNED])
        ])

    def box_bounds(self):
        """Return lower and upper Cartesian corners for axis-aligned hexahedra."""
        lower = np.empty((self.size, 3))
        upper = np.empty_like(lower)
        node_coordinates = [self.file[f"nodes/{axis}"] for axis in "xyz"]
        node_indices = self.file["cells/nodes"]
        offsets = self.file["cells/offsets"]
        cell_types = self.file["cells/type"]
        epsilon = np.finfo(node_coordinates[0].dtype).eps
        target = 0
        for start, count in zip(self.starts, self.counts):
            owned = int(count[OWNED])
            if not owned:
                continue
            cells = slice(start[CELLS], start[CELLS] + owned)
            first = start[CELL_OFFSETS]
            cell_offsets = offsets[first:first + owned + 1].astype(np.int64)
            if np.any(cell_types[cells] != HEXA) or np.any(np.diff(cell_offsets) != 8):
                raise ValueError(f"{self.file.filename}: expected axis-aligned hexahedral cells")
            nodes = start[CELL_NODES]
            indices = node_indices[nodes + cell_offsets[0]:nodes + cell_offsets[-1]].reshape(owned, 8)
            local_nodes = slice(start[NODES], start[NODES] + count[NODES])
            points = np.stack([values[local_nodes][indices] for values in node_coordinates], axis=-1)
            lo, hi = points.min(axis=1), points.max(axis=1)
            tolerance = 64 * epsilon * np.maximum(np.abs(lo), np.abs(hi))
            near_corner = np.minimum(points - lo[:, None, :], hi[:, None, :] - points)
            if (not np.all(np.isfinite(points)) or np.any(hi <= lo) or
                    np.any(near_corner > tolerance[:, None, :])):
                raise ValueError(f"{self.file.filename}: expected axis-aligned hexahedral cells")
            lower[target:target + owned] = lo
            upper[target:target + owned] = hi
            target += owned
        return lower, upper

    def snapshot_step(self, path):
        """Read step, physical time and dt from a matching snapshot."""
        with h5py.File(path, "r") as snapshot:
            return snapshot_metadata(snapshot, self.id)

    def read_scalar(self, path, field):
        """Return metadata and owned scalar values, preferring owned_cells."""
        with h5py.File(path, "r") as snapshot:
            step = snapshot_metadata(snapshot, self.id)
            dataset = field_group(snapshot, "owned_cells").get(field)
            if dataset is None:
                dataset = field_group(snapshot, "cells").get(field)
                rows = int(self.counts[:, CELLS].sum())
                from_cells = True
            else:
                rows = self.size
                from_cells = False

            if (not isinstance(dataset, h5py.Dataset) or dataset.shape != (rows, 1)
                    or dataset.dtype.kind != "f" or dataset.dtype.itemsize not in (4, 8)):
                raise ValueError(f"{path}: expected a scalar floating-point field named {field!r}")
            if from_cells:
                counts = self.counts[:, [CELLS, OWNED]]
                values = read_owned_field(dataset, counts, self.size)[:, 0]
            else:
                values = dataset[:, 0]
            if not np.isfinite(values).all():
                raise ValueError(f"{path}: field {field!r} contains nonfinite values")
            return step, values

    def write_snapshot(self, path, step, fields):
        """Write owned scalar arrays as a new, decomposition-bound snapshot."""
        index, time, dt = step
        if not np.isfinite([time, dt]).all() or dt < 0:
            raise ValueError("snapshot time and dt must be finite, with nonnegative dt")
        arrays = {}
        for name, values in fields.items():
            values = np.asarray(values, dtype="<f8")
            if (not name or name in (".", "..") or "/" in name or
                    values.shape != (self.size,) or not np.isfinite(values).all()):
                raise ValueError(f"invalid owned field {name!r}")
            arrays[name] = values[:, None]

        with h5py.File(path, "x") as snapshot:
            meta = snapshot.create_group("meta")
            meta.create_dataset("header", data=[FIELDS_MAGIC, FIELDS_VERSION, index], dtype="<u8")
            meta.create_dataset("decomposition_id", data=self.id, dtype="u1")
            meta.create_dataset("time", data=[time, dt], dtype="<f8")
            owned = snapshot.create_group("fields/owned_cells")
            snapshot.create_group("fields/cells")
            snapshot.create_group("fields/boundary_faces")
            for name, values in arrays.items():
                owned.create_dataset(name, data=values)
            snapshot.flush()
            meta.create_dataset("complete", data=[1], dtype="u1")
