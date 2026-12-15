"""Shared reader for KRONA HDF5 field snapshot metadata and block slices."""

import h5py
import numpy as np

FIELDS_MAGIC = 0x4b524f4e41464c44  # "KRONAFLD"
FIELDS_VERSION = 1


def fail(msg):
    raise SystemExit(f'ERROR: {msg}')


def metadata_array(f, name, length, kind, width):
    dataset = f.get(f'meta/{name}')
    if (not isinstance(dataset, h5py.Dataset) or dataset.shape != (length,) or
            dataset.dtype.kind != kind or dataset.dtype.itemsize != width):
        fail(f'{f.filename}: missing or invalid meta/{name}')
    return dataset[:]


def decomposition_id(f):
    if 'meta/decomposition_id' not in f:
        fail(f'{f.filename}: missing decomposition ID required by --fields')
    value = metadata_array(f, 'decomposition_id', 16, 'u', 1)
    if not value.any():
        fail(f'{f.filename}: invalid decomposition ID')
    return value


def snapshot_metadata(f, expected_id):
    magic, version, step = metadata_array(f, 'header', 3, 'u', 8)
    if magic != FIELDS_MAGIC or version != FIELDS_VERSION:
        fail(f'{f.filename}: expected a KRONA field snapshot (schema version {FIELDS_VERSION})')
    if metadata_array(f, 'complete', 1, 'u', 1)[0] != 1:
        fail(f'{f.filename}: field snapshot is incomplete')
    if not np.array_equal(decomposition_id(f), expected_id):
        fail(f'{f.filename}: field snapshot belongs to a different mesh decomposition')
    current_time, dt = metadata_array(f, 'time', 2, 'f', 8)
    if not np.isfinite(current_time) or not np.isfinite(dt) or dt < 0:
        fail(f'{f.filename}: invalid step time or dt')
    return int(step), float(current_time), float(dt)


def field_group(f, name):
    group = f.get(f'fields/{name}')
    if not isinstance(group, h5py.Group):
        fail(f'{f.filename}: missing or invalid fields/{name}')
    return group


def read_owned_field(dataset, cell_counts, owned_count):
    """Read just the owned prefix of each saved block, skipping ghost copies."""
    values = np.empty((owned_count, dataset.shape[1]), dtype=dataset.dtype)
    source, target = 0, 0
    for cells, owned in cell_counts:
        if owned:
            dataset.read_direct(values, np.s_[source:source + owned, :], np.s_[target:target + owned, :])
        source += cells
        target += owned
    return values
