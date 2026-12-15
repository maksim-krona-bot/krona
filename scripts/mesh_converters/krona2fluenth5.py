#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
krona2fluenth5.py - converter for KRONA distributed solver meshes (HDF5, schema version 2) to the Ansys Fluent
HDF5 case format (CFF, .cas.h5), optionally with a matching solution file (.dat.h5).

Dependencies: numpy, h5py   (pip install numpy h5py)

Usage:
    python krona2fluenth5.py mesh.h5                  # -> mesh.cas.h5
    python krona2fluenth5.py mesh.h5 -o out.cas.h5
    python krona2fluenth5.py mesh.h5 --fields step_42.h5 -o out.cas.h5  # also writes out.dat.h5
    python krona2fluenth5.py mesh.h5 --scale 0.001
    python krona2fluenth5.py mesh.h5 --bc in=velocity-inlet --bc out=pressure-outlet

Same mesh model as krona2fluent.py: all partitions merged, ghost cells and duplicated interface faces dropped,
one cell zone "fluid", one face zone per boundary patch plus "interior-fluid", cell i has global ID i-1.
Faces and cells are numbered as in the ASCII .msh file; the file is binary, so it is much smaller and faster.

The case contains the mesh and zone types. Solution data use the case's cell and face numbering.
See scripts/KRONA2FLUENTH5.md for field mapping and reader support.
"""
import argparse
import os
import re
import sys
import tempfile
import time

import numpy as np
import h5py

from detail.krona_snapshot import decomposition_id, fail, field_group, read_owned_field, snapshot_metadata

BANNER = r'''
 _  __ ____   ___  _   _    _
| |/ /|  _ \ / _ \| \ | |  / \
| ' / | |_) | | | |  \| | / _ \
| . \ |  _ <| |_| | |\  |/ ___ \
|_|\_\|_| \_\\___/|_| \_/_/   \_\

 KRONA  |  KRONA solver mesh and fields -> Fluent CFF converter
'''

# KRONA CellType -> (number of nodes, Fluent element type); TET, PYRA, PRISM, HEXA
CELLS = {0: (4, 2), 1: (5, 5), 2: (6, 6), 3: (8, 4)}

FLUENT_BC = {'interior': 2, 'wall': 3, 'pressure-inlet': 4, 'inlet-vent': 4, 'intake-fan': 4,
             'pressure-outlet': 5, 'exhaust-fan': 5, 'outlet-vent': 5, 'symmetry': 7,
             'pressure-far-field': 9, 'velocity-inlet': 10, 'fan': 14, 'porous-jump': 14,
             'radiator': 14, 'mass-flow-inlet': 20, 'interface': 24, 'outflow': 36, 'axis': 37}

MAGIC = 0x4b524f4e414d4553  # "KRONAMES"
VERSION = 2

# Columns of /partition/directory: 13 slice lengths followed by 6 per-block metadata fields
(CELLS_N, CELL_INDICES, NODES_N, FACES_N, FACE_INDICES, PEERS, SEND_INDICES, RECV_INDICES,
 PATCH_INDICES, CELL_OFFSETS, FACE_OFFSETS, PEER_OFFSETS, PATCH_OFFSETS,
 OWNED, OWNED_NODES, INTERNAL_FACES, INNER_FACES, GROUPED, FLIPPED) = range(19)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# =====================================================================
#  KRONA distributed mesh reader
# =====================================================================
def read_krona(path, with_fields=False):
    if not h5py.is_hdf5(path):
        fail(f'{path}: not an HDF5 file')
    with h5py.File(path, 'r') as f:
        if 'meta/header' not in f or 'partition/directory' not in f:
            fail(f'{path}: not a KRONA solver mesh')
        header = [int(x) for x in f['meta/header'][:]]
        if len(header) != 16 or header[0] != MAGIC:
            fail(f'{path}: not a KRONA solver mesh (bad signature)')
        if header[1] != VERSION:
            fail(f'unsupported mesh schema version {header[1]} (expected {VERSION})')
        nparts, npatches = header[2], header[6]
        ncells, nnodes_g, nfaces_g = header[7], header[8], header[9]
        if ncells == 0:
            fail('Fluent export requires at least one owned cell')

        d = f['partition/directory'][:].astype(np.int64)
        if d.size != nparts * 19:
            fail('invalid partition directory size')
        d = d.reshape(nparts, 19)
        if with_fields:
            mesh_id = decomposition_id(f)
            if (d[:, OWNED] < 0).any() or (d[:, OWNED] > d[:, CELLS_N]).any():
                fail('invalid owned cell counts in the partition directory')
            boundary_counts = d[:, FACES_N] - d[:, INNER_FACES]
            if (boundary_counts < 0).any() or boundary_counts.sum() != header[10]:
                fail('invalid boundary face counts in the partition directory')

        def blocks(name, column):
            """Dataset split into per-partition slices (stored in partition order)."""
            a = f[name][:]
            if len(a) != d[:, column].sum():
                fail(f'{name}: {len(a)} entries, directory says {d[:, column].sum()}')
            return np.split(a, np.cumsum(d[:, column])[:-1])

        ctype = blocks('cells/type', CELLS_N)
        cgid = blocks('cells/gid', CELLS_N)
        ngid = blocks('nodes/gid', NODES_N)
        xyz = [blocks(f'nodes/{a}', NODES_N) for a in 'xyz']
        fowner = blocks('faces/owner', FACES_N)
        fneigh = blocks('faces/neighbour', FACES_N)
        fpatch = blocks('faces/patch', FACES_N)
        foff = blocks('faces/offsets', FACE_OFFSETS)
        fnodes = blocks('faces/nodes', FACE_INDICES)

        soff = f['patches/string_offsets'][:].astype(np.int64)
        sbytes = f['patches/string_bytes'][:].tobytes()
        if len(soff) != 3 * npatches + 1:
            fail('invalid patch string table')
        strings = [sbytes[soff[i]:soff[i + 1]].decode('utf-8', 'replace') for i in range(3 * npatches)]
        patches = [dict(name=strings[3 * i], source_type=strings[3 * i + 2]) for i in range(npatches)]

    gids, types, c0, c1, patch, faces, node_ids, node_xyz = [], [], [], [], [], [], [], []
    for p in range(nparts):
        own = d[p, OWNED]
        cell_gid = cgid[p].astype(np.int64)
        node_gid = ngid[p].astype(np.int64)
        gids.append(cell_gid[:own])
        types.append(ctype[p][:own])

        owner, neigh = fowner[p].astype(np.int64), fneigh[p].astype(np.int64)
        if with_fields:
            inner = d[p, INNER_FACES]
            if inner < 0 or (neigh[:inner] < 0).any() or (neigh[inner:] >= 0).any():
                fail(f'block {p}: expected all boundary faces at the end of the block')
        a = cell_gid[owner]
        b = np.where(neigh >= 0, cell_gid[np.maximum(neigh, 0)], -1)
        # a partition interface face is stored on both sides: keep the one owned by the smaller ID
        keep = (neigh < own) | (a < b)
        offsets = foff[p].astype(np.int64)
        count = np.diff(offsets)
        rows = np.full((len(owner), 4), -1, np.int64)
        for n in np.unique(count):
            if n not in (3, 4):
                fail(f'faces with {n} nodes are not supported')
            sel = np.flatnonzero(count == n)
            rows[sel, :n] = node_gid[fnodes[p][offsets[sel][:, None] + np.arange(n)]]
        c0.append(a[keep])
        c1.append(b[keep])
        patch.append(fpatch[p][keep].astype(np.int64))
        faces.append(rows[keep])

        node_ids.append(node_gid)
        node_xyz.append(np.column_stack([xyz[k][p] for k in range(3)]))

    # ---- cells ordered by global ID ----
    gids = np.concatenate(gids)
    order = np.argsort(gids, kind='stable')
    if len(gids) != ncells or not np.array_equal(gids[order], np.arange(ncells)):
        fail('owned cell global IDs are not a permutation of 0..n_cells-1')
    types = np.concatenate(types)[order]
    ctype = np.zeros(ncells, np.int64)
    for t in np.unique(types):
        if int(t) not in CELLS:
            fail(f'unsupported cell type {int(t)}')
        ctype[types == t] = CELLS[int(t)][1]

    # ---- glue nodes by global ID ----
    uid, first = np.unique(np.concatenate(node_ids), return_index=True)
    coords = np.concatenate(node_xyz)[first]
    if len(uid) != nnodes_g:
        log(f'WARNING: {nnodes_g - len(uid)} nodes are not used by any cell and are dropped')

    kept_face_counts = [len(block) for block in c0]
    c0, c1, patch, faces = map(np.concatenate, (c0, c1, patch, faces))
    if len(c0) != nfaces_g:
        fail(f'found {len(c0)} faces, header says {nfaces_g}')
    faces = np.where(faces >= 0, np.searchsorted(uid, faces) + 1, -1)     # 1-based node numbers
    mesh = dict(xyz=coords, ctype=ctype, patches=patches, c0=c0, c1=c1, patch=patch, fnodes=faces)
    if with_fields:
        mesh.update(decomposition_id=mesh_id, cell_input_rows=order, cell_counts=d[:, [CELLS_N, OWNED]],
                    kept_face_counts=np.asarray(kept_face_counts), boundary_counts=boundary_counts)
    return mesh


# =====================================================================
#  Assembly of the global mesh
# =====================================================================
def reverse_rows(a):
    n = (a >= 0).sum(1)[:, None]
    j = np.arange(a.shape[1])
    return np.where(j < n, np.take_along_axis(a, np.clip(n - 1 - j, 0, None), 1), -1)


def guess_type(name, bctype):
    n = name.lower().replace('_', '-')
    if n in FLUENT_BC:
        return n
    for t in ('pressure-far-field', 'pressure-outlet', 'pressure-inlet', 'velocity-inlet',
              'mass-flow-inlet', 'outflow', 'interface'):
        if t in n:
            return t
    b = bctype
    if b.startswith('BCWall'):
        return 'wall'
    if b.startswith('BCSymmetry'):
        return 'symmetry'
    if b.startswith('BCFarfield'):
        return 'pressure-far-field'
    if b.startswith('BCAxisymmetric'):
        return 'axis'
    if b.startswith(('BCInflow', 'BCTunnelInflow')):
        return 'pressure-inlet' if 'pressure' in n else 'mass-flow-inlet' if 'mass' in n else 'velocity-inlet'
    if b.startswith(('BCOutflow', 'BCTunnelOutflow', 'BCExtrapolate')):
        return 'pressure-outlet'
    for pat, t in ((r'wall', 'wall'), (r'inlet|inflow', 'velocity-inlet'), (r'outlet', 'pressure-outlet'),
                   (r'(^|-)sym', 'symmetry'), (r'far-?field', 'pressure-far-field'),
                   (r'(^|-)interior', 'interior')):
        if re.search(pat, n):
            return t
    return 'wall'


def uniq(used, name):
    name = re.sub(r'[^\w\-.:]', '_', name) or 'zone'
    base, i = name, 1
    while name in used:
        name = f'{base}_{i}'
        i += 1
    used.add(name)
    return name


def patch_type(patch, overrides):
    if patch['name'] in overrides:
        return overrides[patch['name']]
    if patch['source_type'] == 'ExtrusionCap':
        return 'symmetry'
    return guess_type(patch['name'], patch['source_type'])


def assemble(K, args):
    if any('=' not in entry for entry in args.bc):
        fail('--bc expects NAME=TYPE')
    overrides = dict(x.split('=', 1) for x in args.bc)
    known = [p['name'] for p in K['patches']]
    for name, t in overrides.items():
        if t not in FLUENT_BC:
            fail(f'unknown Fluent BC type "{t}". Known: {", ".join(FLUENT_BC)}')
        if name not in known:
            fail(f'--bc: no patch "{name}". Patches: {", ".join(known)}')

    c0, c1, patch, fnodes = K['c0'], K['c1'], K['patch'], K['fnodes']
    # KRONA: face normal points out of the owner. Fluent: right-hand normal points into c0.
    # Interior faces are oriented from the smaller to the larger cell ID, independently of partitioning.
    swap = (c1 >= 0) & (c1 < c0)
    fnodes = np.where(swap[:, None], fnodes, reverse_rows(fnodes))
    c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)

    # face zones: interior, one per patch, faces without a patch
    zone_of = np.where(c1 >= 0, 0, np.where(patch >= 0, patch + 1, len(known) + 1))
    fz = [('interior-fluid', 'interior')]
    fz += [(p['name'], patch_type(p, overrides)) for p in K['patches']]
    fz.append(('default-wall', 'wall'))
    nrest = int((zone_of == len(known) + 1).sum())
    if nrest:
        log(f'WARNING: {nrest} boundary faces have no patch -> wall "default-wall"')

    order = np.lexsort((c1, c0, zone_of))
    bounds = np.concatenate([[0], np.cumsum(np.bincount(zone_of, minlength=len(fz)))])
    mesh = dict(dim=3, xyz=K['xyz'] * args.scale, fnodes=fnodes[order], c0=c0[order] + 1,
                c1=c1[order] + 1, face_zone_bounds=bounds, fz=fz, cnames=['fluid'],
                czone=np.zeros(len(K['ctype']), np.int64), ctype=K['ctype'])
    if 'cell_input_rows' in K:
        # The retained faces of each block still end with all its boundary faces.
        # Subtract the retained interior prefix through that block to index the field rows.
        boundary_faces = order[bounds[1]:]
        kept_ends = np.cumsum(K['kept_face_counts'])
        blocks = np.searchsorted(kept_ends, boundary_faces, side='right')
        interior_ends = np.cumsum(K['kept_face_counts'] - K['boundary_counts'])
        mesh.update(decomposition_id=K['decomposition_id'], cell_input_rows=K['cell_input_rows'],
                    cell_counts=K['cell_counts'], boundary_input_rows=boundary_faces - interior_ends[blocks])
    return mesh


# =====================================================================
#  Fluent CFF (HDF5) writer
# =====================================================================
BLOCK = 2_000_000


def attrs(obj, **kw):
    for k, v in kw.items():
        obj.attrs.create(k, v)


def zone_table(group, **cols):
    """Dataset-per-column table of zones, as stored in .../zoneTopology."""
    group.attrs.create('nZones', np.uint64(len(next(iter(cols.values()))[0])))
    for k, (v, dt) in cols.items():
        if dt == 'S':
            group.create_dataset(k, data=np.bytes_(';'.join(v)))
        else:
            group.create_dataset(k, data=np.asarray(v, dtype=dt))


def write_cas(path, m):
    dim, xyz = m['dim'], m['xyz']
    nn, ncells, nf = len(xyz), len(m['ctype']), len(m['c0'])
    used = set()
    with h5py.File(path, 'w') as f:
        f.create_group('settings')
        mesh = f.create_group('meshes/1')
        attrs(mesh, dimension=np.int32(dim), nodeOffset=np.uint64(0), nodeCount=np.uint64(nn),
              cellOffset=np.uint64(0), cellCount=np.uint64(ncells),
              faceOffset=np.uint64(0), faceCount=np.uint64(nf))

        # ---- nodes: one zone with id 1 ----
        zone_table(mesh.create_group('nodes/zoneTopology'), id=([1], '<i4'), dimension=([dim], '<u8'),
                   minId=([1], '<u8'), maxId=([nn], '<u8'))
        coords = mesh.create_dataset('nodes/coords/1', data=np.ascontiguousarray(xyz[:, :dim], dtype='<f8'))
        attrs(coords, minId=np.uint64(1), maxId=np.uint64(nn))

        # ---- cell zones ----
        zid = 2
        ids, lo, hi, ctypes, names = [], [], [], [], []
        mixed = []                                     # (zone minId, maxId, per-cell types)
        for i, name in enumerate(m['cnames']):
            sel = np.flatnonzero(m['czone'] == i)
            types = m['ctype'][sel]
            ids.append(zid)
            lo.append(sel[0] + 1)
            hi.append(sel[-1] + 1)
            names.append(uniq(used, name))
            if (types == types[0]).all():
                ctypes.append(int(types[0]))
            else:
                ctypes.append(0)
                mixed.append((int(sel[0] + 1), int(sel[-1] + 1), types))
            zid += 1
        nz = len(ids)
        zone_table(mesh.create_group('cells/zoneTopology'), id=(ids, '<i4'), dimension=([dim] * nz, '<u8'),
                   minId=(lo, '<u8'), maxId=(hi, '<u8'), cellType=(ctypes, '<i4'),
                   childZoneId=([0] * nz, '<i4'), name=(names, 'S'))
        ct = mesh.create_group('cells/ctype')
        ct.attrs.create('nSections', np.uint64(len(mixed)))
        for k, (a, b, types) in enumerate(mixed, 1):
            g = ct.create_group(str(k))
            attrs(g, elementType=np.int16(0), minId=np.uint64(a), maxId=np.uint64(b))
            g.create_dataset('cell-types', data=types.astype('<i2'))

        # ---- face zones (faces are already sorted by zone) ----
        bounds = m['face_zone_bounds']
        ids, lo, hi, btype, ftype, names = [], [], [], [], [], []
        first = 1
        for i, (name, kind) in enumerate(m['fz']):
            a, b = bounds[i], bounds[i + 1]
            if a == b:
                continue
            cnt = (m['fnodes'][a:b] >= 0).sum(1)
            ids.append(zid)
            lo.append(first)
            hi.append(first + (b - a) - 1)
            btype.append(FLUENT_BC[kind])
            ftype.append(int(cnt[0]) if (cnt == cnt[0]).all() else 0)
            names.append(uniq(used, name))
            log(f'  face zone {zid:3d}  {kind:18s} {name}  ({b - a})')
            zid += 1
            first += b - a
        nz = len(ids)
        zone_table(mesh.create_group('faces/zoneTopology'), id=(ids, '<i4'), dimension=([dim - 1] * nz, '<u8'),
                   minId=(lo, '<u8'), maxId=(hi, '<u8'), zoneType=(btype, '<i4'), faceType=(ftype, '<i4'),
                   childZoneId=([0] * nz, '<i4'), shadowZoneId=([0] * nz, '<i4'), flags=([0] * nz, '<i4'),
                   name=(names, 'S'))

        # ---- face connectivity and neighbours, one section each, written in blocks ----
        fn = mesh.create_group('faces/nodes')
        fn.attrs.create('nSections', np.uint64(1))
        sec = fn.create_group('1')
        attrs(sec, minId=np.uint64(1), maxId=np.uint64(nf))
        nnodes = sec.create_dataset('nnodes', shape=(nf,), dtype='<i2')
        total = int((m['fnodes'] >= 0).sum())
        nodes = sec.create_dataset('nodes', shape=(total,), dtype='<u4')
        pos = 0
        for s in range(0, nf, BLOCK):
            a = m['fnodes'][s:s + BLOCK]
            nnodes[s:s + len(a)] = (a >= 0).sum(1)
            v = a[a >= 0]
            nodes[pos:pos + len(v)] = v
            pos += len(v)
        for name, key in (('c0', 'c0'), ('c1', 'c1')):
            g = mesh.create_group(f'faces/{name}')
            g.attrs.create('nSections', np.uint64(1))
            d = g.create_dataset('1', data=m[key].astype('<u4'))
            attrs(d, minId=np.uint64(1), maxId=np.uint64(nf))


# =====================================================================
#  Fluent CFF solution data
# =====================================================================
NATIVE_FIELDS = {
    ('density', 1): ('SV_DENSITY',),
    ('pressure', 1): ('SV_P',),
    ('temperature', 1): ('SV_T',),
    ('velocity', 3): ('SV_U', 'SV_V', 'SV_W'),
}
FIELD_TYPES = {('f', 4), ('f', 8), ('i', 4), ('i', 8), ('u', 4), ('u', 8)}


def cff_string(group, name, value):
    encoded = value.encode('utf-8')
    return group.create_dataset(name, data=[encoded], dtype=f'S{len(encoded) + 1}')


def write_result_variable(group, name, values, input_rows, ranges):
    variable = group.create_group(name)
    attrs(variable, nSections=np.array([len(ranges)], dtype='<u8'))
    offset = ranges[0][0]
    for section, (start, stop) in enumerate(ranges, 1):
        count = stop - start
        dataset = variable.create_dataset(str(section), shape=(count,), dtype=values.dtype.newbyteorder('<'))
        attrs(dataset, minId=np.array([start + 1], dtype='<u8'),
              maxId=np.array([stop], dtype='<u8'), chunkDim=np.array([count], dtype='<u8'))
        for row in range(start, stop, BLOCK):
            end = min(row + BLOCK, stop)
            dataset[row - start:end - start] = values[input_rows[row - offset:end - offset]]


def write_result_fields(group, sources, input_rows, ranges):
    """Write one scalar CFF variable per component, with sections in mesh ID order."""
    attrs(group, version=np.array([1], dtype='<i4'))
    labels = []
    used = set()
    for fields, rows, cell_counts in sources:
        for name in sorted(fields):
            field = fields[name]
            if (not isinstance(field, h5py.Dataset) or field.ndim != 2 or
                    field.shape[0] != rows or field.shape[1] == 0):
                fail(f'{fields.name}/{name}: expected shape ({rows}, components) with at least one component')
            if (field.dtype.kind, field.dtype.itemsize) not in FIELD_TYPES:
                fail(f'{field.name}: unsupported field type {field.dtype}')
            if not ranges:
                continue

            components = field.shape[1]
            native = NATIVE_FIELDS.get((name, components), ()) if field.dtype.kind == 'f' else ()
            if native and used.isdisjoint(native):
                names = native
                used.update(names)
            else:
                base = 'KRONA_' + re.sub(r'[^A-Za-z0-9_]', '_', name)
                names = [uniq(used, f'{base}_{c + 1}' if components > 1 else base)
                         for c in range(components)]
            labels.extend(names)

            values = (read_owned_field(field, cell_counts, len(input_rows))
                      if cell_counts is not None and rows != len(input_rows) else field[:])
            for component, label in enumerate(names):
                write_result_variable(group, label, values[:, component], input_rows, ranges)
            del values
    cff_string(group, 'fields', ';'.join(labels) + ';' if labels else '')
    return len(labels)


def write_dat(path, case_name, m, snapshot):
    step, current_time, dt = snapshot_metadata(snapshot, m['decomposition_id'])
    owned = field_group(snapshot, 'owned_cells')
    cells = field_group(snapshot, 'cells')
    boundary = field_group(snapshot, 'boundary_faces')
    ncells = len(m['cell_input_rows'])
    nboundary = len(m['boundary_input_rows'])

    with h5py.File(path, 'w') as f:
        settings = f.create_group('settings')
        version = np.array([2], dtype='<i4')
        attrs(cff_string(settings, 'Case File', case_name), version=version)
        attrs(cff_string(settings, 'Data Variables',
                         f'(37 (\n(flow-time {current_time!r})\n(time-step {step})\n'
                         f'(physical-time-step {dt!r})\n(operating-pressure 0.)\n))'), version=version)
        results = f.create_group('results')
        attrs(results, version=np.array([1], dtype='<i4'))
        domain = results.create_group('1')
        attrs(domain, version=version)
        phase = domain.create_group('phase-1')
        attrs(phase, phaseId=np.array([1], dtype='<i2'))

        cell_sources = [(owned, ncells, None), (cells, int(m['cell_counts'][:, 0].sum()), m['cell_counts'])]
        cell_arrays = write_result_fields(phase.create_group('cells'), cell_sources,
                                          m['cell_input_rows'], [(0, ncells)])
        # Zone zero contains the interior faces. Keep the global face numbering on each patch.
        bounds = m['face_zone_bounds']
        face_ranges = [(int(a), int(b)) for a, b in zip(bounds[1:-1], bounds[2:]) if a != b]
        face_arrays = write_result_fields(phase.create_group('faces'), [(boundary, nboundary, None)],
                                          m['boundary_input_rows'], face_ranges)
    log(f'  step {step}, time {current_time:g}, dt {dt:g}: {cell_arrays} cell and {face_arrays} face arrays')


# =====================================================================
def main():
    ap = argparse.ArgumentParser(description='KRONA distributed solver mesh and fields -> Fluent CFF')
    ap.add_argument('input')
    ap.add_argument('-o', '--output', help='output case (.cas.h5)')
    ap.add_argument('--fields', metavar='SNAPSHOT.h5', help='export matching KRONA fields to a companion .dat.h5')
    ap.add_argument('--scale', type=float, default=1.0, help='coordinate multiplier (e.g. 0.001 for mm->m)')
    ap.add_argument('--bc', action='append', default=[], metavar='NAME=TYPE',
                    help='force the Fluent type of a patch (repeatable)')
    args = ap.parse_args()
    log(BANNER)
    out = args.output or os.path.splitext(args.input)[0] + '.cas.h5'
    with_fields = args.fields is not None
    if with_fields and not out.endswith('.cas.h5'):
        fail('--fields requires an output path ending in .cas.h5')
    data_out = out[:-len('.cas.h5')] + '.dat.h5' if with_fields else None
    inputs = [args.input, args.fields] if with_fields else [args.input]
    outputs = [out, data_out] if with_fields else [out]
    for path in outputs:
        if os.path.isdir(path):
            fail(f'{path}: output path is a directory')
        for source in inputs:
            if (os.path.realpath(path) == os.path.realpath(source) or
                    (os.path.exists(path) and os.path.exists(source) and os.path.samefile(path, source))):
                fail(f'{path}: output would overwrite an input, use -o')
    t0 = time.time()
    try:
        m = assemble(read_krona(args.input, with_fields), args)
        log(f"nodes {len(m['xyz'])}, faces {len(m['c0'])}, cells {len(m['ctype'])}  ({time.time() - t0:.1f} s)")
        with tempfile.TemporaryDirectory(prefix='.krona2fluenth5-', dir=os.path.dirname(os.path.abspath(out))) as tmp:
            case_stage = os.path.join(tmp, 'case.h5')
            if with_fields:
                data_stage = os.path.join(tmp, 'data.h5')
                with h5py.File(args.fields, 'r') as snapshot:
                    write_dat(data_stage, os.path.basename(out), m, snapshot)
            write_cas(case_stage, m)
            os.replace(case_stage, out)
            if with_fields:
                os.replace(data_stage, data_out)
    except (OSError, KeyError) as exc:
        fail(str(exc))
    log(f'Done: {", ".join(outputs)}  ({time.time() - t0:.1f} s)')


if __name__ == '__main__':
    main()
