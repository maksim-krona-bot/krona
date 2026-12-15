#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
krona2cgns.py - converter for KRONA distributed solver meshes (HDF5, schema version 2) to CGNS (HDF5).

Dependencies: numpy, h5py   (pip install numpy h5py)

Usage:
    python krona2cgns.py mesh.h5                      # -> mesh.cgns
    python krona2cgns.py mesh.h5 -o out.cgns
    python krona2cgns.py mesh.h5 --mode mixed         # keep the global cell order for hybrid meshes
    python krona2cgns.py mesh.h5 --partition          # add the partition ID of every cell

Modes (--mode):
    standard  (default) one section per element type: TETRA_4 / PYRA_5 / PENTA_6 / HEXA_8,
              boundary faces as TRI_3 / QUAD_4. In hybrid meshes cells are grouped by type,
              in ascending global ID order inside each group.
    mixed     one MIXED volume section, cell i of the CGNS zone has global ID i-1;
              boundary faces are the same as in standard mode

All partitions are merged into one zone: ghost cells are dropped and nodes are glued by global ID.
Boundary patches -> BC_t + Family_t (names, families and BC types are kept).
Halo plan, internal faces and geometric metrics are solver data and are not exported.
"""
import argparse
import os
import sys
import time

import numpy as np
import h5py

# CGNS ElementType_t
ET = dict(TRI_3=5, QUAD_4=7, TETRA_4=10, PYRA_5=12, PENTA_6=14, HEXA_8=17, MIXED=20)

# KRONA CellType -> (CGNS element name, node count). Node order in KRONA already follows CGNS SIDS.
CELLS = {0: ('TETRA_4', 4), 1: ('PYRA_5', 5), 2: ('PENTA_6', 6), 3: ('HEXA_8', 8)}
FACES = {4: ('TRI_3', 3), 5: ('QUAD_4', 4)}

# CGNS BCType_t names; KRONA stores them in Patch::source_type
BC_TYPES = {
    'Null', 'UserDefined', 'BCAxisymmetricWedge', 'BCDegenerateLine', 'BCDegeneratePoint',
    'BCDirichlet', 'BCExtrapolate', 'BCFarfield', 'BCGeneral', 'BCInflow', 'BCInflowSubsonic',
    'BCInflowSupersonic', 'BCNeumann', 'BCOutflow', 'BCOutflowSubsonic', 'BCOutflowSupersonic',
    'BCSymmetryPlane', 'BCSymmetryPolar', 'BCTunnelInflow', 'BCTunnelOutflow', 'BCWall',
    'BCWallInviscid', 'BCWallViscous', 'BCWallViscousHeatFlux', 'BCWallViscousIsothermal',
    'FamilySpecified',
}

MAGIC = 0x4b524f4e414d4553  # "KRONAMES"
VERSION = 2

# Columns of /partition/directory: 13 slice lengths followed by 6 per-block metadata fields
(CELLS_N, CELL_INDICES, NODES_N, FACES_N, FACE_INDICES, PEERS, SEND_INDICES, RECV_INDICES,
 PATCH_INDICES, CELL_OFFSETS, FACE_OFFSETS, PEER_OFFSETS, PATCH_OFFSETS,
 OWNED, OWNED_NODES, INTERNAL_FACES, INNER_FACES, GROUPED, FLIPPED) = range(19)


BANNER = r'''
 _  __ ____   ___  _   _    _
| |/ /|  _ \ / _ \| \ | |  / \
| ' / | |_) | | | |  \| | / _ \
| . \ |  _ <| |_| | |\  |/ ___ \
|_|\_\|_| \_\\___/|_| \_/_/   \_\

 KRONA  |  KRONA solver mesh -> CGNS converter
'''


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def fail(msg):
    raise SystemExit(f'ERROR: {msg}')


# =====================================================================
#  KRONA distributed mesh reader
# =====================================================================
class Mesh:
    pass


def csr_take(values, starts, counts):
    """values[starts[i] : starts[i] + counts[i]] for all i, concatenated."""
    total = int(counts.sum())
    shift = np.repeat(starts - (np.cumsum(counts) - counts), counts)
    return values[shift + np.arange(total, dtype=np.int64)]


def read_krona(path):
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

        M = Mesh()
        M.nparts = header[2]
        M.geom_bits = header[5]
        npatches = header[6]
        M.ncells, nnodes_g = header[7], header[8]
        nbfaces_g = header[10]

        d = f['partition/directory'][:].astype(np.int64)
        if d.size != M.nparts * 19:
            fail('invalid partition directory size')
        d = d.reshape(M.nparts, 19)

        def blocks(name, column):
            """Dataset split into per-partition slices (stored in partition order)."""
            a = f[name][:]
            if len(a) != d[:, column].sum():
                fail(f'{name}: {len(a)} entries, directory says {d[:, column].sum()}')
            return np.split(a, np.cumsum(d[:, column])[:-1])

        ctype = blocks('cells/type', CELLS_N)
        cgid = blocks('cells/gid', CELLS_N)
        coff = blocks('cells/offsets', CELL_OFFSETS)
        cnodes = blocks('cells/nodes', CELL_INDICES)
        ngid = blocks('nodes/gid', NODES_N)
        xyz = [blocks(f'nodes/{a}', NODES_N) for a in 'xyz']
        fowner = blocks('faces/owner', FACES_N)
        ftype = blocks('faces/type', FACES_N)
        fpatch = blocks('faces/patch', FACES_N)
        foff = blocks('faces/offsets', FACE_OFFSETS)
        fnodes = blocks('faces/nodes', FACE_INDICES)

        soff = f['patches/string_offsets'][:].astype(np.int64)
        sbytes = f['patches/string_bytes'][:].tobytes()
        if len(soff) != 3 * npatches + 1:
            fail('invalid patch string table')
        strings = [sbytes[soff[i]:soff[i + 1]].decode('utf-8', 'replace') for i in range(3 * npatches)]
        M.patches = [dict(name=strings[3 * i], family=strings[3 * i + 1], source_type=strings[3 * i + 2])
                     for i in range(npatches)]

    # ---- cells: keep owned cells only, translate local node IDs to global ones ----
    gids, types, counts, conn = [], [], [], []
    bf_gid, bf_type, bf_patch, bf_count, bf_conn = [], [], [], [], []
    node_ids, node_xyz = [], []

    for p in range(M.nparts):
        own, inner = d[p, OWNED], d[p, INNER_FACES]
        node_gid = ngid[p].astype(np.int64)
        offsets = coff[p].astype(np.int64)
        end = offsets[own]
        gids.append(cgid[p][:own].astype(np.int64))
        types.append(ctype[p][:own])
        counts.append(np.diff(offsets[:own + 1]))
        conn.append(node_gid[cnodes[p][:end]])

        # boundary faces are the suffix [inner_faces, faces); node order is outward from the owner
        offsets = foff[p].astype(np.int64)
        bf_gid.append(cgid[p][fowner[p][inner:]].astype(np.int64))
        bf_type.append(ftype[p][inner:])
        bf_patch.append(fpatch[p][inner:].astype(np.int64))
        bf_count.append(np.diff(offsets[inner:]))
        bf_conn.append(node_gid[fnodes[p][offsets[inner]:]])

        node_ids.append(node_gid)
        node_xyz.append(np.column_stack([xyz[k][p] for k in range(3)]))

    # ---- glue partitions: order cells by global ID ----
    gids = np.concatenate(gids)
    if len(gids) != M.ncells:
        fail(f'partitions own {len(gids)} cells, header says {M.ncells}')
    order = np.argsort(gids, kind='stable')
    if not np.array_equal(gids[order], np.arange(M.ncells)):
        fail('owned cell global IDs are not a permutation of 0..n_cells-1')

    types = np.concatenate(types)
    counts = np.concatenate(counts)
    conn = np.concatenate(conn)
    starts = np.cumsum(counts) - counts
    M.cell_type = types[order]
    M.cell_count = counts[order]
    M.cell_conn = csr_take(conn, starts[order], M.cell_count)

    for t in np.unique(M.cell_type):
        if int(t) not in CELLS or (M.cell_count[M.cell_type == t] != CELLS[int(t)][1]).any():
            fail(f'unsupported cell type {int(t)} or wrong number of nodes')

    cell_part = np.repeat(np.arange(M.nparts, dtype=np.int32), d[:, OWNED])
    M.cell_part = cell_part[order]

    # ---- glue nodes by global ID (shared and ghost copies are identical) ----
    node_ids = np.concatenate(node_ids)
    node_xyz = np.concatenate(node_xyz)
    uid, first = np.unique(node_ids, return_index=True)
    M.coords = node_xyz[first]
    if len(uid) != nnodes_g:
        # source nodes not referenced by any cell are not stored in the mesh: renumber densely
        log(f'WARNING: {nnodes_g - len(uid)} nodes are not used by any cell and are dropped')
    M.cell_conn = np.searchsorted(uid, M.cell_conn)

    # ---- boundary faces: deterministic order, independent of the partitioning ----
    M.bf_type = np.concatenate(bf_type)
    M.bf_patch = np.concatenate(bf_patch)
    M.bf_count = np.concatenate(bf_count)
    M.bf_gid = np.concatenate(bf_gid)
    bconn = np.concatenate(bf_conn)
    if len(M.bf_type) != nbfaces_g:
        fail(f'found {len(M.bf_type)} boundary faces, header says {nbfaces_g}')
    bstarts = np.cumsum(M.bf_count) - M.bf_count
    o = np.argsort(M.bf_gid, kind='stable')
    M.bf_type, M.bf_patch, M.bf_count, M.bf_gid = M.bf_type[o], M.bf_patch[o], M.bf_count[o], M.bf_gid[o]
    M.bf_conn = np.searchsorted(uid, csr_take(bconn, bstarts[o], M.bf_count))
    M.bf_start = np.cumsum(M.bf_count) - M.bf_count
    return M


# =====================================================================
#  Sections
# =====================================================================
def uniq(used, name):
    name = name.replace('/', '_')[:32] or 'unnamed'
    base, i = name, 1
    while name in used:
        suf = f'_{i}'
        name = base[:32 - len(suf)] + suf
        i += 1
    used.add(name)
    return name


def cell_sections(M, mode, used):
    """Returns sections and the KRONA global cell ID of every CGNS cell."""
    starts = np.cumsum(M.cell_count) - M.cell_count
    kinds = [int(k) for k in np.unique(M.cell_type)]

    if mode == 'mixed':
        n = M.ncells
        offsets = np.concatenate([[0], np.cumsum(M.cell_count + 1)])
        conn = np.empty(offsets[-1], dtype=np.int64)
        tags = np.zeros(max(CELLS) + 1, dtype=np.int64)
        for k, (etn, _) in CELLS.items():
            tags[k] = ET[etn]
        is_node = np.ones(len(conn), dtype=bool)
        is_node[offsets[:-1]] = False
        conn[offsets[:-1]] = tags[M.cell_type]
        conn[is_node] = M.cell_conn + 1
        sec = dict(name=uniq(used, 'cells'), etype=ET['MIXED'], start=1, end=n, conn=conn, offsets=offsets)
        return [sec], np.arange(n)

    secs, ids, ptr = [], [], 1
    for k in kinds:
        etn, nper = CELLS[k]
        sel = np.flatnonzero(M.cell_type == k)
        conn = csr_take(M.cell_conn, starts[sel], M.cell_count[sel]) + 1
        name = uniq(used, 'cells' if len(kinds) == 1 else f'cells_{etn}')
        secs.append(dict(name=name, etype=ET[etn], start=ptr, end=ptr + len(sel) - 1, conn=conn))
        ids.append(sel)
        ptr += len(sel)
    return secs, np.concatenate(ids)


def boundary_sections(M, ptr, used):
    """One section per (patch, face type); BC_t covers the contiguous range of its patch."""
    secs, bcs = [], []
    groups = list(enumerate(M.patches))
    if (M.bf_patch < 0).any():
        groups.append((-1, None))  # exterior faces without a source patch: elements only, no BC

    bc_names = set()
    for pid, patch in groups:
        fidx = np.flatnonzero(M.bf_patch == pid)
        if patch is None:
            zn = 'unlabelled'
            log(f'Note: {len(fidx)} boundary faces have no patch, written without BC')
        else:
            zn = uniq(bc_names, patch['name'])
            if not len(fidx):
                log(f'WARNING: patch "{patch["name"]}" has no faces, skipped')
                continue
        start = ptr
        here = [(t, v) for t, v in FACES.items() if (M.bf_type[fidx] == t).any()]
        if sum(int((M.bf_type[fidx] == t).sum()) for t, _ in here) != len(fidx):
            fail(f'patch "{zn}": only TRI and QUAD boundary faces are supported')
        for t, (etn, nper) in here:
            sel = fidx[M.bf_type[fidx] == t]
            if (M.bf_count[sel] != nper).any():
                fail(f'patch "{zn}": wrong number of nodes in a {etn} face')
            conn = csr_take(M.bf_conn, M.bf_start[sel], M.bf_count[sel]) + 1
            name = uniq(used, zn if len(here) == 1 else f'{zn}_{etn}')
            secs.append(dict(name=name, etype=ET[etn], start=ptr, end=ptr + len(sel) - 1, conn=conn))
            ptr += len(sel)
        if patch is not None:
            bctype = patch['source_type']
            if bctype not in BC_TYPES:
                bctype = 'UserDefined'
            bcs.append(dict(name=zn, family=patch['family'], bctype=bctype, start=start, end=ptr - 1))
    return secs, bcs


# =====================================================================
#  CGNS/HDF5 writer
# =====================================================================
class Writer:
    def __init__(self, path, big):
        self.f = h5py.File(path, 'w', track_order=True)  # keep BC (patch) order
        self.I = 'I8' if big else 'I4'
        r = self.f
        r.attrs.create('name', b'HDF5 MotherNode', dtype='S33')
        r.attrs.create('label', b'Root Node of HDF5 File', dtype='S33')
        r.attrs.create('type', b'MT', dtype='S3')
        r.create_dataset(' format', data=np.frombuffer(b'IEEE_LITTLE_END'.ljust(32, b'\0'), dtype=np.int8))
        r.create_dataset(' hdf5version',
                         data=np.frombuffer(f'HDF5 Version {h5py.version.hdf5_version}'.encode().ljust(32, b'\0')[:32],
                                            dtype=np.int8))

    def node(self, parent, name, label, ctype='MT', data=None):
        g = parent.create_group(name, track_order=True)
        g.attrs.create('name', name.encode(), dtype='S33')
        g.attrs.create('label', label.encode(), dtype='S33')
        g.attrs.create('type', ctype.encode(), dtype='S3')
        g.attrs.create('flags', np.array([1], dtype=np.int32))
        if data is not None:
            g.create_dataset(' data', data=data)
        return g

    def ints(self, parent, name, label, arr, shape=None):
        dt = '<i8' if self.I == 'I8' else '<i4'
        a = np.asarray(arr, dtype=dt)
        if shape:
            a = a.reshape(shape)
        return self.node(parent, name, label, self.I, a)

    def i4(self, parent, name, label, arr):
        return self.node(parent, name, label, 'I4', np.asarray(arr, dtype='<i4'))

    def string(self, parent, name, label, s):
        return self.node(parent, name, label, 'C1', np.frombuffer(s.encode('ascii', 'replace'), dtype=np.int8).copy())

    def close(self):
        self.f.close()


def write_cgns(path, M, secs, bcs, cell_ids, args):
    N = len(M.coords)
    total = sum(len(s['conn']) for s in secs)
    big = max(N, total, secs[-1]['end']) >= 2 ** 31 - 1
    w = Writer(path, big)
    f = w.f
    w.node(f, 'CGNSLibraryVersion', 'CGNSLibraryVersion_t', 'R4', np.array([4.1], dtype='<f4'))
    base = w.i4(f, args.base[:32], 'CGNSBase_t', [3, 3])
    zone = w.ints(base, args.zone[:32], 'Zone_t', [N, M.ncells, 0], shape=(3, 1))
    w.string(zone, 'ZoneType', 'ZoneType_t', 'Unstructured')

    gc = w.node(zone, 'GridCoordinates', 'GridCoordinates_t')
    single = args.single or M.geom_bits == 32
    rt, rn = ('R4', '<f4') if single else ('R8', '<f8')
    for k, ax in enumerate('XYZ'):
        w.node(gc, f'Coordinate{ax}', 'DataArray_t', rt, np.ascontiguousarray(M.coords[:, k] * args.scale, dtype=rn))

    for s in secs:
        e = w.i4(zone, s['name'], 'Elements_t', [s['etype'], 0])
        w.ints(e, 'ElementRange', 'IndexRange_t', [s['start'], s['end']])
        if s.get('offsets') is not None:
            w.ints(e, 'ElementStartOffset', 'DataArray_t', s['offsets'])
        w.ints(e, 'ElementConnectivity', 'DataArray_t', s['conn'])

    if bcs:
        zbc = w.node(zone, 'ZoneBC', 'ZoneBC_t')
        families = set()
        for b in bcs:
            bn = w.string(zbc, b['name'], 'BC_t', b['bctype'])
            w.ints(bn, 'PointRange', 'IndexRange_t', [b['start'], b['end']], shape=(2, 1))
            w.string(bn, 'GridLocation', 'GridLocation_t', 'FaceCenter')
            family = b['family'].replace('/', '_')[:32]
            if not family:
                continue
            w.string(bn, 'FamilyName', 'FamilyName_t', family)
            if family not in families and family != args.zone[:32]:
                families.add(family)
                fam = w.node(base, family, 'Family_t')
                w.string(fam, 'FamilyBC', 'FamilyBC_t',
                         'UserDefined' if b['bctype'] == 'FamilySpecified' else b['bctype'])

    if args.partition:
        sol = w.node(zone, 'Partitioning', 'FlowSolution_t')
        w.string(sol, 'GridLocation', 'GridLocation_t', 'CellCenter')
        w.node(sol, 'PartitionId', 'DataArray_t', 'I4', np.ascontiguousarray(M.cell_part[cell_ids], dtype='<i4'))
    w.close()


# =====================================================================
def convert(inp, out, args):
    t0 = time.time()
    M = read_krona(inp)
    log(f'Partitions {M.nparts}, nodes {len(M.coords)}, cells {M.ncells}, '
        f'boundary faces {len(M.bf_type)}, patches {len(M.patches)}  ({time.time() - t0:.1f} s)')

    used = {'ZoneType', 'GridCoordinates', 'ZoneBC', 'Partitioning'}
    secs, cell_ids = cell_sections(M, args.mode, used)
    b_secs, bcs = boundary_sections(M, M.ncells + 1, used)
    secs += b_secs
    if args.mode == 'standard' and not np.array_equal(cell_ids, np.arange(M.ncells)):
        log('Note: hybrid mesh, cells are regrouped by type (use --mode mixed to keep global IDs)')
    write_cgns(out, M, secs, bcs, cell_ids, args)
    log(f'Done: {out}  (mode {args.mode}, sections {len(secs)}, BC {len(bcs)}, {time.time() - t0:.1f} s)')


def main():
    ap = argparse.ArgumentParser(description='KRONA distributed solver mesh -> CGNS (HDF5)')
    ap.add_argument('input')
    ap.add_argument('-o', '--output')
    ap.add_argument('--mode', choices=['standard', 'mixed'], default='standard')
    ap.add_argument('--base', default='Base', help='CGNSBase name')
    ap.add_argument('--zone', default='Zone', help='Zone name')
    ap.add_argument('--scale', type=float, default=1.0, help='coordinate multiplier (e.g. 0.001 for mm->m)')
    ap.add_argument('--single', action='store_true', help='write coordinates as float32')
    ap.add_argument('--partition', action='store_true', help='write the PartitionId cell field')
    args = ap.parse_args()
    log(BANNER)
    out = args.output
    if not out:
        out = os.path.splitext(args.input)[0] + '.cgns'
    if os.path.exists(out) and os.path.samefile(args.input, out):
        fail('output file would overwrite the input, use -o')
    convert(args.input, out, args)


if __name__ == '__main__':
    main()
