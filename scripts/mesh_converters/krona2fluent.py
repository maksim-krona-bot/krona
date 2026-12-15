#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
krona2fluent.py - converter for KRONA distributed solver meshes (HDF5, schema version 2) to Ansys Fluent
ASCII .msh / .msh.gz.

Dependencies: numpy, h5py   (pip install numpy h5py)

Usage:
    python krona2fluent.py mesh.h5                    # -> mesh.msh
    python krona2fluent.py mesh.h5 -o out.msh.gz
    python krona2fluent.py mesh.h5 --scale 0.001
    python krona2fluent.py mesh.h5 --bc in=velocity-inlet --bc out=pressure-outlet

All partitions are merged: ghost cells and the second copy of every partition interface face are
dropped, nodes are glued by global ID, cell i of the Fluent mesh has global ID i-1.

One cell zone "fluid" (KRONA stores no cell zones), one face zone per boundary patch.
The Fluent zone type is taken from --bc, otherwise guessed from the patch name and CGNS BC type
(wall if nothing matches). Front/back patches of an extruded 2D mesh become "symmetry".
Faces without a patch go to the wall zone "default-wall".
"""
import argparse
import gzip
import os
import re
import sys
import time

import numpy as np
import h5py

BANNER = r'''
 _  __ ____   ___  _   _    _
| |/ /|  _ \ / _ \| \ | |  / \
| ' / | |_) | | | |  \| | / _ \
| . \ |  _ <| |_| | |\  |/ ___ \
|_|\_\|_| \_\\___/|_| \_/_/   \_\

 KRONA  |  KRONA solver mesh -> Fluent .msh converter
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


def fail(msg):
    raise SystemExit(f'ERROR: {msg}')


# =====================================================================
#  KRONA distributed mesh reader
# =====================================================================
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
        nparts, npatches = header[2], header[6]
        ncells, nnodes_g, nfaces_g = header[7], header[8], header[9]

        d = f['partition/directory'][:].astype(np.int64)
        if d.size != nparts * 19:
            fail('invalid partition directory size')
        d = d.reshape(nparts, 19)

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

    c0, c1, patch, faces = map(np.concatenate, (c0, c1, patch, faces))
    if len(c0) != nfaces_g:
        fail(f'found {len(c0)} faces, header says {nfaces_g}')
    faces = np.where(faces >= 0, np.searchsorted(uid, faces) + 1, -1)     # 1-based node numbers
    return dict(xyz=coords, ctype=ctype, patches=patches, c0=c0, c1=c1, patch=patch, fnodes=faces)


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
    return dict(dim=3, xyz=K['xyz'] * args.scale, fnodes=fnodes[order], c0=c0[order] + 1,
                c1=c1[order] + 1, zone_of=zone_of[order], fz=fz, cnames=['fluid'],
                czone=np.zeros(len(K['ctype']), np.int64), ctype=K['ctype'])


# =====================================================================
#  Fluent ASCII writer
# =====================================================================
CHUNK = 100000


def write_msh(path, m):
    op = gzip.open if path.lower().endswith('.gz') else open
    dim, xyz = m['dim'], m['xyz']
    nn, ncells, nf = len(xyz), len(m['ctype']), len(m['c0'])
    used = set()
    zones45 = []
    with op(path, 'wt', encoding='ascii', errors='replace', newline='\n') as f:
        f.write('(0 "Created by krona2fluent.py")\n')
        f.write(f'(2 {dim})\n')
        f.write(f'(10 (0 1 {nn:x} 0 {dim}))\n')
        f.write(f'(12 (0 1 {ncells:x} 0))\n')
        f.write(f'(13 (0 1 {nf:x} 0))\n')

        fmt = ' '.join(['%.16e'] * dim) + '\n'
        f.write(f'(10 (1 1 {nn:x} 1 {dim})(\n')
        for s in range(0, nn, CHUNK):
            f.write(''.join(fmt % tuple(r) for r in xyz[s:s + CHUNK, :dim].tolist()))
        f.write('))\n')

        zid = 2
        solid = re.compile('solid', re.I)
        for i, name in enumerate(m['cnames']):
            sel = np.flatnonzero(m['czone'] == i)
            first, lst = sel[0] + 1, sel[-1] + 1
            types = m['ctype'][sel]
            kind = 'solid' if solid.search(name) else 'fluid'
            code = 17 if kind == 'solid' else 1
            if (types == types[0]).all():
                f.write(f'(12 ({zid:x} {first:x} {lst:x} {code:x} {types[0]:x}))\n')
            else:
                f.write(f'(12 ({zid:x} {first:x} {lst:x} {code:x} 0)(\n')
                t = types.tolist()
                for s in range(0, len(t), 40):
                    f.write(' '.join(map(str, t[s:s + 40])) + '\n')
                f.write('))\n')
            zones45.append((zid, kind, uniq(used, name)))
            zid += 1

        order = np.argsort(m['zone_of'], kind='stable')
        bounds = np.concatenate([[0], np.cumsum(np.bincount(m['zone_of'], minlength=len(m['fz'])))])
        first = 1
        for i, (name, ftype) in enumerate(m['fz']):
            sel = order[bounds[i]:bounds[i + 1]]
            if not len(sel):
                continue
            a, c0, c1 = m['fnodes'][sel], m['c0'][sel], m['c1'][sel]
            cnt = (a >= 0).sum(1)
            if (cnt > 4).any():
                face_type = 5
            elif (cnt == cnt[0]).all():
                face_type = int(cnt[0])
            else:
                face_type = 0
            prefixed = face_type in (0, 5)
            lst = first + len(sel) - 1
            f.write(f'(13 ({zid:x} {first:x} {lst:x} {FLUENT_BC[ftype]:x} {face_type:x})(\n')
            for s in range(0, len(sel), CHUNK):
                lines = []
                for r, k, x, y in zip(a[s:s + CHUNK].tolist(), cnt[s:s + CHUNK].tolist(),
                                      c0[s:s + CHUNK].tolist(), c1[s:s + CHUNK].tolist()):
                    v = r[:k] + [x, y]
                    if prefixed:
                        v.insert(0, k)
                    lines.append(' '.join(['%x' % n for n in v]))
                f.write('\n'.join(lines) + '\n')
            f.write('))\n')
            zones45.append((zid, ftype, uniq(used, name)))
            log(f'  face zone {zid:3d}  {ftype:18s} {name}  ({len(sel)})')
            zid += 1
            first = lst + 1

        for i, kind, name in zones45:
            f.write(f'(45 ({i} {kind} {name})())\n')
    for i, kind, name in zones45[:len(m['cnames'])]:
        log(f'  cell zone {i:3d}  {kind:18s} {name}')


# =====================================================================
def main():
    ap = argparse.ArgumentParser(description='KRONA distributed solver mesh -> Fluent ASCII .msh')
    ap.add_argument('input')
    ap.add_argument('-o', '--output', help='.msh or .msh.gz')
    ap.add_argument('--scale', type=float, default=1.0, help='coordinate multiplier (e.g. 0.001 for mm->m)')
    ap.add_argument('--bc', action='append', default=[], metavar='NAME=TYPE',
                    help='force the Fluent type of a patch (repeatable)')
    args = ap.parse_args()
    log(BANNER)
    out = args.output or os.path.splitext(args.input)[0] + '.msh'
    if os.path.exists(out) and os.path.samefile(args.input, out):
        fail('output file would overwrite the input, use -o')
    t0 = time.time()
    K = read_krona(args.input)
    m = assemble(K, args)
    log(f"nodes {len(m['xyz'])}, faces {len(m['c0'])}, cells {len(m['ctype'])}, "
        f"patches {len(K['patches'])}  ({time.time() - t0:.1f} s)")
    write_msh(out, m)
    log(f'Done: {out}  ({time.time() - t0:.1f} s)')


if __name__ == '__main__':
    main()
