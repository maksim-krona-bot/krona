#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fluenth52cgns.py - converter for Ansys Fluent HDF5 case files (CFF, .cas.h5) to CGNS (HDF5).

Dependencies: numpy, h5py   (pip install numpy h5py)

Usage:
    python fluenth52cgns.py mesh.cas.h5                    # -> mesh.cgns
    python fluenth52cgns.py mesh.cas.h5 -o out.cgns --mode standard
    python fluenth52cgns.py mesh.cas.h5 --mode ngon        # arbitrary polyhedra

Modes (--mode):
    auto      (default) standard elements if all cells are tet/pyr/prism/hex
              (2D: tri/quad), otherwise NGON_n + NFACE_n
    standard  TETRA_4 / PYRA_5 / PENTA_6 / HEXA_8 (2D: TRI_3 / QUAD_4); boundary faces
              are written as TRI_3 / QUAD_4 (2D: BAR_2)
    ngon      all faces as NGON_n, cells as NFACE_n (lossless, any polyhedra)

Fluent boundary zones -> BC_t + Family_t (zone names are kept), cell zones -> Elements_t sections.
Only the mesh is read (a .dat.h5 file is not needed and is ignored). The 3D cells are built with numpy,
without per-cell Python loops. The 2D path is the same as in fluent2cgns.py and is slow for huge meshes.
"""
import argparse
import re
import sys
import time

import numpy as np
import h5py

ET = dict(BAR_2=3, TRI_3=5, QUAD_4=7, TETRA_4=10, PYRA_5=12, PENTA_6=14,
          HEXA_8=17, NGON_n=22, NFACE_n=23)

FLUENT_BC = {2: 'interior', 3: 'wall', 4: 'pressure-inlet', 5: 'pressure-outlet',
             7: 'symmetry', 8: 'periodic-shadow', 9: 'pressure-far-field',
             10: 'velocity-inlet', 12: 'periodic', 14: 'fan', 20: 'mass-flow-inlet',
             24: 'interface', 36: 'outflow'}


BANNER = r'''
 _  __ ____   ___  _   _    _
| |/ /|  _ \ / _ \| \ | |  / \
| ' / | |_) | | | |  \| | / _ \
| . \ |  _ <| |_| | |\  |/ ___ \
|_|\_\|_| \_\\___/|_| \_/_/   \_\

 KRONA  |  Fluent .cas.h5 -> CGNS converter
'''


def log(*a):
    print(*a, file=sys.stderr, flush=True)



# =====================================================================
#  Fluent CFF (HDF5) reader
# =====================================================================
class Mesh:
    pass


def fail(msg):
    raise SystemExit(f'ERROR: {msg}')


def names_of(group):
    """Zone names are stored as one string joined by ';'."""
    if 'name' not in group:
        return []
    v = group['name'][()]
    if isinstance(v, np.ndarray):
        v = b';'.join(x if isinstance(x, bytes) else str(x).encode() for x in v.ravel())
    return (v.decode('utf-8', 'replace') if isinstance(v, bytes) else str(v)).rstrip('\0').split(';')


def attr(obj, name):
    """Integer attribute; Fluent stores them as one-element arrays."""
    return int(np.asarray(obj.attrs[name]).ravel()[0])


def sections(group):
    """[(minId, maxId, section group)] of a faces/* group, sorted by minId."""
    n = attr(group, 'nSections')
    out = []
    for k in range(1, n + 1):
        g = group[str(k)]
        out.append((attr(g, 'minId'), attr(g, 'maxId'), g))
    return sorted(out, key=lambda t: t[0])


def read_cff(path):
    if not h5py.is_hdf5(path):
        fail(f'{path}: not an HDF5 file (the old ASCII .msh is read by fluent2cgns.py)')
    with h5py.File(path, 'r') as f:
        if 'meshes/1' not in f:
            fail(f'{path}: no /meshes/1 group - not a Fluent .cas.h5 case file')
        mesh = f['meshes/1']
        M = Mesh()
        M.dim = attr(mesh, 'dimension')
        nn, nc, nf = (attr(mesh, k) for k in ('nodeCount', 'cellCount', 'faceCount'))
        if M.dim not in (2, 3):
            fail(f'unsupported dimension {M.dim}')

        # ---- nodes ----
        M.coords = np.zeros((nn, M.dim))
        for i in mesh['nodes/zoneTopology/id'][:].tolist():
            d = mesh['nodes/coords'][str(i)]
            lo, hi = attr(d, 'minId'), attr(d, 'maxId')
            M.coords[lo - 1:hi] = d[()][:, :M.dim]

        # ---- cell and face zones ----
        cz = mesh['cells/zoneTopology']
        cnames = names_of(cz)
        M.czones = sorted((dict(id=int(i), first=int(a), last=int(b)) for i, a, b in
                           zip(cz['id'][:], cz['minId'][:], cz['maxId'][:])), key=lambda z: z['first'])
        fz = mesh['faces/zoneTopology']
        fnames = names_of(fz)
        M.fzones = sorted((dict(id=int(i), first=int(a), last=int(b), bct=int(t)) for i, a, b, t in
                           zip(fz['id'][:], fz['minId'][:], fz['maxId'][:], fz['zoneType'][:])),
                          key=lambda z: z['first'])
        M.names = {}
        for ids, nm in ((cz['id'][:], cnames), (fz['id'][:], fnames)):
            for k, i in enumerate(ids.tolist()):
                if k < len(nm) and nm[k]:
                    M.names[i] = ('', nm[k])
        for z in M.fzones:
            M.names[z['id']] = (FLUENT_BC.get(z['bct'], f"type{z['bct']}"),
                                M.names.get(z['id'], ('', ''))[1] or f"{FLUENT_BC.get(z['bct'], 'zone')}_{z['id']}")

        # ---- faces: node counts, nodes, owner cells (1-based, 0 = none) ----
        M.cnt = np.zeros(nf, np.int64)
        nodes, expect = [], 1
        for lo, hi, g in sections(mesh['faces/nodes']):
            if lo != expect:
                fail('face sections are not contiguous - not supported')
            M.cnt[lo - 1:hi] = g['nnodes'][:]
            nodes.append(g['nodes'][:].astype(np.int64))
            expect = hi + 1
        if expect != nf + 1:
            fail(f'face sections cover {expect - 1} faces, header says {nf}')
        M.nodes = np.concatenate(nodes)
        del nodes
        for key in ('c0', 'c1'):
            a = np.zeros(nf, np.int64)
            for lo, hi, d in sections(mesh[f'faces/{key}']):
                a[lo - 1:hi] = d[()]
            setattr(M, key, a)

    exp = 1
    for z in M.fzones:
        if z['first'] != exp:
            fail('face numbering across zones is not contiguous - not supported')
        exp = z['last'] + 1
    M.off = np.concatenate([[0], np.cumsum(M.cnt)])
    M.nfaces = nf
    M.ncells = max(nc, int(M.c0.max()), int(M.c1.max()), max([z['last'] for z in M.czones], default=0))
    if not M.czones:
        M.czones = [dict(id=1, first=1, last=M.ncells)]
    return M


def zone_type(M, z):
    if z['id'] in M.names:
        return M.names[z['id']][0].lower()
    return FLUENT_BC.get(z['bct'], f"type{z['bct']}")


def zone_name(M, z):
    if z['id'] in M.names:
        return M.names[z['id']][1]
    return f"{zone_type(M, z)}_{z['id']}"


def bc_cgns(zt):
    if zt == 'wall':
        return 'BCWall'
    if zt in ('velocity-inlet', 'mass-flow-inlet', 'pressure-inlet', 'inlet-vent', 'intake-fan'):
        return 'BCInflow'
    if zt in ('pressure-outlet', 'outflow', 'outlet-vent', 'exhaust-fan'):
        return 'BCOutflow'
    if 'symmetry' in zt:
        return 'BCSymmetryPlane'
    if 'far-field' in zt:
        return 'BCFarfield'
    return 'FamilySpecified'


# =====================================================================
#  Geometry / topology
# =====================================================================
def face_geometry(M):
    F = M.nfaces
    fc, nr = np.zeros((F, 3)), np.zeros((F, 3))
    for nn in np.unique(M.cnt):
        idx = np.flatnonzero(M.cnt == nn)
        ids = M.nodes[M.off[idx][:, None] + np.arange(nn)] - 1
        P = M.coords[ids]
        fc[idx] = P.mean(axis=1)
        nr[idx] = 0.5 * np.cross(P, np.roll(P, -1, axis=1)).sum(axis=1)
    return fc, nr


def detect_flip(M):
    """True if the face node order gives a normal pointing INTO cell c0."""
    fc, nr = face_geometry(M)
    C = M.ncells
    cc, n = np.zeros((C + 1, 3)), np.zeros(C + 1)
    for c in (M.c0, M.c1):
        m = c > 0
        for k in range(3):
            cc[:, k] += np.bincount(c[m], weights=fc[m, k], minlength=C + 1)
        n += np.bincount(c[m], minlength=C + 1)
    cc[1:] /= np.maximum(n[1:], 1)[:, None]
    m = M.c0 > 0
    s = np.einsum('ij,ij->i', nr[m], fc[m] - cc[M.c0[m]])
    return bool((s < 0).sum() > (s > 0).sum())


def cell_entries(M, flip):
    """(cell, face, whether to reverse nodes so the normal points outward) pairs, grouped by cell."""
    m0, m1 = M.c0 > 0, M.c1 > 0
    e_cell = np.concatenate([M.c0[m0], M.c1[m1]])
    e_face = np.concatenate([np.flatnonzero(m0), np.flatnonzero(m1)])
    e_rev = np.concatenate([np.full(m0.sum(), flip), np.full(m1.sum(), not flip)])
    o = np.argsort(e_cell, kind='stable')
    e_cell, e_face, e_rev = e_cell[o], e_face[o], e_rev[o]
    coff = np.concatenate([[0], np.cumsum(np.bincount(e_cell, minlength=M.ncells + 1)[1:])])
    return e_cell, e_face, e_rev, coff


# ---- building standard elements (CGNS node order), vectorised over cells ----
def padded_faces(M, faces, rev):
    """Node rows (..., 4) of the faces, padded with -1 and reversed where rev is set (normal outward)."""
    cnt = M.cnt[faces][..., None]
    j = np.arange(4)
    start = np.minimum(M.off[faces][..., None] + j, len(M.nodes) - 1)
    a = np.where(j < cnt, M.nodes[start], -1)
    back = np.where(j < cnt, cnt - 1 - j, j)
    return np.where(rev[..., None], np.take_along_axis(a, back, -1), a)


def neighbours(bottom, top, quads):
    """The top node joined to every bottom node by an edge of the side faces quads (n, k, 4)."""
    n = len(quads)
    nxt = np.roll(quads, -1, axis=2)
    U = np.concatenate([quads, nxt], 1).reshape(n, -1)
    V = np.concatenate([nxt, quads], 1).reshape(n, -1)
    in_top = (V[:, :, None] == top[:, None, :]).any(2)
    out = []
    for i in range(bottom.shape[1]):
        m = (U == bottom[:, i:i + 1]) & in_top
        if not m.any(1).all():
            fail('inconsistent cell topology (prism/hex side faces do not connect bottom and top)')
        out.append(V[np.arange(n), m.argmax(1)])
    return np.stack(out, 1)


def build_cells(M, sel, kind, e_face, e_rev, coff):
    nf = (4, 5, 5, 6)[kind]
    idx = coff[sel][:, None] + np.arange(nf)
    F = padded_faces(M, e_face[idx], e_rev[idx])          # (n, nf, 4)
    cnt = (F >= 0).sum(2)
    r = np.arange(len(sel))
    if kind == 0:
        a, b, c, t = F[:, 0, 0], F[:, 0, 1], F[:, 0, 2], F[:, 1, :3]
        apex = np.where((t != a[:, None]) & (t != b[:, None]) & (t != c[:, None]), t, 0).sum(1)
        return np.stack([a, c, b, apex], 1)
    if kind == 1:
        base = F[r, (cnt == 4).argmax(1)]
        tri = F[r, (cnt == 3).argmax(1), :3]
        apex = np.where(~(tri[:, :, None] == base[:, None, :]).any(2), tri, 0).sum(1)
        return np.stack([base[:, 0], base[:, 3], base[:, 2], base[:, 1], apex], 1)
    if kind == 2:
        is_tri = cnt == 3
        tri0 = F[r, is_tri.argmax(1), :3]
        tri1 = F[r, nf - 1 - is_tri[:, ::-1].argmax(1), :3]
        quads = np.take_along_axis(F, np.argsort(is_tri, axis=1, kind='stable')[:, :3, None], 1)
        bottom = tri0[:, [0, 2, 1]]
        return np.concatenate([bottom, neighbours(bottom, tri1, quads)], 1)
    face0 = F[:, 0]
    apart = ~(F[:, :, :, None] == face0[:, None, None, :]).any((2, 3))
    top = F[r, apart.argmax(1)]
    bottom = face0[:, [0, 3, 2, 1]]
    return np.concatenate([bottom, neighbours(bottom, top, F)], 1)


def standard_cells_3d(M, flip, e_cell, e_face, e_rev, coff, kind, used):
    built = {}
    for k in range(4):
        sel = np.flatnonzero(kind == k)
        if len(sel):
            built[k] = (sel, build_cells(M, sel, k, e_face, e_rev, coff))
    secs, ptr = [], 1
    for z in M.czones:
        groups = {}
        for k, (sel, conn) in built.items():
            a, b = np.searchsorted(sel, [z['first'] - 1, z['last']])
            if b > a:
                groups[k] = conn[a:b].ravel()
        zn = M.names.get(z['id'], ('', f"cells_{z['id']}"))[1]
        for k in sorted(groups):
            etn = BUILD3[k]
            n = len(groups[k]) // {'TETRA_4': 4, 'PYRA_5': 5, 'PENTA_6': 6, 'HEXA_8': 8}[etn]
            nm = uniq(used, zn if len(groups) == 1 else f'{zn}_{etn}')
            secs.append(dict(name=nm, etype=ET[etn], start=ptr, end=ptr + n - 1, conn=groups[k]))
            ptr += n
    return secs, ptr


BUILD3 = {0: 'TETRA_4', 1: 'PYRA_5', 2: 'PENTA_6', 3: 'HEXA_8'}


def classify3(M, e_cell, e_face):
    C = M.ncells
    nf = np.bincount(e_cell, minlength=C + 1)[1:]
    ec = M.cnt[e_face]
    nt = np.bincount(e_cell[ec == 3], minlength=C + 1)[1:]
    nq = np.bincount(e_cell[ec == 4], minlength=C + 1)[1:]
    kind = np.full(C, -1, dtype=np.int8)
    kind[(nf == 4) & (nt == 4)] = 0
    kind[(nf == 5) & (nt == 4) & (nq == 1)] = 1
    kind[(nf == 5) & (nt == 2) & (nq == 3)] = 2
    kind[(nf == 6) & (nq == 6)] = 3
    return kind


def uniq(used, name):
    name = name.replace('/', '_')[:32]
    base, i = name, 1
    while name in used:
        suf = f'_{i}'
        name = base[:32 - len(suf)] + suf
        i += 1
    used.add(name)
    return name


def standard_cells_2d(M, used):
    e_cell, e_face, _, coff = cell_entries(M, False)
    nodes_l, off_l = M.nodes.tolist(), M.off.tolist()
    ef, cf = e_face.tolist(), coff.tolist()
    X, Y = M.coords[:, 0].tolist(), M.coords[:, 1].tolist()
    secs, ptr = [], 1
    for z in M.czones:
        groups = {}
        for c in range(z['first'] - 1, z['last']):
            es = [(nodes_l[off_l[f]], nodes_l[off_l[f] + 1]) for f in ef[cf[c]:cf[c + 1]]]
            adj = {}
            for a, b in es:
                adj.setdefault(a, []).append(b)
                adj.setdefault(b, []).append(a)
            prev, cur, poly = None, es[0][0], []
            for _ in range(len(es)):
                poly.append(cur)
                nx = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
                prev, cur = cur, nx
            area = sum(X[poly[i] - 1] * Y[poly[(i + 1) % len(poly)] - 1] -
                       X[poly[(i + 1) % len(poly)] - 1] * Y[poly[i] - 1] for i in range(len(poly)))
            if area < 0:
                poly.reverse()
            groups.setdefault(len(poly), []).extend(poly)
        zn = M.names.get(z['id'], ('', f"cells_{z['id']}"))[1]
        for k in sorted(groups):
            if k not in (3, 4):
                raise SystemExit('2D: only tri/quad cells are supported')
            etn = 'TRI_3' if k == 3 else 'QUAD_4'
            n = len(groups[k]) // k
            nm = uniq(used, zn if len(groups) == 1 else f'{zn}_{etn}')
            secs.append(dict(name=nm, etype=ET[etn], start=ptr, end=ptr + n - 1,
                             conn=np.array(groups[k], dtype=np.int64)))
            ptr += n
    return secs, ptr


def boundary_sections(M, ptr, flip, used):
    secs, bcs, skipped = [], [], 0
    groups = [(2, 'BAR_2')] if M.dim == 2 else [(3, 'TRI_3'), (4, 'QUAD_4')]
    maxnn = groups[-1][0]
    for z in M.fzones:
        zt = zone_type(M, z)
        if zt == 'interior' or z['bct'] == 2:
            continue
        fidx = np.arange(z['first'] - 1, z['last'])
        skipped += int((M.cnt[fidx] > maxnn).sum())
        zn = zone_name(M, z)
        start = ptr
        used_here = [g for g in groups if (M.cnt[fidx] == g[0]).any()]
        for nn, etn in used_here:
            sel = fidx[M.cnt[fidx] == nn]
            ids = M.nodes[M.off[sel][:, None] + np.arange(nn)]
            if M.dim == 3:
                rev = np.where(M.c0[sel] > 0, flip, not flip)
                ids[rev] = ids[rev][:, ::-1]
            nm = uniq(used, zn if len(used_here) == 1 else f'{zn}_{etn}')
            secs.append(dict(name=nm, etype=ET[etn], start=ptr, end=ptr + len(sel) - 1,
                             conn=ids.ravel()))
            ptr += len(sel)
        if ptr > start:
            bcs.append(dict(name=zn, bctype=bc_cgns(zt), start=start, end=ptr - 1))
    if skipped:
        log(f'WARNING: {skipped} polygonal boundary faces (>4 nodes) skipped in standard mode')
    return secs, bcs


# =====================================================================
#  CGNS/HDF5 writer
# =====================================================================
class Writer:
    def __init__(self, path, big):
        self.f = h5py.File(path, 'w', track_order=True)  # keep BC order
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


def write_cgns(path, M, secs, bcs, ncells, args, mode):
    N = len(M.coords)
    total = sum(len(s['conn']) for s in secs)
    big = max(N, total, M.nfaces + ncells) >= 2 ** 31 - 1
    w = Writer(path, big)
    f = w.f
    w.node(f, 'CGNSLibraryVersion', 'CGNSLibraryVersion_t', 'R4', np.array([4.1], dtype='<f4'))
    base = w.i4(f, args.base[:32], 'CGNSBase_t', [M.dim, M.dim])
    zone = w.ints(base, args.zone[:32], 'Zone_t', [N, ncells, 0], shape=(3, 1))
    w.string(zone, 'ZoneType', 'ZoneType_t', 'Unstructured')

    gc = w.node(zone, 'GridCoordinates', 'GridCoordinates_t')
    rt, rn = ('R4', '<f4') if args.single else ('R8', '<f8')
    for k, ax in enumerate('XYZ'[:M.dim]):
        w.node(gc, f'Coordinate{ax}', 'DataArray_t', rt, np.ascontiguousarray(M.coords[:, k] * args.scale, dtype=rn))

    for s in secs:
        e = w.i4(zone, s['name'], 'Elements_t', [s['etype'], 0])
        w.ints(e, 'ElementRange', 'IndexRange_t', [s['start'], s['end']])
        if s.get('offsets') is not None:
            w.ints(e, 'ElementStartOffset', 'DataArray_t', s['offsets'])
        w.ints(e, 'ElementConnectivity', 'DataArray_t', s['conn'])

    if bcs:
        zbc = w.node(zone, 'ZoneBC', 'ZoneBC_t')
        loc = 'FaceCenter' if M.dim == 3 else 'EdgeCenter'
        for b in bcs:
            bn = w.string(zbc, b['name'], 'BC_t', b['bctype'])
            w.ints(bn, 'PointRange', 'IndexRange_t', [b['start'], b['end']], shape=(2, 1))
            w.string(bn, 'GridLocation', 'GridLocation_t', loc)
            w.string(bn, 'FamilyName', 'FamilyName_t', b['name'])
            fam = w.node(base, b['name'], 'Family_t')
            w.string(fam, 'FamilyBC', 'FamilyBC_t', 'UserDefined' if b['bctype'] == 'FamilySpecified' else b['bctype'])
    w.close()


# =====================================================================
def convert(inp, out, args):
    t0 = time.time()
    M = read_cff(inp)
    log(f'{M.dim}D: nodes {len(M.coords)}, faces {M.nfaces}, cells {M.ncells}, '
        f'face zones {len(M.fzones)}, cell zones {len(M.czones)}  ({time.time() - t0:.1f} s)')

    mode = args.mode
    used, secs, bcs = set(), [], []
    if M.dim == 2:
        if mode == 'ngon':
            log('2D: ngon mode is not used, writing standard')
        secs, ptr = standard_cells_2d(M, used)
        b_secs, bcs = boundary_sections(M, ptr, False, used)
        secs += b_secs
        ncells, mode = M.ncells, 'standard'
    else:
        flip = detect_flip(M)
        log(f'Fluent face orientation: normal points {"into" if flip else "out of"} c0 (handled)')
        ent = cell_entries(M, flip)
        e_cell, e_face, e_rev, coff = ent
        kind = classify3(M, e_cell, e_face)
        if mode in ('auto', 'standard'):
            if (kind < 0).any():
                if mode == 'standard':
                    raise SystemExit(f'{int((kind < 0).sum())} cells are not tet/pyr/prism/hex; '
                                     f'use --mode ngon')
                log(f'Found {int((kind < 0).sum())} polyhedral cells -> ngon mode')
                mode = 'ngon'
            else:
                mode = 'standard'
        if mode == 'standard':
            secs, ptr = standard_cells_3d(M, flip, e_cell, e_face, e_rev, coff, kind, used)
            b_secs, bcs = boundary_sections(M, ptr, flip, used)
            secs += b_secs
            ncells = M.ncells
        else:  # NGON_n + NFACE_n
            F = M.nfaces
            secs.append(dict(name=uniq(used, 'NGON_n'), etype=ET['NGON_n'], start=1, end=F,
                             conn=M.nodes, offsets=M.off))
            sign = np.where(e_rev, -1, 1) * (e_face + 1)
            for z in M.czones:
                a, b = coff[z['first'] - 1], coff[z['last']]
                zn = M.names.get(z['id'], ('', f"cells_{z['id']}"))[1]
                secs.append(dict(name=uniq(used, zn), etype=ET['NFACE_n'], start=F + z['first'],
                                 end=F + z['last'], conn=sign[a:b],
                                 offsets=coff[z['first'] - 1:z['last'] + 1] - a))
            for z in M.fzones:
                zt = zone_type(M, z)
                if zt == 'interior' or z['bct'] == 2:
                    continue
                bcs.append(dict(name=uniq(set(), zone_name(M, z)), bctype=bc_cgns(zt),
                                start=z['first'], end=z['last']))
            ncells = M.ncells
    write_cgns(out, M, secs, bcs, ncells, args, mode)
    log(f'Done: {out}  (mode {mode}, sections {len(secs)}, BC {len(bcs)}, {time.time() - t0:.1f} s)')


def main():
    ap = argparse.ArgumentParser(description='Fluent HDF5 case (.cas.h5) -> CGNS (HDF5)')
    ap.add_argument('input')
    ap.add_argument('-o', '--output')
    ap.add_argument('--mode', choices=['auto', 'standard', 'ngon'], default='auto')
    ap.add_argument('--base', default='Base', help='CGNSBase name')
    ap.add_argument('--zone', default='Zone', help='Zone name')
    ap.add_argument('--scale', type=float, default=1.0, help='coordinate multiplier (e.g. 0.001 for mm->m)')
    ap.add_argument('--single', action='store_true', help='write coordinates as float32')
    args = ap.parse_args()
    log(BANNER)
    out = args.output
    if not out:
        stem = re.sub(r'(\.cas)?\.h5$', '', args.input, flags=re.I)
        out = stem + '.cgns'
    convert(args.input, out, args)


if __name__ == '__main__':
    main()