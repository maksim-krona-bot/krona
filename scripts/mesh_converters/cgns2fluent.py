#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cgns2fluent.py - converter for unstructured CGNS (HDF5) meshes to Ansys Fluent ASCII .msh / .msh.gz.

Dependencies: numpy, h5py   (pip install numpy h5py)

Usage:
    python cgns2fluent.py mesh.cgns                    # -> mesh.msh
    python cgns2fluent.py mesh.cgns -o out.msh.gz
    python cgns2fluent.py mesh.cgns --scale 0.001
    python cgns2fluent.py mesh.cgns --bc inlet=mass-flow-inlet --bc axis=symmetry

Supported:
    3D: TETRA / PYRA / PENTA / HEXA / MIXED / NGON_n + NFACE_n (or NGON_n + ParentElements)
    2D: TRI / QUAD / MIXED / NGON_n (polygonal cells), boundaries as BAR
    Several zones (coincident nodes are merged), CGNS 3.x and 4.x connectivity layouts.
    High-order elements are reduced to their corner nodes.
Not supported: structured zones, ADF-based CGNS (run "cgnsconvert -h in.cgns out.cgns"),
periodic pairing and non-conformal interface definitions (set them up in Fluent).

Element volume sections -> cell zones, BC_t / boundary element sections -> face zones.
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

 KRONA  |  CGNS -> Fluent .msh converter
'''

# CGNS element type -> (family, number of nodes); corner nodes always come first
ELEM = {2: ('NODE', 1), 3: ('BAR', 2), 4: ('BAR', 3), 5: ('TRI', 3), 6: ('TRI', 6),
        7: ('QUAD', 4), 8: ('QUAD', 8), 9: ('QUAD', 9), 10: ('TET', 4), 11: ('TET', 10),
        12: ('PYR', 5), 13: ('PYR', 14), 14: ('PRI', 6), 15: ('PRI', 15), 16: ('PRI', 18),
        17: ('HEX', 8), 18: ('HEX', 20), 19: ('HEX', 27), 21: ('PYR', 13)}
MIXED, NGON, NFACE = 20, 22, 23
CORNERS = dict(NODE=1, BAR=2, TRI=3, QUAD=4, TET=4, PYR=5, PRI=6, HEX=8)
EDIM = dict(NODE=0, BAR=1, TRI=2, QUAD=2, TET=3, PYR=3, PRI=3, HEX=3)

# faces of volume elements (CGNS SIDS numbering, 0-based, outward normals)
FACES = dict(
    TET=[(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)],
    PYR=[(0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
    PRI=[(0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5), (0, 2, 1), (3, 4, 5)],
    HEX=[(0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (0, 4, 7, 3), (4, 5, 6, 7)])

FLUENT_BC = {'interior': 2, 'wall': 3, 'pressure-inlet': 4, 'inlet-vent': 4, 'intake-fan': 4,
             'pressure-outlet': 5, 'exhaust-fan': 5, 'outlet-vent': 5, 'symmetry': 7,
             'pressure-far-field': 9, 'velocity-inlet': 10, 'fan': 14, 'porous-jump': 14,
             'radiator': 14, 'mass-flow-inlet': 20, 'interface': 24, 'outflow': 36, 'axis': 37}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# =====================================================================
#  CGNS/HDF5 tree access
# =====================================================================
def attr(g, key):
    v = g.attrs.get(key, b'')
    if isinstance(v, np.ndarray):
        v = v.tobytes()
    if isinstance(v, str):
        v = v.encode()
    return v.split(b'\0')[0].decode('latin1').strip()


def text(g):
    if g is None or ' data' not in g:
        return ''
    return g[' data'][()].tobytes().split(b'\0')[0].decode('latin1').strip()


def resolve(g):
    """Follow CGNS link nodes (type LK), including links to other files."""
    while attr(g, 'type') == 'LK':
        path = g[' path'][()].tobytes().split(b'\0')[0].decode()
        fname = ''
        if ' file' in g:
            fname = g[' file'][()].tobytes().split(b'\0')[0].decode()
        if fname:
            fname = os.path.join(os.path.dirname(os.path.abspath(g.file.filename)), fname)
            g = h5py.File(fname, 'r')[path]
        else:
            g = g.file[path]
    return g


def children(g, label=None):
    out = []
    for name in g:
        if name.startswith(' '):
            continue
        c = resolve(g[name])
        if isinstance(c, h5py.Group) and (label is None or attr(c, 'label') == label):
            out.append((name, c))
    return out


def child(g, name):
    return resolve(g[name]) if name in g else None


def ints(g, name):
    c = child(g, name)
    return None if c is None else np.asarray(c[' data'][()]).astype(np.int64)


# =====================================================================
#  Zone reader
# =====================================================================
def split_inline(conn, n):
    """CGNS 3.x layout of NGON/NFACE: 'k v1..vk' repeated n times -> (values, counts)."""
    cl, vals, cnt, i = conn.tolist(), [], [], 0
    for _ in range(n):
        k = cl[i]
        vals.extend(cl[i + 1:i + 1 + k])
        cnt.append(k)
        i += k + 1
    return np.array(vals, np.int64), np.array(cnt, np.int64)


def rows(values, counts):
    """Flat list + counts -> 2D array padded with -1."""
    w = int(counts.max()) if len(counts) else 1
    a = np.full((len(counts), w), -1, np.int64)
    a[np.arange(w) < counts[:, None]] = values
    return a


def reverse_rows(a):
    n = (a >= 0).sum(1)[:, None]
    j = np.arange(a.shape[1])
    return np.where(j < n, np.take_along_axis(a, np.clip(n - 1 - j, 0, None), 1), -1)


def pad(blocks):
    if not blocks:
        return np.zeros((0, 1), np.int64)
    w = max(b.shape[1] for b in blocks)
    return np.concatenate([np.pad(b, ((0, 0), (0, w - b.shape[1])), constant_values=-1) for b in blocks])


def read_sections(zone, info):
    """Returns sections sorted by their first element id; connectivity is 1-based."""
    secs = []
    for name, e in children(zone, 'Elements_t'):
        etype = int(e[' data'][()].ravel()[0])
        first, last = ints(e, 'ElementRange').ravel()[:2]
        n = int(last - first + 1)
        conn = ints(e, 'ElementConnectivity').ravel()
        off = ints(e, 'ElementStartOffset')
        s = dict(name=name, etype=etype, first=int(first), n=n)
        if etype in (NGON, NFACE):
            if off is not None:
                off = off.ravel()
                s['values'], s['counts'] = conn[off[0]:off[-1]], np.diff(off)
            else:
                s['values'], s['counts'] = split_inline(conn, n)
            pe = child(e, 'ParentElements')
            if pe is not None:
                s['parents'] = np.asarray(pe[' data'][()], np.int64)[:2].T
        elif etype == MIXED:
            cl, i, groups = conn.tolist(), 0, {}
            for k in range(n):
                t = cl[i]
                if t not in ELEM:
                    raise SystemExit(f'Section {name}: unsupported element type {t}')
                nn = ELEM[t][1]
                g = groups.setdefault(t, ([], []))
                g[0].append(int(first) + k)
                g[1].append(cl[i + 1:i + 1 + nn])
                i += nn + 1
            s['groups'] = [(t, np.array(g[0]), np.array(g[1], np.int64)) for t, g in groups.items()]
        elif etype in ELEM:
            nn = ELEM[etype][1]
            s['groups'] = [(etype, np.arange(first, last + 1), conn.reshape(n, nn))]
        else:
            raise SystemExit(f'Section {name}: unsupported element type {etype} (cubic or higher)')
        if 'groups' in s:
            fixed = []
            for t, ids, a in s['groups']:
                fam, nn = ELEM[t]
                if nn > CORNERS[fam]:
                    info['high_order'] = True
                fixed.append((fam, ids, a[:, :CORNERS[fam]]))
            s['groups'] = fixed
        secs.append(s)
    secs.sort(key=lambda s: s['first'])
    return secs


def cell_name(section):
    return re.sub(r'_(TRI|QUAD|TETRA|PYRA|PENTA|HEXA)_\d+$', '', section)


def read_zone(zname, zone, base, dim, info):
    ztype = text(child(zone, 'ZoneType')) or 'Structured'
    if ztype != 'Unstructured':
        raise SystemExit(f'Zone {zname}: structured zones are not supported (convert to unstructured first)')

    gc = child(zone, 'GridCoordinates')
    if gc is None:
        raise SystemExit(f'Zone {zname}: no GridCoordinates')
    xyz = []
    for ax in 'XYZ':
        c = child(gc, 'Coordinate' + ax)
        if c is None:
            if ax != 'Z' or dim == 3:
                raise SystemExit(f'Zone {zname}: Coordinate{ax} is missing (only Cartesian meshes)')
            xyz.append(np.zeros_like(xyz[0]))
        else:
            xyz.append(np.asarray(c[' data'][()], np.float64).ravel())
    xyz = np.stack(xyz, 1)

    secs = read_sections(zone, info)
    nface = [s for s in secs if s['etype'] == NFACE]
    ngon = [s for s in secs if s['etype'] == NGON]
    top = max([s['first'] + s['n'] for s in secs], default=1)

    names, cells_of = [], []        # cell zone name of every cell
    fc_cell, fc_nodes = [], []      # (cell, outward oriented face)
    surf_ids, surf_nodes, surf_names = [], [], []
    ncells = 0

    def add_cells(n, name):
        nonlocal ncells
        ids = np.arange(ncells, ncells + n)
        ncells += n
        names.extend([name] * n)
        return ids

    def add_surface(ids, a, name):
        surf_ids.append(ids)
        surf_nodes.append(a - 1)
        surf_names.extend([name] * len(ids))

    # ---- standard elements ----
    for s in secs:
        for fam, ids, a in s.get('groups', []):
            if EDIM[fam] == dim:
                c = add_cells(len(a), cell_name(s['name']))
                a = a - 1
                if dim == 3:
                    cells_of.append((c, np.full(len(c), {'TET': 2, 'HEX': 4, 'PYR': 5, 'PRI': 6}[fam])))
                    for tmpl in FACES[fam]:
                        fc_cell.append(c)
                        fc_nodes.append(a[:, tmpl])
                else:
                    add_polygons(a, c, xyz, fc_cell, fc_nodes)
                    cells_of.append((c, np.full(len(c), 1 if fam == 'TRI' else 3)))
            elif EDIM[fam] == dim - 1:
                add_surface(ids, a, s['name'])

    # ---- polygons / polyhedra ----
    if dim == 2:
        for s in ngon:
            c = add_cells(s['n'], cell_name(s['name']))
            cnt = s['counts']
            add_polygons(rows(s['values'] - 1, cnt), c, xyz, fc_cell, fc_nodes)
            cells_of.append((c, np.select([cnt == 3, cnt == 4], [1, 3], 7)))
    elif ngon:
        # table of all NGON faces indexed by element id
        faces = pad([rows(s['values'] - 1, s['counts']) for s in ngon])
        where = np.full(top, -1, np.int64)
        start = 0
        for s in ngon:
            ids = np.arange(s['first'], s['first'] + s['n'])
            where[ids] = np.arange(start, start + s['n'])
            add_surface(ids, faces[start:start + s['n']] + 1, None)
            start += s['n']
        if nface:
            for s in nface:
                c = add_cells(s['n'], cell_name(s['name']))
                cnt, v = s['counts'], s['values']
                who = np.repeat(c, cnt)
                f = where[np.abs(v)]
                if (f < 0).any():
                    raise SystemExit(f'Zone {zname}: NFACE_n refers to faces that do not exist')
                a = faces[f]
                neg = v < 0
                a[neg] = reverse_rows(a[neg])
                fc_cell.append(who)
                fc_nodes.append(a)
                cells_of.append((c, poly_types(who - c[0], (a >= 0).sum(1), len(c))))
        elif all('parents' in s for s in ngon):
            pe = np.concatenate([s['parents'] for s in ngon])
            pids = np.unique(pe[pe > 0])
            c = add_cells(len(pids), 'fluid')
            f0, f1 = np.flatnonzero(pe[:, 0] > 0), np.flatnonzero(pe[:, 1] > 0)
            who = c[np.concatenate([np.searchsorted(pids, pe[f0, 0]), np.searchsorted(pids, pe[f1, 1])])]
            a = np.concatenate([faces[f0], reverse_rows(faces[f1])])
            # make sure the convention matches: total volume must be positive
            if volumes(xyz, a, who, ncells).sum() < 0:
                a = reverse_rows(a)
            fc_cell.append(who)
            fc_nodes.append(a)
            cells_of.append((c, poly_types(who - c[0], (a >= 0).sum(1), len(c))))
        else:
            raise SystemExit(f'Zone {zname}: NGON_n without NFACE_n or ParentElements')

    if not ncells:
        raise SystemExit(f'Zone {zname}: no {dim}D cells found')

    ctype = np.zeros(ncells, np.int64)
    for c, t in cells_of:
        ctype[c] = t

    Z = dict(name=zname, xyz=xyz, names=names, ctype=ctype,
             fc_cell=np.concatenate(fc_cell), fc_nodes=pad(fc_nodes),
             surf_ids=np.concatenate(surf_ids) if surf_ids else np.zeros(0, np.int64),
             surf_nodes=pad(surf_nodes), surf_names=surf_names, top=top)
    Z['bcs'] = read_bcs(zone, base)
    return Z


def add_polygons(a, cells, xyz, fc_cell, fc_nodes):
    """2D cells -> their edges, traversed counter-clockwise."""
    n = (a >= 0).sum(1)
    j = np.arange(a.shape[1])
    valid = j < n[:, None]
    nxt = np.take_along_axis(a, np.where(j + 1 < n[:, None], j + 1, 0), 1)
    o = xyz[a[:, :1], :2]
    p, q = xyz[a, :2] - o, xyz[nxt, :2] - o
    area = np.where(valid, p[..., 0] * q[..., 1] - q[..., 0] * p[..., 1], 0).sum(1)
    cw = area < 0
    e = np.stack([np.where(cw[:, None], nxt, a), np.where(cw[:, None], a, nxt)], 2)
    fc_nodes.append(e[valid])
    fc_cell.append(np.repeat(cells, n))


def poly_types(local_cell, face_len, n):
    """Fluent element type of every polyhedron from its face composition."""
    nf = np.bincount(local_cell, minlength=n)
    nt = np.bincount(local_cell[face_len == 3], minlength=n)
    nq = np.bincount(local_cell[face_len == 4], minlength=n)
    return np.select([(nf == 4) & (nt == 4), (nf == 6) & (nq == 6),
                      (nf == 5) & (nt == 4) & (nq == 1), (nf == 5) & (nt == 2) & (nq == 3)],
                     [2, 4, 5, 6], 7)


def volumes(xyz, a, cell, ncells):
    """Signed cell volumes from outward oriented faces (divergence theorem)."""
    n = (a >= 0).sum(1)
    centre = np.zeros((len(a), 3))
    for k in np.unique(n):
        m = n == k
        centre[m] = xyz[a[m, :k]].mean(1)
    cc = np.stack([np.bincount(cell, centre[:, k], ncells) for k in range(3)], 1)
    cc /= np.maximum(np.bincount(cell, minlength=ncells), 1)[:, None]
    vol = np.zeros(ncells)
    for k in np.unique(n):
        m = n == k
        p = xyz[a[m, :k]] - centre[m][:, None]
        area = 0.5 * np.cross(p, np.roll(p, -1, 1)).sum(1)
        vol += np.bincount(cell[m], np.einsum('ij,ij->i', area, centre[m] - cc[cell[m]]) / 3, ncells)
    return vol


def family_bc(base, family):
    fam = child(base, family) if family else None
    if fam is None:
        return ''
    for _, c in children(fam, 'FamilyBC_t'):
        return text(c)
    return ''


def read_bcs(zone, base):
    out = []
    zbc = child(zone, 'ZoneBC')
    if zbc is None:
        return out
    for name, bc in children(zbc, 'BC_t'):
        family = next((text(c) for _, c in children(bc, 'FamilyName_t')), '')
        bctype = text(bc)
        if bctype in ('', 'FamilySpecified', 'UserDefined'):
            bctype = family_bc(base, family) or bctype
        loc = text(child(bc, 'GridLocation')) or 'Vertex'
        ids = None
        for key in ('PointRange', 'ElementRange', 'PointList', 'ElementList'):
            v = ints(bc, key)
            if v is None:
                continue
            v = v.ravel()
            ids = np.arange(v[0], v[1] + 1) if key.endswith('Range') else v
            if key.startswith('Element'):
                loc = 'FaceCenter'
            break
        if ids is None:
            log(f'WARNING: BC {name} has no point list, skipped')
            continue
        out.append(dict(name=family or name, bctype=bctype, vertex=loc == 'Vertex', ids=ids))
    return out


# =====================================================================
#  Assembly of the global mesh
# =====================================================================
def merge_nodes(xyz, tol):
    """old node -> representative node for points closer than tol (per coordinate)."""
    d = np.array([0.5773, 0.5791, 0.5756])
    key = xyz @ d
    o = np.argsort(key, kind='stable')
    k, p = key[o], xyz[o]
    I, J, shift = [], [], 1
    while shift < len(o):
        near = k[shift:] - k[:-shift] <= tol * d.sum()
        if not near.any():
            break
        i = np.flatnonzero(near)
        same = (np.abs(p[i] - p[i + shift]) <= tol).all(1)
        I.append(o[i[same]])
        J.append(o[i[same] + shift])
        shift += 1
    rep = np.arange(len(xyz))
    if I:
        I, J = np.concatenate(I), np.concatenate(J)
        while True:
            old = rep.copy()
            m = np.minimum(rep[I], rep[J])
            np.minimum.at(rep, I, m)
            np.minimum.at(rep, J, m)
            rep = rep[rep]
            if np.array_equal(old, rep):
                break
    return rep


def face_keys(a, width):
    a = np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=-1)
    s = np.ascontiguousarray(np.sort(a, 1))
    return s.view(np.dtype((np.void, s.dtype.itemsize * width))).ravel()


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


def read_cgns(path, args):
    if not h5py.is_hdf5(path):
        raise SystemExit('Not an HDF5 file. If it is an ADF-based CGNS, convert it first: '
                         'cgnsconvert -h in.cgns out.cgns')
    info = {}
    with h5py.File(path, 'r') as f:
        bases = children(f, 'CGNSBase_t')
        if not bases:
            raise SystemExit('No CGNSBase_t node - is this really a CGNS file?')
        if len(bases) > 1:
            log(f'WARNING: {len(bases)} bases found, only "{bases[0][0]}" is converted')
        base = bases[0][1]
        dim = int(base[' data'][()].ravel()[0])
        if dim not in (2, 3):
            raise SystemExit(f'Cell dimension {dim} is not supported')
        zones = [read_zone(n, z, base, dim, info) for n, z in children(base, 'Zone_t')]
    if not zones:
        raise SystemExit('No zones found')
    if info.get('high_order'):
        log('WARNING: high-order elements reduced to corner nodes (the mesh is linear now)')
    return dim, zones


def assemble(dim, zones, args):
    # ---- nodes ----
    node_off = np.cumsum([0] + [len(z['xyz']) for z in zones])
    xyz = np.concatenate([z['xyz'] for z in zones])
    if dim == 2 and np.ptp(xyz[:, 2]) > 1e-8 * max(np.ptp(xyz[:, :2]), 1e-300):
        raise SystemExit('2D mesh is not in a plane z = const')
    tol = args.merge_tol
    if tol is None:
        tol = 1e-8 * np.linalg.norm(np.ptp(xyz, axis=0)) if len(zones) > 1 else 0
    rep = merge_nodes(xyz, tol) if tol > 0 else np.arange(len(xyz))
    if (rep != np.arange(len(xyz))).any():
        log(f'Merged {int((rep != np.arange(len(xyz))).sum())} coincident nodes (tol {tol:.3g})')

    def shift(a, k):
        return np.where(a >= 0, rep[np.clip(a, 0, None) + node_off[k]], -1)

    # ---- cell zones ----
    owners = {}
    for k, z in enumerate(zones):
        for n in set(z['names']):
            owners.setdefault(n, set()).add(k)
    labels = []
    for z in zones:
        labels += [f"{z['name']}-{n}" if len(owners[n]) > 1 else n for n in z['names']]
    cnames = list(dict.fromkeys(labels))
    lookup = {n: i for i, n in enumerate(cnames)}
    czone = np.array([lookup[n] for n in labels])
    order = np.argsort(czone, kind='stable')      # new cell number -> old
    newnum = np.empty_like(order)
    newnum[order] = np.arange(1, len(order) + 1)
    cell_off = np.cumsum([0] + [len(z['names']) for z in zones])
    ctype = np.concatenate([z['ctype'] for z in zones])[order]
    czone = czone[order]
    ncells = len(order)

    # ---- faces ----
    a = pad([shift(z['fc_nodes'], k) for k, z in enumerate(zones)])
    cell = np.concatenate([newnum[z['fc_cell'] + cell_off[k]] for k, z in enumerate(zones)])
    srt = np.argsort(cell, kind='stable')
    a, cell = a[srt], cell[srt]

    if dim == 3:
        vol = volumes(xyz, a, cell - 1, ncells)
        bad = vol < 0
        if bad.any():
            # elements written with mirrored node order: turn all their faces around
            log(f'WARNING: {int(bad.sum())} cells had negative volume, orientation fixed')
            m = bad[cell - 1]
            a[m] = reverse_rows(a[m])
            vol = volumes(xyz, a, cell - 1, ncells)
        if (vol <= 0).any():
            log(f'WARNING: {int((vol <= 0).sum())} cells have non-positive volume - check the mesh')
        log(f'Total volume: {vol.sum() * args.scale ** 3:.6g}')

    width = a.shape[1]
    keys = face_keys(a, width)
    ukeys, first, inv, count = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    if (count > 2).any():
        raise SystemExit(f'{int((count > 2).sum())} faces are shared by more than two cells '
                         f'(non-manifold mesh or too large --merge-tol)')
    nf = len(ukeys)
    last = np.zeros(nf, np.int64)
    last[inv] = np.arange(len(inv))           # last (= second) occurrence of each face
    c0 = cell[first]
    c1 = np.where(count == 2, cell[last], 0)
    fnodes = a[first]
    if dim == 3:                              # Fluent: right-hand normal points into c0
        fnodes = reverse_rows(fnodes)         # (2D: c0 is on the left of the edge, keep as is)

    def find(sa):
        """node rows -> face index or -1."""
        if not len(sa) or (sa >= 0).sum(1).max() > width:
            return np.full(len(sa), -1)
        sa = sa[:, :width]
        k = face_keys(sa, width)
        pos = np.clip(np.searchsorted(ukeys, k), 0, nf - 1)
        return np.where(ukeys[pos] == k, pos, -1)

    # ---- face zones ----
    zone_of = np.full(nf, -1, np.int64)
    fz, fz_index = [], {}

    def fzone(name, ftype):
        if (name, ftype) not in fz_index:
            fz_index[name, ftype] = len(fz)
            fz.append((name, ftype))
        return fz_index[name, ftype]

    overrides = dict(x.split('=', 1) for x in args.bc)
    for name, t in overrides.items():
        if t not in FLUENT_BC:
            raise SystemExit(f'Unknown Fluent BC type "{t}". Known: {", ".join(FLUENT_BC)}')

    def ftype(name, bctype):
        return overrides.get(name) or guess_type(name, bctype)

    surf = []
    for k, z in enumerate(zones):
        idx = find(shift(z['surf_nodes'], k))
        by_id = np.full(z['top'], -1, np.int64)
        by_id[z['surf_ids']] = idx
        surf.append((idx, by_id))

    # 1) BCs given by face elements, 2) BCs given by vertices
    for vertex in (False, True):
        for k, z in enumerate(zones):
            for b in z['bcs']:
                if b['vertex'] != vertex:
                    continue
                if vertex:
                    mark = np.zeros(len(xyz) + 1, bool)
                    mark[-1] = True           # padding
                    mark[rep[b['ids'] - 1 + node_off[k]]] = True
                    sel = np.flatnonzero((c1 == 0) & (zone_of < 0) & mark[fnodes].all(1))
                else:
                    by_id = surf[k][1]
                    ids = b['ids'][(b['ids'] > 0) & (b['ids'] < len(by_id))]
                    sel = by_id[ids]
                    if len(ids) != len(b['ids']) or (sel < 0).any():
                        log(f"WARNING: BC {b['name']}: some elements are not faces of any cell")
                    sel = sel[sel >= 0]
                if not len(sel):
                    log(f"WARNING: BC {b['name']} is empty, skipped")
                    continue
                zone_of[sel] = fzone(b['name'], ftype(b['name'], b['bctype']))

    # 3) boundary element sections without BC
    for k, z in enumerate(zones):
        idx = surf[k][0]
        for name in dict.fromkeys(z['surf_names']):
            if name is None:
                continue
            sel = idx[np.array([n == name for n in z['surf_names']])]
            sel = sel[sel >= 0]
            sel = sel[zone_of[sel] < 0]
            outer = sel[c1[sel] == 0]
            if len(outer):
                zone_of[outer] = fzone(cell_name(name), ftype(cell_name(name), ''))
            inner = sel[c1[sel] > 0]
            inner = inner[czone[c0[inner] - 1] != czone[c1[inner] - 1]]
            if len(inner):
                zone_of[inner] = fzone(cell_name(name), overrides.get(cell_name(name), 'interior'))

    # 4) everything else
    rest = np.flatnonzero((zone_of < 0) & (c1 == 0))
    if len(rest):
        log(f'WARNING: {len(rest)} boundary faces belong to no BC -> wall "default-wall"')
        zone_of[rest] = fzone('default-wall', 'wall')
    rest = np.flatnonzero(zone_of < 0)
    if len(rest):
        z0, z1 = czone[c0[rest] - 1], czone[c1[rest] - 1]
        pair = np.minimum(z0, z1) * len(cnames) + np.maximum(z0, z1)
        for p in np.unique(pair):
            i, j = divmod(int(p), len(cnames))
            nm = f'interior-{cnames[i]}' if i == j else f'interior-{cnames[i]}-{cnames[j]}'
            zone_of[rest[pair == p]] = fzone(nm, 'interior')

    # ---- drop unused nodes, renumber ----
    used = np.zeros(len(xyz), bool)
    used[fnodes[fnodes >= 0]] = True
    remap = np.cumsum(used)
    fnodes = np.where(fnodes >= 0, remap[np.clip(fnodes, 0, None)], -1)
    return dict(dim=dim, xyz=xyz[used] * args.scale, fnodes=fnodes, c0=c0, c1=c1,
                zone_of=zone_of, fz=fz, cnames=cnames, czone=czone, ctype=ctype)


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
        f.write('(0 "Created by cgns2fluent.py")\n')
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
    ap = argparse.ArgumentParser(description='CGNS (HDF5) -> Fluent ASCII .msh')
    ap.add_argument('input')
    ap.add_argument('-o', '--output', help='.msh or .msh.gz')
    ap.add_argument('--scale', type=float, default=1.0, help='coordinate multiplier (e.g. 0.001 for mm->m)')
    ap.add_argument('--merge-tol', type=float, default=None,
                    help='merge nodes closer than this (input units); default: automatic for '
                         'multi-zone files, 0 disables')
    ap.add_argument('--bc', action='append', default=[], metavar='NAME=TYPE',
                    help='force the Fluent type of a face zone (repeatable)')
    args = ap.parse_args()
    log(BANNER)
    out = args.output or os.path.splitext(args.input)[0] + '.msh'
    t0 = time.time()
    dim, zones = read_cgns(args.input, args)
    m = assemble(dim, zones, args)
    log(f"{dim}D: nodes {len(m['xyz'])}, faces {len(m['c0'])}, cells {len(m['ctype'])}, "
        f"CGNS zones {len(zones)}  ({time.time() - t0:.1f} s)")
    write_msh(out, m)
    log(f'Done: {out}  ({time.time() - t0:.1f} s)')


if __name__ == '__main__':
    main()
