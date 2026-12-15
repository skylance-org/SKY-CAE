"""Close the gaps of bonded interfaces in the mesh before the ties are written.

Why: a CalculiX *TIE with ADJUST=NO joins a slave node to the point of the master surface
opposite it, wherever that is. When the two are apart (a design clearance, or a slave node
against the chords of a coarse curved master) the tie is not invariant under rotation: the two
parts cannot rotate together without straining the joint by (rotation x offset). Summed over
thousands of tied nodes that acts like a rotational spring to the ground, with a stiffness
growing with the offset squared. On the DH06 assembly it was as stiff as the thin ABS nose tube
itself: a 10 N load at the nose tip reached the supports as if it acted 340 mm further aft, and
the two lug reactions came out swapped. ADJUST=YES, which moves the slave nodes onto the master
in CalculiX, folds the elements next to the moved nodes.

What: the slave nodes that face their master (projection inside a master element face, within
the search tolerance) are moved onto the *curved* master surface (quadratic TRI6 face, as
CalculiX interpolates it). Parts are processed in dependency order, masters first, so a face
that is master of one joint and slave of another is in its final place before anything is
projected onto it. Inside each part the move fades out over a few millimetres (Wendland C2
weights), nodes on fixed faces stay put, and the move is halved where an element would fold.
The ties are then written with a tight tolerance, so only nodes that reached their master are
tied. The coordinates are used for the deck only: the moves are clearances of tenths of a
millimetre, below what the result plots resolve.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .mesh import Mesh, element_jacobians, _CCX_JAC_MIN


def tri6_shape(u, v):
    """TRI6 shape functions (n,6), gmsh order, at local coordinates (u, v)."""
    L1, L2, L3 = 1 - u - v, u, v
    return np.stack([L1 * (2 * L1 - 1), L2 * (2 * L2 - 1), L3 * (2 * L3 - 1), 4 * L1 * L2, 4 * L2 * L3, 4 * L3 * L1], 1)


def _tri6_eval(X6, u, v):
    """Points and tangents of quadratic triangles. X6 (n,6,3) in gmsh TRI6 order (corners
    1-3, mid-nodes 12, 23, 31); (u, v) local coordinates, L1 = 1-u-v, L2 = u, L3 = v."""
    L1, L2, L3 = 1 - u - v, u, v
    N = tri6_shape(u, v)
    dNu = np.stack([-(4 * L1 - 1), 4 * L2 - 1, 0 * u, 4 * (L1 - L2), 4 * L3, -4 * L3], 1)
    dNv = np.stack([-(4 * L1 - 1), 0 * u, 4 * L3 - 1, -4 * L2, 4 * L2, 4 * (L1 - L3)], 1)
    x = np.einsum("nk,nkj->nj", N, X6)
    xu = np.einsum("nk,nkj->nj", dNu, X6)
    xv = np.einsum("nk,nkj->nj", dNv, X6)
    return x, xu, xv


def _project_tri6(P, X6, iters: int = 6, return_uv: bool = False):
    """Closest point of P (n,3) on the quadratic triangles X6 (n,6,3) and whether it lies inside
    the triangle (Gauss-Newton on the local coordinates, started at the flat projection)."""
    A, B, C = X6[:, 0], X6[:, 1], X6[:, 2]
    ab, ac = B - A, C - A
    M = np.stack([ab, ac], 2)                                  # (n,3,2)
    MtM = np.einsum("nki,nkj->nij", M, M)
    rhs = np.einsum("nki,nk->ni", M, P - A)
    det = MtM[:, 0, 0] * MtM[:, 1, 1] - MtM[:, 0, 1] ** 2
    det[det == 0] = 1e-30
    u = (MtM[:, 1, 1] * rhs[:, 0] - MtM[:, 0, 1] * rhs[:, 1]) / det
    v = (MtM[:, 0, 0] * rhs[:, 1] - MtM[:, 0, 1] * rhs[:, 0]) / det
    for _ in range(iters):
        x, xu, xv = _tri6_eval(X6, u, v)
        r = x - P
        a11 = np.einsum("ij,ij->i", xu, xu)
        a12 = np.einsum("ij,ij->i", xu, xv)
        a22 = np.einsum("ij,ij->i", xv, xv)
        b1 = np.einsum("ij,ij->i", xu, r)
        b2 = np.einsum("ij,ij->i", xv, r)
        dd = a11 * a22 - a12 ** 2
        dd[dd == 0] = 1e-30
        du = (a22 * b1 - a12 * b2) / dd
        dv = (a11 * b2 - a12 * b1) / dd
        u, v = u - du, v - dv
    x, _, _ = _tri6_eval(X6, u, v)
    eps = 1e-6
    inside = (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps)
    if return_uv:
        return x, inside, u, v
    return x, inside


def _wendland(r, R):
    q = np.clip(r / R, 0.0, 1.0)
    return (1 - q) ** 4 * (4 * q + 1)


def close_gaps(mesh: Mesh, ties: list[tuple[int, int, float]], pinned_faces: set[int],
               part_of_face, order_key, log=print, radius_factor: float = 4.0,
               min_radius: float = 2.0e-3) -> tuple[np.ndarray, dict]:
    """New node coordinates with the slave sides of `ties` [(slave face, master face, search
    tolerance)] moved onto their masters. `pinned_faces`: faces whose nodes must not move
    (fixed faces). `part_of_face(f)` -> part tag; `order_key(part)` -> the order of the tie
    sides (the slave has the lower key). Returns (coords, stats)."""
    coords = mesh.coords.copy()
    pinned = set()
    for f in pinned_faces:
        fn = mesh.face_nodes.get(f)
        if fn is not None:
            pinned.update(int(x) for x in fn)
    by_slave_part: dict[int, list[tuple[int, int, float]]] = {}
    for fs, fm, tol in ties:
        by_slave_part.setdefault(part_of_face(fs), []).append((fs, fm, tol))
    # masters first: the part with the highest key is never a slave of a later one
    order = sorted(by_slave_part, key=order_key, reverse=True)
    moved_total, reduced_total, max_move = 0, 0, 0.0
    for t in order:
        if t not in mesh.part_elements:
            continue
        delta: dict[int, np.ndarray] = {}
        for fs, fm, tol in by_slave_part[t]:
            sn = mesh.face_nodes.get(fs)
            tri = mesh.face_tris.get(fm)
            if sn is None or tri is None or len(sn) == 0 or len(tri) == 0:
                continue
            X6 = coords[mesh.index_of(tri)]                      # current (already moved) master
            tree = cKDTree(X6[:, :3].mean(1))
            P = coords[mesh.index_of(sn)]
            k = min(8, len(X6))
            _, idx = tree.query(P, k=k)
            idx = idx.reshape(len(P), -1)
            best_d = np.full(len(P), np.inf)
            best_q = P.copy()
            for j in range(idx.shape[1]):
                Q, inside = _project_tri6(P, X6[idx[:, j]])
                d = np.linalg.norm(Q - P, axis=1)
                ok = inside & (d < best_d)
                best_d[ok] = d[ok]
                best_q[ok] = Q[ok]
            sel = best_d <= tol
            for nid, q, p, d in zip(sn[sel], best_q[sel], P[sel], best_d[sel]):
                nid = int(nid)
                if nid in pinned or d < 1e-12:
                    continue
                if nid not in delta or d < np.linalg.norm(delta[nid]):
                    delta[nid] = q - p
        if not delta:
            continue
        eids, conn = mesh.part_elements[t]
        pn = np.unique(conn)
        rows = mesh.index_of(pn)
        X = coords[rows]
        src = np.fromiter(delta.keys(), np.int64)
        D = np.array([delta[n] for n in src])
        Xs = coords[mesh.index_of(src)]
        R = max(min_radius, radius_factor * float(np.linalg.norm(D, axis=1).max()))
        ts = cKDTree(Xs)
        pin_local = np.array([int(n) in pinned for n in pn])
        tp = cKDTree(X[pin_local]) if pin_local.any() else None
        d = np.zeros((len(pn), 3))
        for j, lst in enumerate(ts.query_ball_point(X, R)):
            if not lst:
                continue
            phi = _wendland(np.linalg.norm(Xs[lst] - X[j], axis=1), R)
            den = phi.sum()
            if tp is not None:
                plst = tp.query_ball_point(X[j], R)
                if plst:
                    den += _wendland(np.linalg.norm(X[pin_local][plst] - X[j], axis=1), R).sum()
            d[j] = (phi[:, None] * D[lst]).sum(0) / den * phi.max()
        local = {int(n): i for i, n in enumerate(pn)}
        for n, dv in zip(src, D):
            d[local[int(n)]] = dv
        d[pin_local] = 0.0
        # back off where an element of this part would fold
        scale = np.ones(len(pn))
        crow = np.searchsorted(pn, conn)
        for _ in range(10):
            trial = coords.copy()
            trial[rows] = X + d * scale[:, None]
            tmp = Mesh(mesh.node_ids, trial, {}, {}, {}, {}, mesh.settings)
            det, vol6 = element_jacobians(tmp, conn)
            bad = (det <= 10 * _CCX_JAC_MIN) | (vol6 <= 10 * _CCX_JAC_MIN)
            if not bad.any():
                break
            scale[np.unique(crow[bad])] *= 0.5
        else:
            scale[np.unique(crow[bad])] = 0.0
        coords[rows] = X + d * scale[:, None]
        moved_total += len(src)
        reduced_total += int((scale[[local[int(n)] for n in src]] < 1).sum())
        max_move = max(max_move, float(np.linalg.norm(D, axis=1).max()))
    stats = dict(moved=moved_total, reduced=reduced_total, max_move=max_move)
    log(f"gaps: {moved_total} slave nodes moved onto their master surfaces (largest move {max_move*1e3:.2f} mm)"
        + (f", {reduced_total} of them only part of the way to keep elements valid" if reduced_total else ""))
    return coords, stats
