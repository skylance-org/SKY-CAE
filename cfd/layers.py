"""Prism boundary layers on the body surface mesh (numpy, no gmsh).

gmsh 4.15 has no 3D boundary-layer field (its BoundaryLayer field is 2D only), so the
layers are extruded here: every body node gets a direction (angle-weighted normal,
smoothed over the surface so columns at concave corners fan out instead of crossing,
kept in the symmetry plane for nodes on it), a stack of layer heights growing
geometrically from the first-layer height, and a local thickness that is reduced
wherever the extruded prisms would invert, overlap a neighbouring column or jump
too fast from node to node. The result is a stack of node levels; level 0 is the
body, the last level is the offset surface that gmsh then tet-meshes against.

All lengths here are in the units of the points handed in (gmsh works in mm).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, breadth_first_order
from scipy.spatial import cKDTree


@dataclass
class LayerSpec:
    first: float          # first layer height (= wall distance of the first node off the wall)
    growth: float
    n: int

    @property
    def thickness(self) -> float:
        return stack_height(self.first, self.growth, self.n)

    @property
    def last(self) -> float:
        return self.first * self.growth ** (self.n - 1)

    def summary(self, unit: float = 1.0) -> str:
        """unit: multiply lengths by this for the text (1e3 for m -> mm)."""
        return (f"{self.n} prism layers, first {self.first * unit * 1e3:.1f} um, growth {self.growth:.2f}, "
                f"last {self.last * unit:.2f} mm, total {self.thickness * unit:.1f} mm")


def stack_height(first: float, growth: float, n: int) -> float:
    if abs(growth - 1.0) < 1e-9:
        return first * n
    return first * (growth ** n - 1.0) / (growth - 1.0)


def layers_for(first: float, growth: float, thickness: float, surface_size: float,
               n_min: int = 10, n_max: int = 40) -> int:
    """Layers needed to reach `thickness`, extended until the last layer is at least
    half the surface cell size (no abrupt jump into the tets), clamped."""
    n = int(math.ceil(math.log(1.0 + thickness * (growth - 1.0) / first) / math.log(growth)))
    n = max(n_min, min(n_max, n))
    while first * growth ** (n - 1) < 0.5 * surface_size and n < n_max:
        n += 1
    return n


# ------------------------------------------------------------------ topology
def _directed_edges(tris: np.ndarray):
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    tri_id = np.tile(np.arange(len(tris)), 3)
    key = np.sort(e, axis=1)
    forward = e[:, 0] < e[:, 1]
    order = np.lexsort((key[:, 1], key[:, 0]))
    return key[order], tri_id[order], forward[order]


def orient_consistently(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flip triangles so neighbours across every edge agree. Returns (tris, component id per tri)."""
    tris = np.asarray(tris, np.int64).copy()
    key, tri_id, forward = _directed_edges(tris)
    same = (key[1:] == key[:-1]).all(axis=1)
    a, b = tri_id[:-1][same], tri_id[1:][same]
    # value 2: the edge runs the same way in both triangles (one of them must flip); 1: fine
    val = np.where(forward[:-1][same] == forward[1:][same], 2, 1)
    nt = len(tris)
    g = sparse.coo_matrix((np.concatenate([val, val]), (np.concatenate([a, b]), np.concatenate([b, a]))),
                          shape=(nt, nt)).tocsr()
    n_comp, comp = connected_components(g, directed=False)
    flip = np.zeros(nt, bool)
    for c in range(n_comp):
        start = int(np.flatnonzero(comp == c)[0])
        order, pred = breadth_first_order(g, start, directed=False, return_predecessors=True)
        for t in order[1:]:
            p = pred[t]
            flip[t] = flip[p] ^ (g[p, t] == 2)
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris, comp


def boundary_edges(tris: np.ndarray) -> np.ndarray:
    """(k,2) directed edges that belong to one triangle only."""
    key, tri_id, forward = _directed_edges(tris)
    n = len(key)
    same_prev = np.zeros(n, bool)
    same_prev[1:] = (key[1:] == key[:-1]).all(axis=1)
    same_next = np.zeros(n, bool)
    same_next[:-1] = same_prev[1:]
    single = ~(same_prev | same_next)
    e = key[single]
    f = forward[single]
    return np.where(f[:, None], e, e[:, ::-1])


def boundary_loops(tris: np.ndarray) -> list[np.ndarray]:
    """Closed loops of node ids along the boundary of the triangulation (direction of the triangles)."""
    e = boundary_edges(tris)
    if len(e) == 0:
        return []
    nxt = dict(zip(e[:, 0].tolist(), e[:, 1].tolist()))
    if len(nxt) != len(e):
        raise RuntimeError("the body surface boundary is not a set of simple loops (a node is shared by two loops)")
    loops = []
    seen = set()
    for start in nxt:
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        cur = nxt[start]
        while cur != start:
            if cur in seen or cur not in nxt:
                raise RuntimeError("the body surface boundary does not close")
            loop.append(cur)
            seen.add(cur)
            cur = nxt[cur]
        loops.append(np.asarray(loop, np.int64))
    return loops


def orient_outward(pts: np.ndarray, tris: np.ndarray, comp: np.ndarray, plane: tuple[int, float] | None
                   ) -> tuple[np.ndarray, float]:
    """Flip each connected component so its normals point away from the body it encloses.
    Divergence theorem: sum n.(c - ref) dA = 3 V for outward normals. For a half body
    (open along the symmetry plane) `ref` is put on that plane so the missing cap
    contributes nothing. Returns (tris, enclosed volume summed over the components),
    the volume to compare with the CAD solid: a mismatch means an open or
    inconsistently oriented skin."""
    tris = tris.copy()
    p = pts[tris]
    n2 = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])          # 2 * area * unit normal
    c = p.mean(axis=1)
    volume = 0.0
    for k in range(comp.max() + 1):
        m = comp == k
        ref = 0.5 * (pts[np.unique(tris[m])].min(axis=0) + pts[np.unique(tris[m])].max(axis=0))
        if plane is not None:
            ref[plane[0]] = plane[1]
        s = float(0.5 * np.einsum("ij,ij->", n2[m], c[m] - ref))
        if s < 0:
            tris[m] = tris[m][:, [0, 2, 1]]
        volume += abs(s) / 3.0
    return tris, volume


# ---------------------------------------------------------------- directions
def _tri_normals(pts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = pts[tris]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    a2 = np.linalg.norm(n, axis=1)
    return n / np.maximum(a2, 1e-300)[:, None], 0.5 * a2


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=1), 1e-300)[:, None]


def node_normals(pts: np.ndarray, tris: np.ndarray, face_dot_min: float = 0.5, plane_axis: int | None = None
                 ) -> np.ndarray:
    """Angle-weighted average of the adjacent triangle normals (unit vectors), then pushed
    towards every adjacent face it is nearly tangent to (dot below `face_dot_min`): at a
    fin root a sliver triangle of the fin face has almost no angle at the root node, so
    the weighted average is the body normal and runs parallel to the fin face (MK06,
    2026-11-10). `plane_axis`: that component is kept zero (symmetry plane nodes are
    handled by the caller, the push must not reintroduce it)."""
    n, _ = _tri_normals(pts, tris)
    p = pts[tris]
    out = np.zeros_like(pts)
    for j in range(3):
        u = _unit(p[:, (j + 1) % 3] - p[:, j])
        v = _unit(p[:, (j + 2) % 3] - p[:, j])
        ang = np.arccos(np.clip(np.einsum("ij,ij->i", u, v), -1.0, 1.0))
        np.add.at(out, tris[:, j], n * ang[:, None])
    d = _unit(out)
    for _ in range(30):
        push = np.zeros_like(d)
        worst = np.full(len(pts), np.inf)
        for j in range(3):
            dot = np.einsum("ij,ij->i", d[tris[:, j]], n)
            np.minimum.at(worst, tris[:, j], dot)
            w = np.maximum(0.0, face_dot_min - dot)
            np.add.at(push, tris[:, j], n * w[:, None])
        bad = worst < face_dot_min - 1e-6
        if not bad.any():
            break
        d[bad] = _unit(d[bad] + push[bad])
    return d


def adjacency(tris: np.ndarray, n: int) -> sparse.csr_matrix:
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    a = sparse.coo_matrix((np.ones(2 * len(e)), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))),
                          shape=(n, n)).tocsr()
    a.data[:] = 1.0
    return a


def _min_face_dot(d: np.ndarray, tris: np.ndarray, n_tri: np.ndarray, n: int) -> np.ndarray:
    out = np.full(n, np.inf)
    for j in range(3):
        np.minimum.at(out, tris[:, j], np.einsum("ij,ij->i", d[tris[:, j]], n_tri))
    return out


def smooth_directions(pts: np.ndarray, tris: np.ndarray, raw: np.ndarray, iters: int,
                      plane: tuple[int, float] | None, plane_nodes: np.ndarray | None,
                      face_dot_min: float = 0.35, raw_dot_min: float = 0.5) -> np.ndarray:
    """Laplacian smoothing of the extrusion directions, keeping every direction visible
    from its adjacent faces (dot >= face_dot_min) and within 60 degrees of the raw normal."""
    n = len(pts)
    a = adjacency(tris, n)
    deg = np.asarray(a.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    n_tri, _ = _tri_normals(pts, tris)
    d = raw.copy()

    def constrain(d):
        if plane is not None and plane_nodes is not None and len(plane_nodes):
            d[plane_nodes, plane[0]] = 0.0
        d = _unit(d)
        for _ in range(4):
            bad = (_min_face_dot(d, tris, n_tri, n) < face_dot_min) | (np.einsum("ij,ij->i", d, raw) < raw_dot_min)
            if not bad.any():
                break
            d[bad] = _unit(0.5 * d[bad] + 0.5 * raw[bad])
        else:
            bad = (_min_face_dot(d, tris, n_tri, n) < face_dot_min) | (np.einsum("ij,ij->i", d, raw) < raw_dot_min)
            d[bad] = raw[bad]
        return d

    for _ in range(iters):
        d = 0.5 * d + 0.5 * (a @ d) / deg[:, None]
        d = constrain(d)
    return d


# ----------------------------------------------------------------- thickness
def limit_gradient(t: np.ndarray, tris: np.ndarray, pts: np.ndarray, slope: float = 1.0, passes: int = 400) -> np.ndarray:
    """t_i <= t_j + slope * |x_i - x_j| over every edge (relaxed until stable)."""
    e = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    length = np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1) * slope
    t = t.copy()
    for _ in range(passes):
        new = t.copy()
        np.minimum.at(new, e[:, 0], t[e[:, 1]] + length)
        np.minimum.at(new, e[:, 1], t[e[:, 0]] + length)
        if np.allclose(new, t, rtol=0, atol=1e-9 * (np.max(t) or 1.0)):
            break
        t = new
    return t


def level_heights(t: np.ndarray, first: float, growth: float, n: int) -> np.ndarray:
    """(n+1, nodes) heights of the node levels for a per-node total thickness `t`. The
    first layer keeps `first` and the growth ratio is solved per node; where even
    n * first does not fit, the layers are equal (first shrinks)."""
    first_i = np.minimum(first, t / n)
    r = np.full(len(t), growth)
    need = first_i * n < t - 1e-12 * np.maximum(t, 1e-300)
    # bisection on h1 (r^n - 1)/(r - 1) = t for the nodes with a reduced thickness
    lo = np.full(len(t), 1.0 + 1e-9)
    hi = np.full(len(t), growth)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        f = stack_height_vec(first_i, mid, n) - t
        too_big = f > 0
        hi = np.where(too_big, mid, hi)
        lo = np.where(too_big, lo, mid)
    r = np.where(need, 0.5 * (lo + hi), 1.0)
    full = stack_height_vec(first_i, np.full(len(t), growth), n) <= t * (1 + 1e-9)
    r = np.where(full, growth, r)
    k = np.arange(n + 1)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(np.abs(r - 1.0) < 1e-9, first_i * k, first_i * (r ** k - 1.0) / (r - 1.0))
    return z


def stack_height_vec(first: np.ndarray, r: np.ndarray, n: int) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(r - 1.0) < 1e-9, first * n, first * (r ** n - 1.0) / (r - 1.0))


def _bad_prisms(levels: np.ndarray, tris: np.ndarray, d: np.ndarray, area_min: float = 0.2) -> np.ndarray:
    """Per triangle: does any layer of its prism column invert, twist or collapse."""
    bad = np.zeros(len(tris), bool)
    dmean = _unit(d[tris].sum(axis=1))
    for k in range(len(levels) - 1):
        b = levels[k][tris]
        u = levels[k + 1][tris]
        nb = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
        nu = np.cross(u[:, 1] - u[:, 0], u[:, 2] - u[:, 0])
        ab = np.linalg.norm(nb, axis=1)
        au = np.linalg.norm(nu, axis=1)
        bad |= np.einsum("ij,ij->i", nu, nb) <= 0
        bad |= np.einsum("ij,ij->i", nu, dmean) <= 0
        bad |= au < area_min * ab
        for i in range(3):
            j = (i + 1) % 3
            bad |= np.einsum("ij,ij->i", u[:, j] - u[:, i], b[:, j] - b[:, i]) <= 0
            # every top node clearly above the bottom plane and every bottom node below the top plane
            # (the sub-tetrahedra SU2 tests; a twisted prism passes the normal tests but fails these)
            bad |= np.einsum("ij,ij->i", nb, u[:, i] - b[:, i]) <= 0.05 * ab * np.linalg.norm(u[:, i] - b[:, i], axis=1)
            bad |= np.einsum("ij,ij->i", nu, u[:, i] - b[:, i]) <= 0.05 * au * np.linalg.norm(u[:, i] - b[:, i], axis=1)
    return bad


def _overlapping(pts: np.ndarray, tris: np.ndarray, d: np.ndarray, t: np.ndarray, top: np.ndarray,
                 a: sparse.csr_matrix, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Top nodes that sit inside another node's extrusion column (crossing columns at a
    concave corner): the top point lies within (0, t_j) along d_j and within 0.6 h_j of
    the line through node j, j not the node itself or a 1-ring neighbour.
    Returns (top node ids, column node ids) of the offending pairs."""
    tree = cKDTree(pts)
    kq = min(12, len(pts))
    dist, j = tree.query(top, k=kq)
    j = j.reshape(len(top), -1)
    i = np.repeat(np.arange(len(top)), j.shape[1])
    jj = j.ravel()
    rel = top[i] - pts[jj]
    along = np.einsum("ij,ij->i", rel, d[jj])
    perp = np.linalg.norm(rel - along[:, None] * d[jj], axis=1)
    inside = (along > 0.05 * t[jj]) & (along < 0.95 * t[jj]) & (perp < 0.6 * h[jj]) & (i != jj)
    if inside.any():
        ii, jx = i[inside], jj[inside]
        neigh = np.asarray(a[ii, jx]).ravel() > 0
        inside_idx = np.flatnonzero(inside)[~neigh]
        return i[inside_idx], jj[inside_idx]
    return np.zeros(0, np.int64), np.zeros(0, np.int64)


def _too_close_to_wall(pts: np.ndarray, top: np.ndarray, t: np.ndarray, a2: sparse.csr_matrix,
                       factor: float = 0.7) -> np.ndarray:
    """Top nodes closer to some other body node than `factor` times their own height: the
    offset surface is approaching another wall (concave corner, slot). The node itself
    and its two rings of neighbours do not count: with a tilted direction (convex nose)
    the top node sits above a neighbour at cos(tilt) x height whatever the height, and
    the round-nosed plate shrank one node for ever (2026-11-10)."""
    tree = cKDTree(pts)
    kq = min(8, len(pts))
    dist, j = tree.query(top, k=kq)
    i = np.repeat(np.arange(len(top)), kq)
    jj = j.ravel()
    skip = (jj == i) | (np.asarray(a2[i, jj]).ravel() > 0)
    d = np.where(skip, np.inf, dist.ravel()).reshape(len(top), kq)
    near = d.min(axis=1)
    return np.flatnonzero(near < factor * t)


def self_intersections(top: np.ndarray, tris: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """Node ids involved in edges of the offset surface that pierce one of its triangles
    (Moller-Trumbore segment-triangle test against the triangles whose centroid is near
    the edge; edges and triangles sharing a node are skipped)."""
    e = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    cen = top[tris].mean(axis=1)
    tri_r = np.linalg.norm(top[tris] - cen[:, None, :], axis=2).max(axis=1)
    tree = cKDTree(cen)
    r_max = float(tri_r.max())
    hit_nodes = []
    eps = 1e-9
    for start in range(0, len(e), chunk):
        ee = e[start:start + chunk]
        mid = 0.5 * (top[ee[:, 0]] + top[ee[:, 1]])
        half = 0.5 * np.linalg.norm(top[ee[:, 1]] - top[ee[:, 0]], axis=1)
        cand = tree.query_ball_point(mid, half + r_max)
        ei = np.repeat(np.arange(len(ee)), [len(c) for c in cand])
        ti = np.fromiter((t for c in cand for t in c), np.int64, count=len(ei))
        if len(ei) == 0:
            continue
        tv = tris[ti]
        shared = (tv == ee[ei, 0][:, None]).any(axis=1) | (tv == ee[ei, 1][:, None]).any(axis=1)
        ei, ti, tv = ei[~shared], ti[~shared], tv[~shared]
        if len(ei) == 0:
            continue
        o = top[ee[ei, 0]]
        dv = top[ee[ei, 1]] - o
        v0, v1, v2 = top[tv[:, 0]], top[tv[:, 1]], top[tv[:, 2]]
        e1, e2 = v1 - v0, v2 - v0
        h = np.cross(dv, e2)
        a = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(a) > eps * np.linalg.norm(e1, axis=1) * np.linalg.norm(h, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = 1.0 / a
            s = o - v0
            u = f * np.einsum("ij,ij->i", s, h)
            q = np.cross(s, e1)
            v = f * np.einsum("ij,ij->i", dv, q)
            tt = f * np.einsum("ij,ij->i", e2, q)
        hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (tt > 1e-9) & (tt < 1 - 1e-9)
        if hit.any():
            hit_nodes.append(ee[ei[hit]].ravel())
            hit_nodes.append(tv[hit].ravel())
    return np.unique(np.concatenate(hit_nodes)) if hit_nodes else np.zeros(0, np.int64)


@dataclass
class Extrusion:
    levels: np.ndarray            # (n+1, nodes, 3)
    directions: np.ndarray        # (nodes, 3)
    thickness: np.ndarray         # (nodes,) total height per node
    spec: LayerSpec
    n_reduced: int                # nodes whose thickness had to be reduced
    n_passes: int
    smoothing_iters: int


def extrude(pts: np.ndarray, tris: np.ndarray, spec: LayerSpec, plane: tuple[int, float] | None = None,
            plane_tol: float = 1e-6, log=None) -> Extrusion:
    """Extrude `tris` (oriented into the fluid) on `pts` into a prism stack. `plane`
    = (axis index, coordinate) of the symmetry plane: nodes on it stay on it."""
    n = len(pts)
    raw = node_normals(pts, tris)
    plane_nodes = None
    if plane is not None:
        plane_nodes = np.flatnonzero(np.abs(pts[:, plane[0]] - plane[1]) <= plane_tol)
        raw[plane_nodes, plane[0]] = 0.0
        raw = _unit(raw)
    n_tri, _ = _tri_normals(pts, tris)
    worst = float(_min_face_dot(raw, tris, n_tri, n).min())
    if log:
        log(f"layers: extrusion directions make at least {np.degrees(np.arccos(np.clip(worst, -1, 1))):.0f} degrees "
            f"with the adjacent faces" + (" (a knife edge: expect trouble)" if worst < 0.2 else ""))
    # edge lengths around each node
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    el = np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1)
    h_sum = np.zeros(n)
    h_cnt = np.zeros(n)
    np.add.at(h_sum, e[:, 0], el)
    np.add.at(h_cnt, e[:, 0], 1.0)
    np.add.at(h_sum, e[:, 1], el)
    np.add.at(h_cnt, e[:, 1], 1.0)
    h = h_sum / np.maximum(h_cnt, 1.0)
    h_med = float(np.median(el))
    T = spec.thickness
    iters = int(np.clip(4.5 * (T / max(h_med, 1e-12)) ** 2, 10, 400))
    d = smooth_directions(pts, tris, raw, iters, plane, plane_nodes)
    a = adjacency(tris, n)
    a2 = (a + a @ a).tocsr()
    a2.data[:] = 1.0
    t = np.full(n, T)
    n_pass = 0
    reduced = np.zeros(n, bool)
    for n_pass in range(1, 41):
        z = level_heights(t, spec.first, spec.growth, spec.n)
        levels = pts[None, :, :] + d[None, :, :] * z[:, :, None]
        bad = _bad_prisms(levels, tris, d)
        shrink = np.zeros(n, bool)
        if bad.any():
            shrink[np.unique(tris[bad])] = True
        oi, oj = _overlapping(pts, tris, d, t, levels[-1], a, h)
        if len(oi):
            shrink[oi] = True
            shrink[oj] = True
        close = _too_close_to_wall(pts, levels[-1], t, a2)
        shrink[close] = True
        cross = self_intersections(levels[-1], tris)
        shrink[cross] = True
        if not shrink.any():
            break
        t[shrink] *= 0.7
        reduced |= shrink
        t = limit_gradient(t, tris, pts)
        if log and n_pass in (1, 3, 5, 10, 20, 40):
            log(f"layers: pass {n_pass}: {int(bad.sum())} inverted columns, {len(oi)} overlapping and {len(close)} "
                f"wall-near top nodes, {len(cross)} nodes on crossing faces; thickness reduced on "
                f"{int(reduced.sum())} nodes (min {t.min():.2f})")
    else:
        n_tri, _ = _tri_normals(pts, tris)
        mind = _min_face_dot(d, tris, n_tri, n)
        nodes = np.unique(np.concatenate([tris[bad].ravel(), oi, oj, close, cross])).astype(np.int64)
        where = pts[nodes]
        angle = np.degrees(np.arccos(np.clip(mind[nodes].min(), -1, 1))) if len(nodes) else 0.0
        raise RuntimeError(
            f"the prism layers could not be made valid in 40 passes: {int(bad.sum())} inverted columns, {len(oi)} "
            f"overlapping, {len(close)} wall-near and {len(cross)} crossing top nodes remain near "
            f"{np.round(where[:3], 1).tolist()} (model units); the extrusion directions there make an angle of "
            f"{angle:.0f} degrees with an adjacent face. The body has a knife edge, a fold or a sliver face there; "
            f"blunt it or remove it in the CAD.")
    return Extrusion(levels, d, t, spec, int(reduced.sum()), n_pass, iters)


def prism_connectivity(tris: np.ndarray, n_nodes: int, n_layers: int, index_of_level) -> np.ndarray:
    """(layers * tris, 6) prisms; `index_of_level(k)` gives the global node index array
    (n_nodes,) of level k. SU2 (CGNS PENTA_6 convention) wants the bottom triangle's
    right-hand normal pointing away from the top triangle, so the body triangle
    (oriented into the fluid) is reversed for the prism (SU2 re-oriented every prism
    of the first plate mesh otherwise, 2026-11-10). Nodes 0..2 stay on the body side."""
    out = np.empty((n_layers * len(tris), 6), np.int64)
    rev = tris[:, [0, 2, 1]]
    for k in range(n_layers):
        lo = index_of_level(k)[rev]
        hi = index_of_level(k + 1)[rev]
        out[k * len(tris):(k + 1) * len(tris)] = np.hstack([lo, hi])
    return out
