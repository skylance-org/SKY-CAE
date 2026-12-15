"""Surface pressures of a flow study mapped onto the structural mesh as
element-face pressures for CalculiX (*DLOAD, one line per element face).

For every exterior element face of the active parts the nearest flow surface
cell (by centroid) within a tolerance and with an aligned normal supplies the
gauge pressure. Half-model flow results are mirrored across their symmetry
plane first. Faces that are interfaces between parts, or farther than the
tolerance from the flow skin, get nothing and are counted."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyvista as pv

from cfem.geometry import Geometry
from cfem.mesh import Mesh, CCX_TET_FACES
from cfem.model import Model

from .results import SURFACE_FILE


@dataclass
class Mapped:
    pressures: dict[tuple[int, int], float] = field(default_factory=dict)   # (element, ccx face no) -> Pa
    face_values: dict[int, float] = field(default_factory=dict)             # BRep face -> mean Pa (for the view)
    n_faces_mapped: int = 0
    n_faces_skipped: int = 0
    force: np.ndarray = field(default_factory=lambda: np.zeros(3))           # N, from the mapped pressures
    force_cfd: np.ndarray = field(default_factory=lambda: np.zeros(3))       # N, pressure force of the flow result
    shear_ignored: float = 0.0                                              # N, viscous force not transferred
    tolerance: float = 0.0
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        f, g = self.force, self.force_cfd
        ratio = np.linalg.norm(f) / (np.linalg.norm(g) or 1.0)
        return (f"{self.n_faces_mapped:,} element faces take pressure, {self.n_faces_skipped:,} exterior faces found no "
                f"flow surface within {self.tolerance * 1e3:.1f} mm; mapped force ({f[0]:.2f}, {f[1]:.2f}, {f[2]:.2f}) N "
                f"vs flow pressure force ({g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f}) N ({ratio * 100:.0f} %)"
                + (f"; viscous force {self.shear_ignored:.2f} N not transferred" if self.shear_ignored else ""))


def load_surface(workdir: Path) -> pv.PolyData:
    p = Path(workdir) / SURFACE_FILE
    if not p.exists():
        raise FileNotFoundError(f"no flow result in {workdir}: run the flow study first")
    return pv.read(str(p))


def _mirrored(surf: pv.PolyData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Centres, normals, pressures, areas and shear of the flow cells, doubled across
    the symmetry plane for a half model."""
    cen = surf.cell_centers().points
    n = np.asarray(surf.cell_data["normal"])
    p = np.asarray(surf.cell_data["p_gauge"])
    a = np.asarray(surf.cell_data["area"])
    s = np.asarray(surf.cell_data["shear"]) if "shear" in surf.cell_data else np.zeros_like(n)
    sym = int(surf.field_data["symmetry"][0]) if "symmetry" in surf.field_data else 0
    if sym:
        k = sym - 1
        c0 = float(surf.field_data["symmetry_coord"][0])
        cen2, n2, s2 = cen.copy(), n.copy(), s.copy()
        cen2[:, k] = 2 * c0 - cen2[:, k]
        n2[:, k] *= -1
        s2[:, k] *= -1
        cen, n, p, a, s = (np.vstack([cen, cen2]), np.vstack([n, n2]), np.concatenate([p, p]),
                           np.concatenate([a, a]), np.vstack([s, s2]))
    return cen, n, p, a, s


def exterior_faces(model: Model, mesh: Mesh, geom: Geometry) -> dict[int, np.ndarray]:
    """BRep face tag -> (k,2) [element, ccx face no] for the faces of active parts that
    are not interfaces (bonded or contact) with another part."""
    interface_faces = set()
    for itf in model.interfaces:
        if itf.kind != "ignore":
            interface_faces.update((itf.face_a, itf.face_b))
    active = {p.part_tag for p in model.active_parts()}
    out = {}
    for ftag, surf in mesh.face_surfaces.items():
        f = geom.faces.get(ftag)
        if f is None or f.part_tag not in active or ftag in interface_faces or len(surf) == 0:
            continue
        out[ftag] = surf
    return out


_SIDE_CORNERS = np.array([[0, 0, 0]] + [list(CCX_TET_FACES[s]) for s in (1, 2, 3, 4)])
_SIDE_OPP = np.array([0] + [[i for i in range(4) if i not in CCX_TET_FACES[s]][0] for s in (1, 2, 3, 4)])


class _Elements:
    """Element id -> connectivity rows of the whole mesh, for vectorised lookups."""

    def __init__(self, mesh: Mesh):
        ids, conns = [], []
        for eids, conn in mesh.part_elements.values():
            ids.append(eids)
            conns.append(conn)
        self.ids = np.concatenate(ids) if ids else np.zeros(0, np.int64)
        self.conn = np.vstack(conns) if conns else np.zeros((0, 10), np.int64)
        order = np.argsort(self.ids)
        self.ids, self.conn = self.ids[order], self.conn[order]
        self.mesh = mesh

    def face_geometry(self, surf: np.ndarray):
        """Centroid, outward unit normal and area of each (element, side) row of `surf`."""
        e = np.asarray(surf[:, 0], np.int64)
        s = np.asarray(surf[:, 1], np.int64)
        rows = np.searchsorted(self.ids, e)
        rows = np.minimum(rows, max(len(self.ids) - 1, 0))
        ok = (self.ids[rows] == e) & (s >= 1) & (s <= 4)
        conn = self.conn[rows]
        ci = _SIDE_CORNERS[np.clip(s, 0, 4)]                       # (k,3) local corner indices
        corners = np.take_along_axis(conn, ci, axis=1)             # (k,3) node ids
        opp = np.take_along_axis(conn, _SIDE_OPP[np.clip(s, 0, 4)][:, None], axis=1)[:, 0]
        P = self.mesh.coords[self.mesh.index_of(corners)]          # (k,3,3)
        O = self.mesh.coords[self.mesh.index_of(opp)]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        a = 0.5 * np.linalg.norm(n, axis=1)
        n = n / np.maximum(2 * a, 1e-30)[:, None]
        flip = np.einsum("ij,ij->i", n, O - P[:, 0]) > 0
        n[flip] = -n[flip]
        a[~ok] = 0.0
        return P.mean(axis=1), n, a


def map_pressures(model: Model, mesh: Mesh, geom: Geometry, workdir: Path, scale: float = 1.0,
                  tolerance: float | None = None, normal_cos: float = 0.5, log=print) -> Mapped:
    """Map the flow study's gauge pressures in `workdir` onto the structural mesh."""
    surf = load_surface(workdir)
    cen, nrm, p, area, shear = _mirrored(surf)
    from scipy.spatial import cKDTree
    tree = cKDTree(cen)
    # tolerance: a few flow cells (their size from the area), at least 1 mm
    cell = float(np.sqrt(np.median(area) * 2)) if len(area) else 1e-3
    tol = tolerance if tolerance else max(3 * cell, 1e-3)
    elements = _Elements(mesh)
    out = Mapped(tolerance=tol)
    out.force_cfd = (-(p * area)[:, None] * nrm).sum(axis=0)
    out.shear_ignored = float(np.linalg.norm((shear * area[:, None]).sum(axis=0)))
    ext = exterior_faces(model, mesh, geom)
    if not ext:
        log(out.summary())
        return out
    # all exterior element faces at once
    keys, ftags, blocks = [], [], []
    for ftag, es in ext.items():
        es = np.asarray(es, np.int64).reshape(-1, 2)
        blocks.append(es)
        ftags.append(np.full(len(es), ftag, np.int64))
    es_all = np.vstack(blocks)
    ftag_all = np.concatenate(ftags)
    c, n, a = elements.face_geometry(es_all)
    # 1) nearest flow cell for every element face (always defined)
    d, j = tree.query(c)
    cos = np.einsum("ij,ij->i", n, nrm[j])
    ok = (d <= tol) & (cos >= normal_cos) & (a > 0)
    vals = p[j] * scale
    # 2) conservative pass: every flow cell deposits its pressure, area-weighted, on the
    #    nearest element face when that face is coarser than the flow cells; faces that
    #    collected flow cells use that average instead of the single nearest sample
    ftree = cKDTree(c)
    d2, k = ftree.query(cen)
    good2 = (d2 <= tol) & (np.einsum("ij,ij->i", nrm, n[k]) >= normal_cos)
    wsum = np.bincount(k[good2], weights=area[good2], minlength=len(c))
    psum = np.bincount(k[good2], weights=(p * area)[good2], minlength=len(c))
    has = (wsum > 0) & (wsum >= 0.5 * a)          # enough flow area landed on the face to trust the average
    vals = np.where(has, psum / np.maximum(wsum, 1e-30) * scale, vals)
    ok = ok | (has & (a > 0))
    for (e, s), v, good in zip(es_all.tolist(), vals, ok):
        if good:
            out.pressures[(int(e), int(s))] = float(v)
    out.n_faces_mapped = int(ok.sum())
    out.n_faces_skipped = int((~ok).sum())
    out.force = (-(vals[ok] * a[ok])[:, None] * n[ok]).sum(axis=0)
    for ftag in ext:
        m = ok & (ftag_all == ftag)
        if m.any():
            out.face_values[int(ftag)] = float((vals[m] * a[m]).sum() / a[m].sum())
    log(out.summary())
    return out
