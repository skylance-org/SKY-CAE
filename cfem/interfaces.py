"""Boundary recognition: which faces of which parts touch, nearly touch, or
collide. Each recognised pair becomes an Interface the user classifies as
bonded, contact or ignore.

Method
------
1. Sample points on every face (surface mesh nodes, coarse 2D mesh if no
   mesh exists yet).
2. Pre-filter face pairs of different parts by expanded bounding boxes and by
   the distance between their point clouds (cheap, KD-tree).
3. For surviving pairs project the sample points of each face onto the exact
   BRep surface of the other face (OpenCASCADE) and measure the distance.
4. gap     = smallest distance found,
   overlap = fraction of the smaller face's samples within `free_gap` of the
             other face (so a face that merely touches at an edge is dropped),
   inside  = fraction of samples lying inside the other solid -> collision,
             in which case gap is reported negative (penetration estimate).
"""
from __future__ import annotations

from dataclasses import dataclass

import gmsh
import numpy as np
from scipy.spatial import cKDTree

from .geometry import Geometry, ensure_gmsh
from .model import Interface


@dataclass
class DetectSettings:
    free_gap: float = 0.3e-3        # m; pairs further apart than this are free
    min_overlap: float = 0.03       # fraction of the smaller face's samples that must be close
    min_points: int = 3             # and at least this many sample points
    min_area: float = 2e-6          # m2; face pairs whose contact area is smaller are ignored (thread flanks, chamfers)
    sample_size: float | None = None   # m; coarse surface mesh size for sampling (auto)
    max_samples: int = 150          # per face, subsampled above this


def _face_samples(geom: Geometry, settings: DetectSettings, log) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Sample points (m) per face from a surface mesh: (subsampled to max_samples for the
    exact projection test, all nodes for the cheap distance filter)."""
    ensure_gmsh()
    s = geom.scale
    have_mesh = False
    try:
        tags, _, _ = gmsh.model.mesh.getNodes(2, -1, includeBoundary=True)
        have_mesh = len(tags) > 0
    except Exception:
        have_mesh = False
    if not have_mesh:
        size = settings.sample_size or max(settings.free_gap * 8, geom.size / 150)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size / s)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size / s / 4)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        log(f"sampling surfaces at {size*1e3:.2f} mm ...")
        gmsh.model.mesh.clear()
        gmsh.model.mesh.generate(2)
    samples: dict[int, np.ndarray] = {}
    full: dict[int, np.ndarray] = {}
    rng = np.random.default_rng(0)
    for ftag in geom.faces:
        # interior nodes only: boundary nodes lie on neighbouring faces too and make
        # coplanar neighbours that merely share an edge look like an interface
        tags, xyz, _ = gmsh.model.mesh.getNodes(2, ftag, includeBoundary=False)
        if len(tags) < settings.min_points:
            tags, xyz, _ = gmsh.model.mesh.getNodes(2, ftag, includeBoundary=True)
        pts = np.asarray(xyz, float).reshape(-1, 3) * s
        full[ftag] = pts
        if len(pts) > settings.max_samples:
            pts = pts[rng.choice(len(pts), settings.max_samples, replace=False)]
        samples[ftag] = pts
    if not have_mesh:
        gmsh.model.mesh.clear()
    return samples, full


COS_ALIGN = np.cos(np.radians(35.0))


def _match(geom: Geometry, fa: int, pts: np.ndarray, fb: int, tol: float) -> np.ndarray:
    """Distance (m) from sample points on face `fa` to face `fb`, or inf where the
    point does not face `fb`: projection outside the trimmed face, or surface
    normals not (anti)parallel. Only points within `tol` are examined closely."""
    n = len(pts)
    dist = np.full(n, np.inf)
    if n == 0:
        return dist
    s = geom.scale
    p_mm = pts / s
    try:
        cp, par = gmsh.model.getClosestPoint(2, fb, p_mm.ravel())
    except Exception:
        return dist
    cp = np.asarray(cp).reshape(-1, 3)
    par = np.asarray(par).reshape(-1, 2)
    d = np.linalg.norm(cp - p_mm, axis=1) * s
    close = np.where(d <= tol)[0]
    if len(close) == 0:
        return dist
    # trimmed-face containment of the projections
    inside = np.zeros(len(close), bool)
    for k, i in enumerate(close):
        try:
            inside[k] = gmsh.model.isInside(2, fb, par[i].tolist(), parametric=True) > 0
        except Exception:
            inside[k] = False
    close = close[inside]
    if len(close) == 0:
        return dist
    # normal alignment
    try:
        nb = np.asarray(gmsh.model.getNormal(fb, par[close].ravel())).reshape(-1, 3)
        pa = np.asarray(gmsh.model.getParametrization(2, fa, p_mm[close].ravel())).reshape(-1, 2)
        na = np.asarray(gmsh.model.getNormal(fa, pa.ravel())).reshape(-1, 3)
        dots = np.abs(np.einsum("ij,ij->i", na, nb))
        aligned = dots >= COS_ALIGN
    except Exception:
        aligned = np.ones(len(close), bool)
    close = close[aligned]
    dist[close] = d[close]
    return dist


def _inside_solid(geom: Geometry, part_tag: int, pts: np.ndarray) -> np.ndarray:
    """Boolean mask of points inside the solid (boundary counts as inside)."""
    s = geom.scale
    out = np.zeros(len(pts), bool)
    for i, p in enumerate(pts / s):
        try:
            out[i] = gmsh.model.isInside(3, part_tag, p.tolist(), parametric=False) > 0
        except Exception:
            out[i] = False
    return out


def detect(geom: Geometry, settings: DetectSettings | None = None, log=print,
           progress=None) -> list[Interface]:
    settings = settings or DetectSettings()
    tol = settings.free_gap
    samples, full = _face_samples(geom, settings, log)
    # the cheap filter below relies on the sampling spacing, so it must see every sample: a big
    # face subsampled to max_samples has its points ~15 mm apart (35,000 mm2 tube face of DH06),
    # and a small lug lying flat on it was filtered out although it touches it everywhere
    trees = {f: cKDTree(p) for f, p in full.items() if len(p)}

    # candidate part pairs by expanded bbox
    parts = geom.parts
    pairs = []
    for i, pa in enumerate(parts):
        for pb in parts[i + 1:]:
            if np.all(pa.bbox[0] - tol <= pb.bbox[1]) and np.all(pb.bbox[0] - tol <= pa.bbox[1]):
                pairs.append((pa, pb))
    log(f"{len(pairs)} part pairs with overlapping bounding boxes")

    # sampling spacing bound for the cheap filter: the nearest sample on each side is at most
    # half a spacing from the true closest points, so one spacing covers both
    spacing = settings.sample_size or max(tol * 8, geom.size / 150)
    margin = tol + 1.0 * spacing

    found: list[Interface] = []
    n_exact = 0
    total = len(pairs)
    for k, (pa, pb) in enumerate(pairs):
        if progress:
            progress(k, total)
        for fa in pa.faces:
            if fa.tag not in trees:
                continue
            for fb in pb.faces:
                if fb.tag not in trees:
                    continue
                if not (np.all(fa.bbox[0] - tol <= fb.bbox[1]) and np.all(fb.bbox[0] - tol <= fa.bbox[1])):
                    continue
                if min(fa.area, fb.area) < settings.min_area:
                    continue
                # cheap cloud distance
                pa_pts, pb_pts = samples[fa.tag], samples[fb.tag]
                d_ab, _ = trees[fb.tag].query(full[fa.tag], k=1)
                if d_ab.min() > margin:
                    continue
                n_exact += 1
                # exact projection both ways, inf where not facing each other
                da = _match(geom, fa.tag, pa_pts, fb.tag, tol)   # A samples -> B
                db = _match(geom, fb.tag, pb_pts, fa.tag, tol)   # B samples -> A
                va, vb = np.isfinite(da), np.isfinite(db)
                if not (va.any() or vb.any()):
                    continue
                gap = float(min(da[va].min() if va.any() else np.inf,
                                db[vb].min() if vb.any() else np.inf))
                # overlap measured on the smaller face
                small_is_a = fa.area <= fb.area
                valid = va if small_is_a else vb
                overlap = float(valid.mean())
                if overlap < settings.min_overlap or valid.sum() < settings.min_points:
                    continue
                if overlap * min(fa.area, fb.area) < settings.min_area:
                    continue
                # collision: facing samples that lie inside the other solid
                penetration = 0.0
                if va.any():
                    ins = _inside_solid(geom, pb.tag, pa_pts[va])
                    if ins.any():
                        penetration = max(penetration, float(da[va][ins].max()))
                if vb.any():
                    ins = _inside_solid(geom, pa.tag, pb_pts[vb])
                    if ins.any():
                        penetration = max(penetration, float(db[vb][ins].max()))
                if penetration > 1e-7:
                    gap = -penetration
                itf = Interface(face_a=fa.tag, face_b=fb.tag, kind="bonded", gap=gap, overlap=overlap,
                                name=f"{pa.name}.F{fa.tag} - {pb.name}.F{fb.tag}")
                found.append(itf)
    log(f"{n_exact} face pairs checked exactly, {len(found)} interfaces found")
    return found


def merge(existing: list[Interface], detected: list[Interface]) -> list[Interface]:
    """Keep the user's classification for pairs already known, add new ones."""
    by_key = {i.key: i for i in existing}
    out = []
    for d in detected:
        if d.key in by_key:
            e = by_key[d.key]
            e.gap, e.overlap, e.name = d.gap, d.overlap, d.name
            out.append(e)
        else:
            out.append(d)
    return out
