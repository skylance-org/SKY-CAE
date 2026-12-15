"""Turn the model's constraints, point masses and the loads of one load case into
drawable primitives for the 3D view (faces, arrows, spheres, labels)."""
from __future__ import annotations

import numpy as np

from ..geometry import Geometry
from ..mesh import Mesh
from ..model import Model, LoadCase
from ..units import G0
from .. import viewer

FIXED_COLOR = "#1e6fd9"        # faces of fixed (bilateral) constraints
RESTING_COLOR = "#17becf"      # faces of resting (compression-only) supports


def _face_outward_normal(mesh: Mesh, geom: Geometry, ftag: int) -> np.ndarray:
    tris = mesh.face_tris.get(ftag)
    if tris is None or len(tris) == 0:
        return np.array([0.0, 0.0, 1.0])
    c = mesh.index_of(tris[:, :3])
    p0, p1, p2 = mesh.coords[c[:, 0]], mesh.coords[c[:, 1]], mesh.coords[c[:, 2]]
    n = np.cross(p1 - p0, p2 - p0).sum(axis=0)
    n = n / (np.linalg.norm(n) or 1.0)
    f = geom.faces[ftag]
    if np.dot(n, f.centroid - geom.part_by_tag[f.part_tag].centroid) < 0:
        n = -n
    return n


def build(model: Model, geom: Geometry, mesh: Mesh, lc: LoadCase | None) -> dict:
    size = geom.size
    bb = geom.bbox
    out = dict(faces=[], arrows=[], spheres=[], labels=[])
    a = lc.acceleration() if lc else np.zeros(3)
    amag = float(np.linalg.norm(a))
    adir = a / amag if amag > 0 else None

    # constraints: fixed faces in blue, resting supports in cyan, with a label
    for c in model.constraints:
        faces = [f for f in c.face_tags if f in mesh.face_tris]
        if not faces:
            continue
        out["faces"].append(dict(face_tags=faces, color=RESTING_COLOR if c.is_resting else FIXED_COLOR,
                                 name=f"con_{c.name}"))
        cen = np.mean([geom.faces[f].centroid for f in faces if f in geom.faces], axis=0)
        if c.is_resting:
            out["labels"].append((cen, f"{c.name}: resting, mu = {c.friction:.2f}"))
        else:
            dofs = "".join(ax for ax, on in zip("XYZ", c.dofs) if on) or "free"
            out["labels"].append((cen, f"{c.name}: fixed {dofs}"))

    # acceleration field: one big arrow beside the model
    if adir is not None and lc is not None:
        g = a / G0
        start = bb[1] + 0.06 * size
        out["arrows"].append(dict(start=start, direction=adir, length=0.22 * size, color="#c71585", name="acc"))
        out["labels"].append((start, f"{lc.name}: a = ({g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f}) g"))

    # point masses: sphere + force arrow (case acceleration, or the mass's own direction)
    for pm in model.point_masses:
        loc = np.asarray(pm.location, float)
        out["spheres"].append(dict(center=loc, radius=0.015 * size, color="#ff8c00", name=f"pm_{pm.name}"))
        F = pm.force(a)
        fm = float(np.linalg.norm(F))
        if fm > 0:
            out["arrows"].append(dict(start=loc, direction=F / fm, length=0.1 * size, color="#ff8c00", name=f"pma_{pm.name}"))
        out["labels"].append((loc, f"{pm.name}: {pm.mass:.3g} kg" + (f" = {fm:.3g} N" if fm > 0 else "")))

    # loads of this case
    for ld in (lc.loads if lc else []):
        if getattr(ld, "kind", "") == "cfd":
            # the flow pressures act on every exterior face: one arrow along the flow, labelled
            d = np.array([1.0, 0.0, 0.0])
            txt = f"{ld.name}: flow study '{ld.cfd_study}' x {ld.cfd_scale:g}"
            sd = model.cfd_study(ld.cfd_study) if hasattr(model, "cfd_study") else None
            if sd:
                try:
                    from cfd.study import CFDStudy
                    st = CFDStudy.from_dict(sd)
                    d = st.conditions.flow_direction_body()
                    txt += f", {st.conditions.velocity():.0f} m/s along {st.conditions.flow_axis}"
                except Exception:
                    pass
            start = 0.5 * (bb[0] + bb[1]) - d * 0.75 * size
            out["arrows"].append(dict(start=start, direction=d, length=0.25 * size, color="#e377c2", name=f"ldc_{ld.name}"))
            out["labels"].append((start, txt))
            continue
        faces = [f for f in ld.face_tags if f in mesh.face_tris]
        if not faces:
            continue
        cen = np.asarray(ld.location, float) if ld.location else np.mean(
            [geom.faces[f].centroid for f in faces if f in geom.faces], axis=0)
        area = sum(geom.faces[f].area for f in faces if f in geom.faces)
        if ld.kind == "force":
            F = np.asarray(ld.vector, float)
            mag = float(np.linalg.norm(F))
            if mag > 0:
                d = F / mag
                out["arrows"].append(dict(start=cen - d * 0.12 * size, direction=d, length=0.12 * size,
                                          color="#d62728", name=f"ld_{ld.name}"))
            out["labels"].append((cen, f"{ld.name}: {mag:.3g} N"))
        elif ld.kind == "mass":
            out["spheres"].append(dict(center=cen, radius=0.012 * size, color="#2ca02c", name=f"ldm_{ld.name}"))
            F = ld.force(a, area)
            fm = float(np.linalg.norm(F)) if F is not None else 0.0
            if fm > 0:
                out["arrows"].append(dict(start=cen, direction=F / fm, length=0.1 * size, color="#2ca02c", name=f"ldma_{ld.name}"))
            out["labels"].append((cen, f"{ld.name}: {ld.mass:.3g} kg" + (f" = {fm:.3g} N" if fm > 0 else "")))
        elif ld.is_directional_pressure:
            F = ld.force(a, area)
            fm = float(np.linalg.norm(F))
            d = F / fm if fm > 0 else np.array([0.0, 0.0, 1.0])
            for f in faces:
                fc = geom.faces[f].centroid
                out["arrows"].append(dict(start=fc - d * 0.08 * size, direction=d, length=0.08 * size,
                                          color="#d62728", name=f"ldp_{ld.name}_{f}"))
            out["faces"].append(dict(face_tags=faces, color="#e377c2", name=f"ldpf_{ld.name}"))
            out["labels"].append((cen, f"{ld.name}: {ld.pressure/1e6:.3g} MPa traction = {fm:.3g} N"))
        else:
            for f in faces:
                n = _face_outward_normal(mesh, geom, f)
                d = -n if ld.pressure >= 0 else n
                fc = geom.faces[f].centroid
                out["arrows"].append(dict(start=fc - d * 0.08 * size, direction=d, length=0.08 * size,
                                          color="#d62728", name=f"ldp_{ld.name}_{f}"))
            out["faces"].append(dict(face_tags=faces, color="#e377c2", name=f"ldpf_{ld.name}"))
            out["labels"].append((cen, f"{ld.name}: {ld.pressure/1e6:.3g} MPa"))
    return out
