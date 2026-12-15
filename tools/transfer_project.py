"""Carry a project over to a re-exported STEP whose solids and faces are numbered
differently (and may have lost their names): parts are matched by volume and
centre of mass, faces by kind, area and centre within their matched part.
Everything that references tags (parts, constraints, point masses, interfaces,
fasteners) is rewritten; what cannot be matched is reported and dropped.

usage: python tools/transfer_project.py old.cfem.json new.stp out.cfem.json [ROTATE_Z_DEG]
The optional angle says that the new file is the old geometry rotated about the
global Z axis; matching is then done on rotated positions and point-mass
locations and load directions are rotated along.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfem.geometry import Geometry    # noqa: E402
from cfem.model import Model          # noqa: E402


R = np.eye(3)


def match_parts(old: Geometry, new: Geometry, vol_tol=0.02, pos_tol=0.5e-3) -> dict[int, int]:
    """old part tag -> new part tag"""
    out, used = {}, set()
    for p in old.parts:
        best, best_d = None, np.inf
        for q in new.parts:
            if q.tag in used:
                continue
            if abs(q.volume - p.volume) > vol_tol * p.volume:
                continue
            d = np.linalg.norm(q.centroid - R @ p.centroid)
            if d < pos_tol and d < best_d:
                best, best_d = q, d
        if best is not None:
            out[p.tag] = best.tag
            used.add(best.tag)
    return out


def match_faces(old: Geometry, new: Geometry, pmap: dict[int, int], area_tol=0.03, pos_tol=0.3e-3) -> dict[int, int]:
    """old face tag -> new face tag, within matched parts"""
    out = {}
    for p in old.parts:
        q_tag = pmap.get(p.tag)
        if q_tag is None:
            continue
        cand = list(new.part_by_tag[q_tag].faces)
        used = set()
        for f in p.faces:
            best, best_d = None, np.inf
            for g in cand:
                if g.tag in used or g.kind != f.kind:
                    continue
                if abs(g.area - f.area) > area_tol * max(f.area, 1e-12):
                    continue
                d = np.linalg.norm(g.centroid - R @ f.centroid)
                if d < pos_tol and d < best_d:
                    best, best_d = g, d
            if best is not None:
                out[f.tag] = best.tag
                used.add(best.tag)
    return out


def main():
    global R
    old_path, new_step, out = sys.argv[1], sys.argv[2], sys.argv[3]
    ang = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    if ang:
        import math
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        print(f"matching with a rotation of {ang:+.1f} deg about Z")
    model = Model.load(old_path)
    old = Geometry().load(model.step_path)
    new = Geometry().load(new_step)
    pmap = match_parts(old, new)
    fmap = match_faces(old, new, pmap)
    print(f"parts: {len(old.parts)} old, {len(new.parts)} new, {len(pmap)} matched; "
          f"unmatched old: {[p.name for p in old.parts if p.tag not in pmap]}")
    print(f"faces: {len(old.faces)} old, {len(fmap)} matched ({len(old.faces)-len(fmap)} unmatched)")
    new_only = [q for q in new.parts if q.tag not in pmap.values()]
    print("new solids without counterpart:", [(q.tag, q.name, round(q.volume*1e9)) for q in new_only])

    # parts
    parts = []
    for ps in model.parts:
        t = pmap.get(ps.part_tag)
        if t is None:
            print(f"  part '{ps.name}' dropped (no match)")
            continue
        ps.part_tag = t
        parts.append(ps)
    model.parts = parts
    # constraints
    for c in model.constraints:
        c.face_tags = [fmap[f] for f in c.face_tags if f in fmap]
    # point masses
    for pm in model.point_masses:
        before = len(pm.face_tags)
        pm.face_tags = [fmap[f] for f in pm.face_tags if f in fmap]
        if len(pm.face_tags) < before:
            print(f"  point mass '{pm.name}': {before - len(pm.face_tags)} face(s) unmatched")
    model.point_masses = [pm for pm in model.point_masses if pm.face_tags]
    # interfaces
    kept = []
    for i in model.interfaces:
        if i.face_a in fmap and i.face_b in fmap:
            i.face_a, i.face_b = fmap[i.face_a], fmap[i.face_b]
            kept.append(i)
    print(f"  interfaces: {len(kept)} of {len(model.interfaces)} carried over")
    model.interfaces = kept
    # fasteners
    kept = []
    for f in model.fasteners:
        if f.face_a in fmap and f.face_b in fmap:
            f.face_a, f.face_b = fmap[f.face_a], fmap[f.face_b]
            kept.append(f)
        else:
            print(f"  fastener '{f.name}' dropped (face unmatched)")
    model.fasteners = kept
    if ang:
        for pm in model.point_masses:
            pm.location = (R @ np.asarray(pm.location, float)).tolist()
            if pm.direction:
                pm.direction = (R @ np.asarray(pm.direction, float)).tolist()
        for lc in model.load_cases:
            lc.g_direction = (R @ np.asarray(lc.g_direction, float)).tolist()
            lc.down_direction = (R @ np.asarray(lc.down_direction, float)).tolist()
            for ld in lc.loads:
                ld.vector = (R @ np.asarray(ld.vector, float)).tolist()
                if ld.direction:
                    ld.direction = (R @ np.asarray(ld.direction, float)).tolist()
                if ld.location:
                    ld.location = (R @ np.asarray(ld.location, float)).tolist()
    model.step_path = str(Path(new_step).resolve())
    model.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
