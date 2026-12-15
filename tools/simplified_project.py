"""DH06: carry the verification project over to the manually simplified STEP.

usage: python tools/simplified_project.py old.cfem.json simplified.step out.cfem.json

- bodies, lug constraints and materials are matched geometrically (tools/transfer_project.py)
- bodies new in the file get FDM ABS, except the simplified electronics (name contains
  'electronics_simple'), which gets the soft 125 g dummy material
- interfaces are detected again on the new geometry, all bonded
- fasteners (the M1.6 bolts) are left out, as asked: no bolts or screws
- point masses keep their values; the 125 g electronics mass and the estimated masses
  that sit inside the simplified electronics body are dropped (the body carries them now);
  a mass whose faces vanished with a removed body is re-attached to the nearest face
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from cfem.geometry import Geometry                         # noqa: E402
from cfem.interfaces import detect, DetectSettings         # noqa: E402
from cfem.model import Model, PartSetup                    # noqa: E402
from cfem.pipeline import free_bodies                      # noqa: E402
from transfer_project import match_parts, match_faces      # noqa: E402

ELEC_MAT = "Dummy electronics block DH06 (125 g, soft)"


def main():
    old_path, new_step, out = sys.argv[1], sys.argv[2], sys.argv[3]
    model = Model.load(old_path)
    old = Geometry().load(model.step_path)
    new = Geometry().load(new_step)
    pmap = match_parts(old, new)
    fmap = match_faces(old, new, pmap)
    print(f"bodies: {len(old.parts)} old, {len(new.parts)} new, {len(pmap)} matched")
    print("  removed in the simplified file:", [ps.name for ps in model.parts if ps.part_tag not in pmap])

    # ---- parts
    parts = []
    for ps in model.parts:
        if ps.part_tag in pmap:
            ps.part_tag = pmap[ps.part_tag]
            ps.include = True
            parts.append(ps)
    elec = []
    for q in new.parts:
        if q.tag in pmap.values():
            continue
        is_elec = "electronics_simple" in q.name.lower() or "electronics" in q.name.lower()
        mat = ELEC_MAT if is_elec else "FDM ABS"
        parts.append(PartSetup(q.tag, mat, q.name, 1.0))
        if is_elec:
            elec.append(q)
        print(f"  new body P{q.tag} '{q.name}' V={q.volume*1e6:.1f} cm3 -> {mat}")
    model.parts = sorted(parts, key=lambda p: p.part_tag)

    # ---- constraints
    for c in model.constraints:
        before = list(c.face_tags)
        c.face_tags = [fmap[f] for f in c.face_tags if f in fmap]
        print(f"  constraint {c.name}: faces {before} -> {c.face_tags}")

    # ---- fasteners: none (no bolts, screws)
    print(f"  fasteners dropped: {[f.name for f in model.fasteners]}")
    model.fasteners = []

    # ---- point masses
    def inside_elec(loc):
        for q in elec:
            lo, hi = q.bbox
            if np.all(np.asarray(loc) >= lo - 1e-4) and np.all(np.asarray(loc) <= hi + 1e-4):
                return q
        return None

    kept = []
    for pm in model.point_masses:
        if "electronics 125" in pm.name.lower():
            print(f"  point mass '{pm.name}' dropped: the simplified electronics body carries the 125 g")
            continue
        q = inside_elec(pm.location)
        if q is not None:
            print(f"  point mass '{pm.name}' ({pm.mass*1e3:.1f} g) dropped: inside the simplified electronics body")
            continue
        faces = [fmap[f] for f in pm.face_tags if f in fmap]
        if not faces:
            f = new.face_at(pm.location)
            faces = [f.tag] if f is not None else []
            print(f"  point mass '{pm.name}': face(s) gone with a removed body, re-attached to F{faces} "
                  f"of {new.part_by_tag[f.part_tag].name if f else '-'}")
        pm.face_tags = faces
        if faces:
            kept.append(pm)
    model.point_masses = kept

    # ---- interfaces: detect again, all bonded
    model.step_path = str(Path(new_step).resolve())
    itfs = detect(new, DetectSettings(free_gap=model.free_gap), log=lambda *a: None)
    for i in itfs:
        i.kind = "bonded"
    model.interfaces = itfs
    print(f"  interfaces detected: {len(itfs)} (all bonded)")
    for q in elec:
        n = sum(1 for i in itfs if new.faces[i.face_a].part_tag == q.tag or new.faces[i.face_b].part_tag == q.tag)
        print(f"  electronics body P{q.tag}: {n} interfaces")
    free = free_bodies(model, None, new) if False else None
    model.save(out)
    print("saved", out)
    tot = sum(pm.mass for pm in model.point_masses)
    print(f"point masses: {len(model.point_masses)}, {tot*1e3:.1f} g")


if __name__ == "__main__":
    main()
