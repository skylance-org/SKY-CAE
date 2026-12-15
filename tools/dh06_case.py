"""DH06 verification case on the rotated model (lug normal = +Y):
6 g along +Y, 1 g along +X; point-mass corrections; interface names from the
project's part names.

usage: python tools/dh06_case.py project.cfem.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfem.geometry import Geometry        # noqa: E402
from cfem.model import Model, LoadCase    # noqa: E402

proj = sys.argv[1]
model = Model.load(proj)
geom = Geometry().load(model.step_path)
names = {p.part_tag: p.name for p in model.parts}


def body_face_at(z_m: float):
    """Bore of a body part at z: the largest cylindrical face covering z whose radius is
    clearly inside the part's outer radius (not lugs, not the carrier)."""
    best = None
    for p in geom.parts:
        n = names.get(p.tag, "")
        if n.startswith("Lug") or "cylinder" in n.lower() or "mock" in n.lower():
            continue
        if not (p.bbox[0][2] - 1e-3 <= z_m <= p.bbox[1][2] + 1e-3):
            continue
        lo, hi = p.bbox
        r_outer = max(abs(lo[0]), abs(hi[0]), abs(lo[1]), abs(hi[1]))
        for f in p.faces:
            if f.kind != "Cylinder" or not (f.bbox[0][2] - 1e-4 <= z_m <= f.bbox[1][2] + 1e-4):
                continue
            flo, fhi = f.bbox
            r_face = max(abs(flo[0]), abs(fhi[0]), abs(flo[1]), abs(fhi[1]))
            if r_face > 0.95 * r_outer:
                continue                      # outer skin, not a bore
            if best is None or f.area > best[1].area:
                best = (p, f)
    return best


for pm in model.point_masses:
    if pm.name.startswith("Confetti"):
        z = -0.250
    elif pm.name.startswith("Electronics"):
        z = -0.430
    elif pm.name.startswith("Solid 6 unnamed"):
        pm.mass = 0.125
        pm.name = "Solid 6 (125 g)"
        print(f"{pm.name}: mass set to 125 g at z {pm.location[2]*1e3:.0f} mm")
        continue
    else:
        continue
    hit = body_face_at(z)
    if hit is None:
        print(f"no body face at z={z*1e3:.0f} mm for {pm.name}; location moved only")
    else:
        part, face = hit
        pm.face_tags = [face.tag]
        print(f"{pm.name}: moved to z {z*1e3:.0f} mm, attached to {names.get(part.tag)} F{face.tag} "
              f"(cylinder r {np.hypot(*face.centroid[:2])*1e3:.1f} mm, area {face.area*1e6:.0f} mm2)")
    pm.location = [0.0, 0.0, z]
print(f"point masses: {len(model.point_masses)}, total {sum(p.mass for p in model.point_masses)*1e3:.1f} g")

model.load_cases = [LoadCase("6gY_1gX", [1.0, 6.0, 0.0], float(np.hypot(1.0, 6.0)), False, [0.0, -1.0, 0.0], 1)]
print("load case g vector:", model.load_cases[0].g_vector().round(3).tolist())

# readable interface names
for i in model.interfaces:
    fa, fb = geom.faces.get(i.face_a), geom.faces.get(i.face_b)
    if fa and fb:
        i.name = f"{names.get(fa.part_tag, 'P%d' % fa.part_tag)}.F{i.face_a} - {names.get(fb.part_tag, 'P%d' % fb.part_tag)}.F{i.face_b}"
model.notes = ("DH06 verification on the model rotated so the lug normal is +Y. Lugs Lug300/Lug500 fixed on their two "
               "Z-facing faces. 6 g along +Y (lug normal), 1 g along +X. Motor spent 90 g; confetti 100 g at z -250; "
               "electronics 125 g at z -430; Solid 6 125 g; other masses estimates. Target SF 1.0 = stable/unstable.")
model.save(proj)
print("saved", proj)
