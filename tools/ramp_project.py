"""Derive the DH06 verification project from the simplified_cyl project:
ramp STEP, saddle parts fixed on their backs, corrected masses, 6 g lateral
+ 1 g down load case, target SF 1.0 everywhere, interfaces re-detected.

usage: python tools/ramp_project.py base.cfem.json ramp.stp out.cfem.json [Z_FRONT Z_REAR]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfem.geometry import Geometry                                    # noqa: E402
from cfem.interfaces import detect, merge, DetectSettings             # noqa: E402
from cfem.model import Model, PartSetup, Constraint, PointMass, LoadCase   # noqa: E402

base, step, out = sys.argv[1], sys.argv[2], sys.argv[3]
Z_FRONT = float(sys.argv[4]) if len(sys.argv) > 4 else -400.0
Z_REAR = float(sys.argv[5]) if len(sys.argv) > 5 else -600.0
model = Model.load(base)
model.step_path = str(Path(step).resolve())
geom = Geometry().load(step)
print(geom.summary())
known = {p.part_tag for p in model.parts}
new_parts = [p for p in geom.parts if p.tag not in known]
print("new solids:", [(p.tag, p.name, round(p.volume * 1e6, 2)) for p in new_parts])

# saddle parts: FDM ABS, target SF 1.0; fixed on their outer (back) faces
R_OUT = 25.0 + 0.2 + 5.0
fixed_faces = []
for p in new_parts:
    model.parts.append(PartSetup(p.tag, "FDM ABS", p.name, 1.0))
    for f in p.faces:
        lo, hi = f.bbox * 1e3
        ext = max(abs(lo[0]), abs(hi[0]), abs(lo[1]), abs(hi[1]))
        if f.kind == "Cylinder" and ext > R_OUT - 0.3:
            fixed_faces.append(f.tag)
print("fixed saddle back faces:", fixed_faces)
mid = (Z_FRONT + Z_REAR) / 2
front = [f for f in fixed_faces if geom.faces[f].centroid[2] * 1e3 > mid]
rear = [f for f in fixed_faces if geom.faces[f].centroid[2] * 1e3 <= mid]
model.constraints = [Constraint(f"rail_front_{abs(Z_FRONT):.0f}", front), Constraint(f"rail_rear_{abs(Z_REAR):.0f}", rear)]
for i, p in enumerate(new_parts):
    station = "front" if p.centroid[2] * 1e3 > mid else "rear"
    zz = Z_FRONT if station == "front" else Z_REAR
    model.part(p.tag).name = f"Ramp saddle {station} {abs(zz):.0f} mm ({'ABCDEFGH'[i]})"

# target SF 1.0 for every part: FAIL then means "unstable"
for p in model.parts:
    p.target_sf = 1.0

# masses
drop = ("Solid 877", "unnamed z -500..-450", "unnamed z -450..-400", "Weco")
kept = []
for pm in model.point_masses:
    if any(pm.name.startswith(d) for d in drop):
        print("dropped mass:", pm.name, f"{pm.mass*1e3:.1f} g")
        continue
    if pm.name.startswith("TSP_Raketenmotor"):
        pm.mass = 0.090
        pm.name = "TSP G43-P motor, spent (90 g)"
    kept.append(pm)
model.point_masses = kept
# confetti payload 100 g: assumed inside the payload tube DH05-70143-V1 (largest canister between camera and electronics)
can_setup = next((p for p in model.parts if p.name.startswith("DH05-70143")), None)
canister = geom.part_by_tag.get(can_setup.part_tag) if can_setup else None
if canister is not None:
    face = max(canister.faces, key=lambda f: f.area)
    model.point_masses.append(PointMass("Confetti payload 100 g (assumed in DH05-70143-V1)", 0.100,
                                        canister.centroid.tolist(), [face.tag]))
    print(f"confetti at ({canister.centroid[0]*1e3:.0f}, {canister.centroid[1]*1e3:.0f}, {canister.centroid[2]*1e3:.0f}) mm on F{face.tag}")
print(f"point masses now: {len(model.point_masses)}, total {sum(p.mass for p in model.point_masses)*1e3:.1f} g")

# load case: 6 g in +x, 1 g down along -y (the saddles are below the body on -y)
model.load_cases = [LoadCase("lat6g_1gdown", [1, 0, 0], 6.0, True, [0, -1, 0], 1)]

# interfaces: re-detect (existing classifications are kept), new saddle pairs become bonded
found = detect(geom, DetectSettings(free_gap=model.free_gap))
model.interfaces = merge(model.interfaces, found)
sad = [i for i in model.interfaces if any(geom.faces[f].part_tag in {p.tag for p in new_parts} for f in (i.face_a, i.face_b) if f in geom.faces)]
print(f"interfaces: {len(model.interfaces)}, with the saddles: {len(sad)}")
for i in sad:
    print(f"   {i.name}: gap {i.gap*1e3:+.3f} mm overlap {i.overlap:.2f}")
model.notes = (f"DH06 verification case: launch-ramp saddles (FDM ABS, r_in 25.2, wall 5, length 20 mm) at {abs(Z_FRONT):.0f} and "
               f"{abs(Z_REAR):.0f} mm from the nose, fixed on their backs, cut where fins or brackets pass. Motor spent 90 g, "
               "confetti 100 g assumed in DH05-70143-V1, other masses estimates. 6 g +x, 1 g -y. Target SF 1.0 = stable/unstable.")
Model.save(model, out)
print("saved", out)
