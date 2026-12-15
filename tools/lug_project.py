"""Finish the DH06 verification project on the v2 export with the user's lugs:
name the lugs by station, FDM ABS, fine mesh, fix their two faces that look
along the Z axis, corrected masses, the 6 g lateral + 1 g down case, target
safety factor 1.0 everywhere, interfaces re-detected.

usage: python tools/lug_project.py project.cfem.json [--down 0,-1,0] [--lateral 1,0,0] [--g 6]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfem.geometry import Geometry                                        # noqa: E402
from cfem.interfaces import detect, merge, DetectSettings                 # noqa: E402
from cfem.model import Model, PartSetup, Constraint, PointMass, LoadCase  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("project")
ap.add_argument("--down", default="0,-1,0")
ap.add_argument("--lateral", default="1,0,0")
ap.add_argument("--g", type=float, default=6.0)
ap.add_argument("--lug-mesh", type=float, default=1.5, help="mm")
args = ap.parse_args()
vec = lambda s: [float(x) for x in s.split(",")]   # noqa: E731

model = Model.load(args.project)
geom = Geometry().load(model.step_path)
known = {p.part_tag for p in model.parts}
lugs = [p for p in geom.parts if p.tag not in known]
print("new solids (lugs):", [(p.tag, p.name, round(p.volume * 1e9), round(p.centroid[2] * 1e3)) for p in lugs])
if len(lugs) != 2:
    raise SystemExit("expected exactly two new solids")
model.constraints = []
for p in sorted(lugs, key=lambda p: -p.centroid[2]):
    station = abs(round(p.centroid[2] * 1e3 / 10) * 10)
    name = f"Lug{station:.0f}"
    model.parts.append(PartSetup(p.tag, "FDM ABS", name, 1.0, mesh_size=args.lug_mesh * 1e-3))
    # the two faces that look along Z: planes with no z extent, the largest two
    flat = [f for f in p.faces if f.kind == "Plane" and (f.bbox[1][2] - f.bbox[0][2]) < 5e-5]
    flat.sort(key=lambda f: -f.area)
    faces = [f.tag for f in flat[:2]]
    model.constraints.append(Constraint(f"rail_{name}", faces, [True, True, True]))
    print(f"{name}: P{p.tag}, fixed faces {faces} ({[round(f.area*1e6, 1) for f in flat[:2]]} mm2), "
          f"at angle {np.degrees(np.arctan2(p.centroid[1], p.centroid[0])):.0f} deg, r {np.hypot(*p.centroid[:2])*1e3:.1f} mm")

for p in model.parts:
    p.target_sf = 1.0

drop = ("Solid 877", "unnamed z -500..-450", "unnamed z -450..-400", "Weco")
kept = []
for pm in model.point_masses:
    if any(pm.name.startswith(d) for d in drop):
        print("dropped mass:", pm.name, f"{pm.mass*1e3:.1f} g")
        continue
    if pm.name.startswith("TSP_Raketenmotor"):
        pm.mass, pm.name = 0.090, "TSP G43-P motor, spent (90 g)"
    kept.append(pm)
model.point_masses = kept
can = next((p for p in model.parts if p.name.startswith("DH05-70143")), None)
if can and not any(pm.name.startswith("Confetti") for pm in model.point_masses):
    part = geom.part_by_tag[can.part_tag]
    face = max(part.faces, key=lambda f: f.area)
    model.point_masses.append(PointMass("Confetti payload 100 g (assumed in DH05-70143-V1)", 0.100,
                                        part.centroid.tolist(), [face.tag]))
    print(f"confetti on P{part.tag} F{face.tag} at z {part.centroid[2]*1e3:.0f} mm")
print(f"point masses: {len(model.point_masses)}, total {sum(p.mass for p in model.point_masses)*1e3:.1f} g")

model.load_cases = [LoadCase(f"lat{args.g:g}g_1gdown", vec(args.lateral), args.g, True, vec(args.down), 1)]
found = detect(geom, DetectSettings(free_gap=model.free_gap))
model.interfaces = merge(model.interfaces, found)
lug_tags = {p.tag for p in lugs}
li = [i for i in model.interfaces if geom.faces[i.face_a].part_tag in lug_tags or geom.faces[i.face_b].part_tag in lug_tags]
print(f"interfaces: {len(model.interfaces)}, with the lugs: {len(li)}")
for i in li:
    print(f"   {i.name}: gap {i.gap*1e3:+.3f} mm overlap {i.overlap:.2f}")
model.notes = (f"DH06 verification: user lugs Lug300/Lug500 fixed on their two faces looking along Z. Motor spent 90 g, "
               f"confetti 100 g assumed in DH05-70143-V1, other masses estimates. {args.g:g} g along ({args.lateral}) "
               f"+ 1 g along ({args.down}). Target SF 1.0 = stable/unstable.")
model.save(args.project)
print("saved", args.project)
