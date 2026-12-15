"""Build a C-FEM project (.cfem.json) for a simplified STEP from the simplifier's report:
every removed electronics / motor / pyrotechnic / connector / unnamed group becomes a point
mass with an ESTIMATED mass (volume x a typical density, see DENSITY) attached to the nearest
face of the nearest remaining part. Optionally runs interface detection so the project opens
ready to constrain and solve.

usage: python tools/project_from_report.py simplified.stp [--detect] [--material NAME] [--min-cm3 0.3]
Correct the masses in the Point masses panel (names say "est." and the assumed density).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cfem.geometry import Geometry                      # noqa: E402
from cfem.model import Model, PartSetup, PointMass, LoadCase   # noqa: E402

# g/cm3, rough first-pass densities for removed items (the user corrects the masses)
DENSITY = {"electronics": 1.5, "connector": 1.5, "motor": 1.0, "pyrotechnic": 1.5, "unnamed": 1.5, "cable": 1.5,
           "vendor": 1.2, "foam": 0.1}
# parts with sub-millimetre sliver features: (element size, minimum size); such parts are meshed
# separately with their own minimum, the mesher's automatic retry handles the rest
FINE_PARTS = {"DH06-30004-V1": (2.0e-3, 0.05e-3), "DH04-30026-V3": (4.0e-3, 0.05e-3)}
ROD = re.compile(r"DH04-50001")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--detect", action="store_true")
    ap.add_argument("--material", default="FDM ABS")
    ap.add_argument("--min-cm3", type=float, default=0.3, help="smaller named candidates are lumped per class")
    ap.add_argument("--unnamed-min-cm3", type=float, default=3.0, help="smaller unnamed bodies are lumped by height")
    ap.add_argument("--slice-mm", type=float, default=50.0, help="height of the lumping slices for unnamed bodies")
    a = ap.parse_args()
    step = Path(a.step)
    report = step.with_suffix(".report.json")
    rep = json.loads(report.read_text(encoding="utf-8"))
    t0 = time.time()
    geom = Geometry().load(step)
    print(f"loaded {step.name}: {len(geom.parts)} parts in {time.time()-t0:.0f} s")

    model = Model(step_path=str(step), free_gap=0.3e-3)
    model.mesh_size_max = 6e-3
    model.mesh_size_min = 1.0e-3
    model.curvature_nodes = 8
    for p in geom.parts:
        base = re.sub(r" #\d+$", "", p.name)
        mat = "Carbon fibre rod, pultruded (axial)" if ROD.search(base) else a.material
        ps = PartSetup(p.tag, mat, p.name, 1.5)
        if base in FINE_PARTS:
            ps.mesh_size, ps.mesh_size_min = FINE_PARTS[base]
        model.parts.append(ps)

    # point masses: one per candidate above the threshold, the rest lumped per class
    cands = rep["point_mass_candidates"]
    lumps: dict[str, list] = {}
    masses = []
    for c in cands:
        rho = DENSITY.get(c["cls"], 1.2)
        m = c["volume_cm3"] * rho * 1e-3
        cen = np.array(c["centroid_mm"]) * 1e-3
        if c["cls"] == "unnamed":
            if c["volume_cm3"] >= a.unnamed_min_cm3:
                masses.append((f"{c['name']} unnamed (est. {rho} g/cm3)", m, cen, c["cls"]))
            else:
                # unnamed small bodies (harness, payload rings): lump per height slice
                k = int(np.floor(cen[2] * 1e3 / a.slice_mm))
                lumps.setdefault(f"unnamed z {k*a.slice_mm:.0f}..{(k+1)*a.slice_mm:.0f} mm", []).append((m, cen))
        elif c["volume_cm3"] >= a.min_cm3:
            masses.append((f"{c['name']} (est. {rho} g/cm3)", m, cen, c["cls"]))
        else:
            lumps.setdefault(f"{c['cls']} rest", []).append((m, cen))
    for key, lst in lumps.items():
        mt = sum(m for m, _ in lst)
        if mt < 1e-4:
            continue
        cen = sum(m * c for m, c in lst) / mt
        masses.append((f"{key} x{len(lst)} (est.)", mt, cen, key))

    total = 0.0
    for name, m, cen, cls in masses:
        face = geom.face_at(cen)
        part = geom.part_by_tag[face.part_tag]
        model.point_masses.append(PointMass(name, round(m, 4), [float(x) for x in cen], [face.tag]))
        total += m
        print(f"  {name:<48} {m*1e3:7.1f} g  at {np.round(cen*1e3, 1)}  -> {part.name} F{face.tag}")
    print(f"{len(masses)} point masses, {total*1e3:.0f} g estimated in total")

    model.load_cases.append(LoadCase("gravity_1g", [0, 0, -1], 1.0, False, [0, 0, -1], 1))
    model.load_cases.append(LoadCase("lateral_5g", [1, 0, 0], 5.0, True, [0, 0, -1], 1))
    out = step.with_suffix(".cfem.json")
    if a.detect:
        from cfem.interfaces import detect, DetectSettings
        t1 = time.time()
        model.interfaces = detect(geom, DetectSettings(free_gap=model.free_gap), log=lambda *x: None)
        print(f"detected {len(model.interfaces)} interfaces in {time.time()-t1:.0f} s")
    elif out.exists():
        old = Model.load(out)
        model.interfaces = old.interfaces
        print(f"reused {len(model.interfaces)} interfaces from the existing project")
    free = []
    if model.interfaces:
        touched = set()
        for i in model.interfaces:
            touched.update((geom.faces[i.face_a].part_tag, geom.faces[i.face_b].part_tag))
        free = [p for p in geom.parts if p.tag not in touched]
        for p in free:
            model.part(p.tag).include = False     # a free body makes the system singular; re-include with fasteners
        if free:
            print("parts without any interface were UNTICKED (free bodies; add fasteners and re-include):",
                  ", ".join(p.name for p in free))
    model.notes = ("Generated by tools/project_from_report.py. Point masses are ESTIMATES from volume; correct them. "
                   "Constraints are not set. Parts that touch nothing are unticked. Some parts carry a finer per-part "
                   "mesh size because they failed at 3 mm.")
    model.save(out)
    print(f"project: {out}")


if __name__ == "__main__":
    main()
