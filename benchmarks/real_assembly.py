"""Shake-down of a real STEP: import, boundary recognition, mesh, Level 1 solve.
usage: python benchmarks/real_assembly.py <file.step> [--gap 0.3] [--size 3.0] [--material "FDM ABS"] [--no-solve]
Constraint: the face with the lowest centroid z of the largest part (unless --fix-part/--fix-face given).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cfem.geometry import Geometry                                   # noqa: E402
from cfem.interfaces import detect, DetectSettings                   # noqa: E402
from cfem.materials import MaterialLibrary                           # noqa: E402
from cfem.mesh import MeshSettings, generate                         # noqa: E402
from cfem.model import Model, PartSetup, Constraint, LoadCase        # noqa: E402
from cfem.pipeline import run_load_case                              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--gap", type=float, default=0.3)
    ap.add_argument("--size", type=float, default=3.0)
    ap.add_argument("--material", default="FDM ABS")
    ap.add_argument("--no-solve", action="store_true")
    ap.add_argument("--fix-part", type=int)
    ap.add_argument("--fix-face", type=int)
    a = ap.parse_args()

    t0 = time.time()
    geom = Geometry().load(a.step)
    print(f"[import {time.time()-t0:.1f} s]")
    print(geom.summary())
    for p in geom.parts:
        c = p.centroid * 1e3
        ext = (p.bbox[1] - p.bbox[0]) * 1e3
        print(f"    P{p.tag:<3} centroid ({c[0]:8.1f},{c[1]:8.1f},{c[2]:8.1f})  extent ({ext[0]:6.1f} x {ext[1]:6.1f} x {ext[2]:6.1f}) mm")
    bb = geom.bbox * 1e3
    print(f"bbox [mm]: {bb[0].round(1)} .. {bb[1].round(1)}   size {geom.size*1e3:.1f} mm")
    kinds = {}
    for f in geom.faces.values():
        kinds[f.kind] = kinds.get(f.kind, 0) + 1
    print("face types:", kinds)

    t0 = time.time()
    itfs = detect(geom, DetectSettings(free_gap=a.gap * 1e-3))
    print(f"[detect {time.time()-t0:.1f} s] {len(itfs)} interfaces")
    for i in sorted(itfs, key=lambda x: x.gap):
        fa, fb = geom.faces[i.face_a], geom.faces[i.face_b]
        print(f"  {i.name:<55} gap {i.gap*1e3:+7.3f} mm  overlap {i.overlap*100:3.0f} %  "
              f"{fa.kind}/{fb.kind}  area {min(fa.area, fb.area)*1e6:8.1f} mm2")
    parts_with = set()
    for i in itfs:
        parts_with.update((geom.faces[i.face_a].part_tag, geom.faces[i.face_b].part_tag))
    lonely = [p for p in geom.parts if p.tag not in parts_with]
    if lonely:
        print("parts without any interface:", ", ".join(f"{p.name} (P{p.tag})" for p in lonely))

    t0 = time.time()
    mesh = generate(geom, MeshSettings(size_max=a.size * 1e-3, size_min=a.size * 1e-3 / 10))
    print(f"[mesh {time.time()-t0:.1f} s] {mesh.summary()}")
    for p in geom.parts:
        eids, conn = mesh.part_elements[p.tag]
        print(f"  P{p.tag:<3} {p.name:<40} {len(eids):7d} elements")
    if a.no_solve:
        return 0

    lib = MaterialLibrary()
    model = Model(step_path=a.step, free_gap=a.gap * 1e-3, mesh_size_max=a.size * 1e-3)
    for p in geom.parts:
        model.parts.append(PartSetup(p.tag, a.material, p.name, 1.5))
    if a.fix_face:
        fix = geom.faces[a.fix_face]
    else:
        big = geom.part_by_tag[a.fix_part] if a.fix_part else max(geom.parts, key=lambda p: p.volume)
        fix = min(big.faces, key=lambda f: f.centroid[2])
    print(f"constraint: F{fix.tag} of {geom.part_by_tag[fix.part_tag].name} ({fix.kind}, {fix.area*1e6:.0f} mm2)")
    model.constraints.append(Constraint("base", [fix.tag]))
    model.interfaces = itfs
    lc = LoadCase("lat5g", [1, 0, 0], 5.0, True, [0, 0, -1], 1)
    model.load_cases.append(lc)
    work = ROOT / "runs" / Path(a.step).stem
    model.save(work / "auto.cfem.json") if work.exists() else None
    t0 = time.time()
    res, run = run_load_case(model, geom, mesh, lc, work, lib)
    print(f"[solve {time.time()-t0:.1f} s]  max disp {res.max_disp*1e3:.3f} mm")
    for pr in res.parts:
        print(f"  {pr.name:<40} vM {pr.max_vm/1e6:7.2f} MPa  disp {pr.max_disp*1e3:7.3f} mm  SF {min(pr.sf, 999):6.2f}  {pr.status_text}")
    if run.warnings:
        print("warnings:")
        for w in run.warnings[:10]:
            print("  ", w[:150])
    model.save(work / "auto.cfem.json")
    print("project:", work / "auto.cfem.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
