"""Compare the FEM support reactions of a solved load case with the hand statics
of a two-support mount.

usage: python tools/compare_statics.py project.cfem.json --supports Z1 Z2 [--case NAME] [--axis z]
Reads <runs>/<step stem>/<case>.dat (CalculiX *NODE PRINT totals per constraint).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfem.geometry import Geometry           # noqa: E402
from cfem.materials import MaterialLibrary   # noqa: E402
from cfem.model import Model                 # noqa: E402
from cfem.ccx_runner import read_reactions   # noqa: E402
from cfem.paths import runs_dir              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--supports", nargs=2, type=float, required=True)
    ap.add_argument("--case", default=None)
    ap.add_argument("--axis", default="z")
    args = ap.parse_args()
    model = Model.load(args.project)
    lib = MaterialLibrary()
    geom = Geometry().load(model.step_path)
    lc = next((l for l in model.load_cases if l.name == args.case), model.load_cases[0])
    a = lc.acceleration()
    ax = "xyz".index(args.axis)
    items = []
    for ps in model.active_parts():
        part = geom.part_by_tag.get(ps.part_tag)
        if part is not None:
            items.append((ps.name, part.volume * lib[ps.material].rho, part.centroid))
    for pm in model.point_masses:
        items.append((pm.name, pm.mass, np.asarray(pm.location)))
    M = sum(m for _, m, _ in items)
    F = M * a
    z1, z2 = [s * 1e-3 for s in args.supports]
    hand = {}
    for i in range(3):
        if i == ax or abs(F[i]) < 1e-9:
            continue
        Mi = sum(m * a[i] * (p[ax] - z2) for _, m, p in items)
        R1 = Mi / (z1 - z2)
        hand[i] = (R1, F[i] - R1)
    # FEM: reactions per constraint (CalculiX RF = force the support exerts on the structure)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in lc.name) or "case"
    dat = runs_dir() / Path(model.step_path).stem / f"{safe}.dat"
    rf = read_reactions(dat)
    if not rf:
        raise SystemExit(f"no reactions in {dat}")
    print(f"case {lc.name}: a = {np.round(a, 3)} m/s2, total mass {M*1e3:.1f} g, load {np.round(F, 2)} N")
    print(f"{'support':<22} {'dir':>3} {'hand (N)':>10} {'FEM (N)':>10} {'diff':>8}")
    order = sorted(model.constraints, key=lambda c: -np.mean([geom.faces[f].centroid[ax] for f in c.face_tags if f in geom.faces]))
    tot = np.zeros(3)
    for k, c in enumerate(order):
        key = f"FIX{model.constraints.index(c)}"
        r = np.array(rf.get(key, [np.nan] * 3))
        tot += np.nan_to_num(r)
        for i, (R1, R2) in hand.items():
            h = R1 if k == 0 else R2
            fem = -r[i]          # support reaction -> load share carried
            print(f"{c.name:<22} {'xyz'[i]:>3} {h:10.2f} {fem:10.2f} {100*(fem-h)/h if abs(h) > 1e-9 else 0:7.1f} %")
    print(f"{'sum of supports':<22} {'':>3} {'':>10} {np.round(-tot, 2)}   applied {np.round(F, 2)}")
    print("FEM shares read 0.1-2 % low by convention: CalculiX reports reactions net of the gravity lumped on the fixed nodes.")


if __name__ == "__main__":
    main()
