"""Hand statics for a two-support (rail cradle) mount: total mass, centre of
gravity, the two support reactions and the bending moment at each support for
the load case acceleration. Independent of the solver: part masses from the
CAD volumes x density, point masses from the project. Compare with the FEM
reactions in the report.

usage: python tools/statics_check.py project.cfem.json --supports Z1 Z2 [--case NAME] [--axis z]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfem.geometry import Geometry      # noqa: E402
from cfem.materials import MaterialLibrary   # noqa: E402
from cfem.model import Model             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--supports", nargs=2, type=float, required=True, metavar=("Z1", "Z2"), help="mm along the axis")
    ap.add_argument("--case", default=None)
    ap.add_argument("--axis", default="z", choices=["x", "y", "z"])
    args = ap.parse_args()
    model = Model.load(args.project)
    lib = MaterialLibrary()
    geom = Geometry().load(model.step_path)
    ax = "xyz".index(args.axis)
    items = []          # (name, mass, position vector)
    for ps in model.active_parts():
        part = geom.part_by_tag.get(ps.part_tag)
        if part is None:
            continue
        rho = lib[ps.material].rho
        items.append((ps.name, part.volume * rho, part.centroid))
    m_parts = sum(m for _, m, _ in items)
    for pm in model.point_masses:
        items.append((pm.name, pm.mass, np.asarray(pm.location)))
    M = sum(m for _, m, _ in items)
    cg = sum(m * np.asarray(p) for _, m, p in items) / M
    lc = next((l for l in model.load_cases if l.name == args.case), model.load_cases[0])
    a = lc.acceleration()
    F = M * a
    z1, z2 = [s * 1e-3 for s in args.supports]
    # lateral components (perpendicular to the axis) are carried by the two supports as a simple beam
    lat = [i for i in range(3) if i != ax]
    print(f"project: {Path(args.project).name}   case: {lc.name}   a = {np.round(a, 3)} m/s2")
    print(f"structural mass {m_parts*1e3:.1f} g + point masses {(M-m_parts)*1e3:.1f} g = {M*1e3:.1f} g")
    print(f"centre of gravity ({cg[0]*1e3:.1f}, {cg[1]*1e3:.1f}, {cg[2]*1e3:.1f}) mm")
    print(f"total inertial load F = ({F[0]:.2f}, {F[1]:.2f}, {F[2]:.2f}) N")
    print(f"supports at {args.axis} = {args.supports[0]:.0f} and {args.supports[1]:.0f} mm")
    for i in lat:
        Fi = F[i]
        if abs(Fi) < 1e-9:
            continue
        # moment balance about support 2 -> R1
        Mi = sum(m * a[i] * (p[ax] - z2) for _, m, p in items)
        R1 = Mi / (z1 - z2)
        R2 = Fi - R1
        # bending moment at each support from the overhanging masses
        Mb1 = sum(m * a[i] * (p[ax] - z1) for _, m, p in items if (p[ax] - z1) * (z1 - z2) > 0)
        Mb2 = sum(m * a[i] * (p[ax] - z2) for _, m, p in items if (p[ax] - z2) * (z2 - z1) > 0)
        print(f"  {'xyz'[i]}-direction: R1 = {R1:8.2f} N   R2 = {R2:8.2f} N   (sum {R1+R2:.2f} N)")
        print(f"     bending moment at support 1 (overhang side) {abs(Mb1):.3f} N m, at support 2 {abs(Mb2):.3f} N m")
    if abs(F[ax]) > 1e-9:
        print(f"  {args.axis}-direction (along the rail): {F[ax]:.2f} N, carried by friction or a stop; not in the beam statics")
    print("heaviest items:")
    for name, m, p in sorted(items, key=lambda t: -t[1])[:8]:
        print(f"   {name[:40]:<40} {m*1e3:7.1f} g at {args.axis} = {np.asarray(p)[ax]*1e3:7.1f} mm")


if __name__ == "__main__":
    main()
