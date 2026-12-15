"""Add launch-ramp cradle brackets to an assembly STEP and write a new STEP whose
existing solids keep their order (so the project's part and face tags stay valid).

Each bracket is a U-saddle around the body axis (the global Z axis): a
semicircular shell on the -y side (the ramp below the body), inner radius =
body radius + clearance, wall thickness `wall`, axial length `length`,
continued by two straight legs tangential to the body, `leg` mm long, whose
end faces lie on the rail plane and are the faces to constrain. Optionally the
saddle is cut by another solid of the assembly (`--cut-by TAG`, e.g. a fin can)
so that fins pass through it.

usage: python tools/ramp_mount.py in.stp out.stp --station Z R [CUT_TAG] [--station ...]
                                    [--wall 5] [--length 20] [--leg 5] [--clearance 0.2]
Z and R in mm: axial position of the bracket centre and the body radius there.
Afterwards the script re-imports both files and verifies that every original
face kept its tag (same area and centre).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import gmsh
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfem.geometry import Geometry  # noqa: E402


def build(args) -> list[dict]:
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.AbortOnError", 0)
    gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
    gmsh.option.setNumber("Geometry.Tolerance", 1e-3)
    gmsh.model.occ.importShapes(args.inp, highestDimOnly=True)
    gmsh.model.occ.synchronize()
    n_before = len(gmsh.model.getEntities(3))
    made = []
    for st in args.station:
        z, r = st[0], st[1]
        cut_tags = [int(t) for t in st[2:]]
        r_in = r + args.clearance
        r_out = r_in + args.wall
        z0 = z - args.length / 2
        L = args.length
        outer = gmsh.model.occ.addCylinder(0, 0, z0, 0, 0, L, r_out)
        inner = gmsh.model.occ.addCylinder(0, 0, z0, 0, 0, L, r_in)
        ring, _ = gmsh.model.occ.cut([(3, outer)], [(3, inner)])
        # keep the -y half (the saddle below the body)
        big = 2 * r_out + 10
        upper = gmsh.model.occ.addBox(-big, 0, z0 - 1, 2 * big, big, L + 2)
        half, _ = gmsh.model.occ.cut(ring, [(3, upper)])
        # two tangential legs from y = 0 up to the rail plane y = leg (none when leg = 0)
        if args.leg > 0:
            leg_a = gmsh.model.occ.addBox(r_in, 0, z0, args.wall, args.leg, L)
            leg_b = gmsh.model.occ.addBox(-r_out, 0, z0, args.wall, args.leg, L)
            saddle, _ = gmsh.model.occ.fuse(half, [(3, leg_a), (3, leg_b)], removeObject=True, removeTool=True)
        else:
            saddle = list(half)
        gmsh.model.occ.synchronize()
        if not saddle:
            raise RuntimeError(f"saddle at z={z} could not be built")
        if cut_tags:
            # let fins / brackets of the assembly pass through the saddle (zero clearance)
            saddle, _ = gmsh.model.occ.cut(saddle, [(3, t) for t in cut_tags], removeObject=True, removeTool=False)
            gmsh.model.occ.synchronize()
        tags = [t for d, t in saddle]
        made.append(dict(z=z, r_in=r_in, r_out=r_out, tags=tags, cut=cut_tags))
    gmsh.model.occ.synchronize()
    n_after = len(gmsh.model.getEntities(3))
    print(f"solids: {n_before} -> {n_after}")
    for m in made:
        for t in m["tags"]:
            gmsh.model.setEntityName(3, t, f"Ramp bracket z={m['z']:.0f}")
    gmsh.write(args.out)
    gmsh.finalize()
    return made


def verify(inp: str, out: str) -> bool:
    a = Geometry().load(inp)
    b = Geometry().load(out)
    ok = True
    for p in a.parts:
        q = b.part_by_tag.get(p.tag)
        if q is None or abs(q.volume - p.volume) > 1e-6 * max(p.volume, 1e-12) or np.linalg.norm(q.centroid - p.centroid) > 1e-6:
            print(f"  part P{p.tag} {p.name} changed")
            ok = False
    bad = 0
    for ftag, f in a.faces.items():
        g = b.faces.get(ftag)
        if g is None or abs(g.area - f.area) > 1e-6 * max(f.area, 1e-12) or np.linalg.norm(g.centroid - f.centroid) > 1e-6:
            bad += 1
    print(f"  faces: {len(a.faces)} original, {len(b.faces)} merged, {bad} with changed tag")
    print(f"  new parts: " + ", ".join(f"P{p.tag} {p.name} ({p.volume*1e6:.2f} cm3)" for p in b.parts if p.tag not in a.part_by_tag))
    return ok and bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--station", nargs="+", type=float, action="append", metavar="Z R [CUT_TAG]", required=True)
    ap.add_argument("--wall", type=float, default=5.0)
    ap.add_argument("--length", type=float, default=20.0)
    ap.add_argument("--leg", type=float, default=5.0)
    ap.add_argument("--clearance", type=float, default=0.2)
    args = ap.parse_args()
    made = build(args)
    for m in made:
        print(f"saddle at z={m['z']:.0f} mm: r_in {m['r_in']:.2f} r_out {m['r_out']:.2f} mm, solids {m['tags']}"
              + (", cut by " + ", ".join(f"P{t}" for t in m['cut']) if m['cut'] else ""))
    print("verifying tags ...")
    good = verify(args.inp, args.out)
    print("TAGS", "STABLE" if good else "CHANGED")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
