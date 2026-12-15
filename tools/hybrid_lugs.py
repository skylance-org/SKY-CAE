"""Plan B geometry: the original (analytic) simplified bodies plus the user's lug
solids taken from the Inventor export, rotated about Z, written as one STEP.

usage: python tools/hybrid_lugs.py base.stp lugs.stp LUG_TAG[,LUG_TAG...] ANGLE_DEG out.stp
"""
from __future__ import annotations

import math
import sys

import gmsh

base, lugs, tags, ang, out = sys.argv[1], sys.argv[2], [int(t) for t in sys.argv[3].split(",")], float(sys.argv[4]), sys.argv[5]
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.option.setNumber("General.AbortOnError", 0)
gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
gmsh.option.setNumber("Geometry.Tolerance", 1e-3)
lug_ents = gmsh.model.occ.importShapes(lugs, highestDimOnly=True)
gmsh.model.occ.synchronize()
keep = [(3, t) for t in tags]
drop = [e for e in gmsh.model.getEntities(3) if e not in keep]
gmsh.model.occ.remove(drop, recursive=True)
gmsh.model.occ.synchronize()
print("lugs kept:", gmsh.model.getEntities(3))
base_ents = gmsh.model.occ.importShapes(base, highestDimOnly=True)
gmsh.model.occ.synchronize()
allv = gmsh.model.getEntities(3)
gmsh.model.occ.rotate(allv, 0, 0, 0, 0, 0, 1, math.radians(ang))
gmsh.model.occ.synchronize()
print("solids in hybrid:", len(gmsh.model.getEntities(3)))
gmsh.write(out)
gmsh.finalize()
print("wrote", out)
