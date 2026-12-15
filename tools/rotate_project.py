"""Rotate a project's geometry about the global Z axis and keep the project valid:
writes a rotated STEP (same solid order, so part and face tags stay), checks
every tag against the rotated original, and turns point-mass locations and
load directions with the model.

usage: python tools/rotate_project.py project.cfem.json ANGLE_DEG out.step
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import gmsh
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfem.geometry import Geometry   # noqa: E402
from cfem.model import Model         # noqa: E402


def rot_z(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def main():
    proj, ang, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    model = Model.load(proj)
    src = model.step_path
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.AbortOnError", 0)
    gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
    gmsh.option.setNumber("Geometry.Tolerance", 1e-3)
    gmsh.model.occ.importShapes(src, highestDimOnly=True)
    gmsh.model.occ.synchronize()
    ents = gmsh.model.getEntities(3)
    gmsh.model.occ.rotate(ents, 0, 0, 0, 0, 0, 1, math.radians(ang))
    gmsh.model.occ.synchronize()
    gmsh.write(out)
    gmsh.finalize()

    R = rot_z(ang)
    a = Geometry().load(src)
    b = Geometry().load(out)
    bad_p = [p.tag for p in a.parts if p.tag not in b.part_by_tag or abs(b.part_by_tag[p.tag].volume - p.volume) > 1e-6 * p.volume
             or np.linalg.norm(b.part_by_tag[p.tag].centroid - R @ p.centroid) > 1e-6]
    bad_f = [t for t, f in a.faces.items() if t not in b.faces or abs(b.faces[t].area - f.area) > 1e-6 * max(f.area, 1e-12)
             or np.linalg.norm(b.faces[t].centroid - R @ f.centroid) > 1e-6]
    print(f"rotated {ang:+.1f} deg about Z: parts {len(a.parts)} -> {len(b.parts)}, tags changed: parts {bad_p}, faces {len(bad_f)}")
    if bad_p or bad_f:
        raise SystemExit("tags not stable; project not updated")
    for pm in model.point_masses:
        pm.location = (R @ np.asarray(pm.location, float)).tolist()
        if pm.direction:
            pm.direction = (R @ np.asarray(pm.direction, float)).tolist()
    for lc in model.load_cases:
        lc.g_direction = (R @ np.asarray(lc.g_direction, float)).tolist()
        lc.down_direction = (R @ np.asarray(lc.down_direction, float)).tolist()
        for ld in lc.loads:
            ld.vector = (R @ np.asarray(ld.vector, float)).tolist()
            if ld.direction:
                ld.direction = (R @ np.asarray(ld.direction, float)).tolist()
            if ld.location:
                ld.location = (R @ np.asarray(ld.location, float)).tolist()
    for ps in model.parts:
        if ps.printed_direction:
            ps.printed_direction = (R @ np.asarray(ps.printed_direction, float)).tolist()
    model.step_path = str(Path(out).resolve())
    model.save(proj)
    print("project updated:", proj)


if __name__ == "__main__":
    main()
