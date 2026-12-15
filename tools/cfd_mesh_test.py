"""Quick check of the fluid mesher on a cube: python tools/cfd_mesh_test.py [coarse|medium] [--half]"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd.study import CFDStudy          # noqa: E402
from cfd import domain                  # noqa: E402
from cfd.validation import shapes       # noqa: E402

fid = next((a for a in sys.argv[1:] if a in ("coarse", "medium", "fine")), "coarse")
half = "--half" in sys.argv
work = Path(__file__).resolve().parents[1] / "runs" / "validation" / "cube"
step = shapes.cube(work / ("cube_half.step" if half else "cube.step"), 100.0, half=half)
st = CFDStudy(name="cube_half" if half else "cube", body_step=str(step), fidelity=fid)
st.conditions.speed = 20.0
print(st.summary(0.1))
t0 = time.time()
fm, plan, prev = domain.build(st, work, log=print)
print("plan:", plan.summary())
print("estimate", prev["estimate_cells"], "actual", fm.n_cells, "ratio cells/body tris", fm.n_cells / prev["n_body_tris"])
print("markers:", {k: len(v) for k, v in fm.markers.items()})
print("frontal area m2", fm.frontal_area, "(expected 0.01 full / 0.005 half)")
p = fm.save(domain.mesh_path(st, work))
fm.write_su2(work / "cube.su2", st.conditions.frame())
print("written", p, "in", round(time.time() - t0), "s")
