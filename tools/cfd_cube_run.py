"""Cube drag validation: python tools/cfd_cube_run.py [coarse|medium] [--half] [--nowf] [--wall mm] [--ranks N] [--iters N] [--threads 1]
Expected drag coefficient of a cube facing the flow: about 1.05 on the frontal area.
--nowf: resolved wall with prism layers instead of wall functions (study name gets _nowf); --wall sets the
surface cell size (the resolved preset gives 1 mm on the 100 mm cube, 840k prisms: use --wall 3)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd.study import CFDStudy          # noqa: E402
from cfd import pipeline                # noqa: E402
from cfd.validation import shapes       # noqa: E402

args = sys.argv[1:]
fid = next((a for a in args if a in ("coarse", "medium", "fine")), "coarse")
half = "--half" in args
ranks = int(args[args.index("--ranks") + 1]) if "--ranks" in args else 0
iters = int(args[args.index("--iters") + 1]) if "--iters" in args else 0
work = Path(__file__).resolve().parents[1] / "runs" / "validation" / "cube"
step = shapes.cube(work / ("cube_half.step" if half else "cube.step"), 100.0, half=half)
st = CFDStudy(name="cube_" + fid + ("_half" if half else "") + ("_nowf" if "--nowf" in args else ""),
              body_step=str(step), fidelity=fid)
st.conditions.speed = 20.0
st.numerics.iterations = iters
st.numerics.wall_functions = "--nowf" not in args
if "--wall" in args:                                   # surface / wall cell size in mm
    st.wall_size = float(args[args.index("--wall") + 1]) * 1e-3
    st.name += f"_w{args[args.index('--wall') + 1]}"
if "--threads" in args:                                # meshing threads: gmsh repeats exactly only with 1 thread
    st.threads = int(args[args.index("--threads") + 1])    # (8 threads: 476,804 to 477,150 tetrahedra, 2026-11-18)
    st.name += f"_t{st.threads}"
wd = work / st.name
print(st.summary(0.1))
fm, _ = pipeline.load_or_generate_mesh(st, wd, log=print)
st.threads = 0                                         # --threads is for the mesher only: the solver takes all cores
print("estimated solve:", round(pipeline.estimate_seconds(fm.work_cells, st.iterations(), ranks or 8) / 60, 1), "min")
t0 = time.time()


def prog(v):
    print(f"  it {v['iterations']}  res drop {v['residual_drop']:.2f}  CD {v.get('drag')}  {v['status']}  {v['seconds']:.0f} s")


res, run = pipeline.run_study(st, fm, wd, log=print, on_progress=prog, ranks=ranks)
print(res.summary())
print("rate cell-it/s/rank:", fm.work_cells * run.history.n / run.seconds / run.ranks)
print(f"pressure drag {res.force_pressure[0]:.3f} N, shear {res.force_shear[0]:.3f} N along x")
