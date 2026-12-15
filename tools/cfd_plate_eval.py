"""Evaluate a finished flat-plate run folder (after SU2 exited) without solving again:
    python tools/cfd_plate_eval.py SA|SST coarse --wall 0.75 --length 0.25 [--nowf]
Same arguments as cfd_plate_turb.py; prints shear vs the flat-plate formulas."""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd.study import CFDStudy          # noqa: E402
from cfd import pipeline, results       # noqa: E402
from cfd.su2_runner import read_history  # noqa: E402
from cfd.validation import shapes       # noqa: E402

args = sys.argv[1:]
turb = next((a for a in args if a in ("SA", "SST")), "SST")
fid = next((a for a in args if a in ("coarse", "medium", "fine")), "coarse")
L = float(args[args.index("--length") + 1]) if "--length" in args else 0.25
W, T = 0.4 * L, 0.008 * L
work = Path(__file__).resolve().parents[1] / "runs" / "validation" / "plate"
square = "--square" in args
if square:
    step = work / f"plate_{L * 1e3:.0f}.step"
else:
    step = work / f"plate_{L * 1e3:.0f}_ell.step"
st = CFDStudy(name=f"plate_{L * 1e3:.0f}{'' if square else '_ell'}_{fid}_{turb}", body_step=str(step), fidelity=fid)
st.conditions.speed = 50.0
st.numerics.turbulence = turb
st.numerics.wall_functions = "--nowf" not in args
if "--wall" in args:
    st.wall_size = float(args[args.index("--wall") + 1]) * 1e-3
    st.name += f"_w{args[args.index('--wall') + 1]}"
if not st.numerics.wall_functions:
    st.name += "_nowf"
wd = work / st.name
fm, _ = pipeline.load_or_generate_mesh(st, wd, log=print)
hist = read_history(wd / "history.csv")
res = results.evaluate(st, fm, wd, history=hist, solve_seconds=0.0, ranks=8, log=print)
print(res.summary())
for ck in res.checks:
    print(f"  [{'ok' if ck.ok else 'CHECK'}] {ck.name}: {ck.text}")
air = st.conditions.air()
Re = air.rho * 50.0 * L / air.mu
q = st.dynamic_pressure()
A = 2 * L * W
print(f"{st.name}: shear force along the flow {res.force_shear[0]:.3f} N; y+ mean {res.yplus_mean:.0f}; "
      f"turbulent Prandtl-Schlichting {0.074 / Re ** 0.2 * q * A:.3f} N, laminar Blasius {1.328 / math.sqrt(Re) * q * A:.3f} N; "
      f"pressure (edge) {res.force_pressure[0]:.3f} N; total {res.drag:.3f} N")
