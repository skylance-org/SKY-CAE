"""Flat-plate skin friction check: 500 x 200 x 2 mm plate along the flow at 50 m/s
(Re 1.7e6 on the length). The integrated wall shear on the two large faces is
compared with the turbulent flat-plate estimate Cf = 0.074 / Re^0.2 (Prandtl-
Schlichting) and with Cf = 0.455 / log10(Re)^2.58 (Schlichting), both sides.
python tools/cfd_plate_run.py [coarse|medium] [--iters N] [--ranks N]"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd.study import CFDStudy          # noqa: E402
from cfd import pipeline                # noqa: E402
from cfd.validation import shapes       # noqa: E402

args = sys.argv[1:]
fid = next((a for a in args if a in ("coarse", "medium", "fine")), "coarse")
ranks = int(args[args.index("--ranks") + 1]) if "--ranks" in args else 0
iters = int(args[args.index("--iters") + 1]) if "--iters" in args else 0
work = Path(__file__).resolve().parents[1] / "runs" / "validation" / "plate"
L = float(args[args.index("--length") + 1]) if "--length" in args else 0.5
W, T = 0.4 * L, 0.002
step = shapes.plate(work / f"plate_{L * 1e3:.0f}.step", L * 1e3, W * 1e3, T * 1e3)
st = CFDStudy(name=f"plate_{L * 1e3:.0f}_{fid}", body_step=str(step), fidelity=fid)
st.conditions.speed = 50.0
st.numerics.iterations = iters
wd = work / st.name
print(st.summary(L))
fm, _ = pipeline.load_or_generate_mesh(st, wd, log=print)
res, run = pipeline.run_study(st, fm, wd, log=print, ranks=ranks)
print(res.summary())
air = st.conditions.air()
Re = air.rho * 50.0 * L / air.mu
q = st.dynamic_pressure()
cf_ps = 0.074 / Re ** 0.2
cf_s = 0.455 / math.log10(Re) ** 2.58
A = 2 * L * W
print(f"Re {Re:.3g}; shear force along the flow {res.force_shear[0]:.3f} N")
print(f"flat plate, both sides: Prandtl-Schlichting {cf_ps * q * A:.3f} N, Schlichting {cf_s * q * A:.3f} N")
print(f"pressure (edge) force {res.force_pressure[0]:.3f} N; total drag {res.drag:.3f} N")
