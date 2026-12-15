r"""Short diagnostic runs of the resolved-wall flat plate with numerics variants, to find
what keeps SU2 stable on the prism layers (2026-11-10):
    python tools\cfd_plate_variants.py [--iters 80] [--ranks 8] [--square] [name ...]
Each variant runs in runs\validation\plate\diag_<name>[_round] and the verdict is printed (round-nosed
plate unless --square)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd.study import CFDStudy          # noqa: E402
from cfd import pipeline                # noqa: E402
from cfd.validation import shapes       # noqa: E402

args = sys.argv[1:]
iters = int(args[args.index("--iters") + 1]) if "--iters" in args else 80
ranks = int(args[args.index("--ranks") + 1]) if "--ranks" in args else 0
names = [a for a in args if not a.startswith("--") and not a.isdigit()]

# (turbulence model, SU2 overrides, first-order stage iterations: 0 = default staged run, -1 = single run)
VARIANTS = {
    "base": ("SST", {}, -1),
    "fo": ("SST", {"MUSCL_FLOW": "NO"}, -1),
    "gg": ("SST", {"NUM_METHOD_GRAD": "GREEN_GAUSS"}, -1),
    "lim": ("SST", {"SLOPE_LIMITER_FLOW": "VENKATAKRISHNAN_WANG"}, -1),
    "sa": ("SA", {}, -1),
    "cfl1": ("SST", {"CFL_NUMBER": "1.0", "CFL_ADAPT": "NO"}, -1),
    "fo_sa": ("SA", {"MUSCL_FLOW": "NO"}, -1),
    # the limited FDS upwind flux dumps momentum into the layers (theta grows 2x what the wall shear
    # explains, Cf 56 % of turbulent, 2026-11-10): the JST central scheme has only 4th-order dissipation
    "jst": ("SST", {"CONV_NUM_METHOD_FLOW": "JST", "JST_SENSOR_COEFF": "( 0.5, 0.02 )"}, -1),
    "jst_lowdiss": ("SST", {"CONV_NUM_METHOD_FLOW": "JST", "JST_SENSOR_COEFF": "( 0.5, 0.005 )"}, -1),
    "jst_staged": ("SST", {"CONV_NUM_METHOD_FLOW": "JST", "JST_SENSOR_COEFF": "( 0.5, 0.02 )"}, 0),
    "beta1": ("SST", {"BETA_FACTOR": "1.0"}, 0),
}
work = Path(__file__).resolve().parents[1] / "runs" / "validation" / "plate"
L = 0.25
square = "--square" in args
if square:
    step = shapes.plate(work / f"plate_{L * 1e3:.0f}.step", L * 1e3, 0.4 * L * 1e3, 2.0)
else:
    step = shapes.plate_elliptic(work / f"plate_{L * 1e3:.0f}_ell.step", L * 1e3, 0.4 * L * 1e3, 2.0)
results = {}
for name in (names or list(VARIANTS)):
    turb, opts, fo = VARIANTS[name]
    st = CFDStudy(name=f"diag_{name}" + ("" if square else "_round"), body_step=str(step), fidelity="coarse")
    st.conditions.speed = 50.0
    st.numerics.turbulence = turb
    st.numerics.wall_functions = False
    st.numerics.iterations = iters
    st.numerics.first_order_iters = fo
    st.numerics.su2_options = dict(opts)
    wd = work / st.name
    print(f"=== {name}: {turb} {opts}")
    t0 = time.time()
    fm, _ = pipeline.load_or_generate_mesh(st, wd, log=lambda *a: None)
    try:
        res, run = pipeline.run_study(st, fm, wd, log=lambda *a: None, ranks=ranks, timeout=1800)
        v = run.verdict
        results[name] = (v["status"], v["residual_drop"], res.force_shear[0], res.yplus_mean)
        print(f"    {v['status']} after {v['iterations']} iterations, residual drop {v['residual_drop']:.1f}, "
              f"shear {res.force_shear[0]:.3f} N ({res.force_shear[0] / 0.369 * 100:.0f} % of Prandtl-Schlichting), "
              f"pressure {res.force_pressure[0]:.3f} N, y+ mean {res.yplus_mean:.1f}, {time.time() - t0:.0f} s")
    except Exception as e:  # noqa: BLE001
        msg = str(e).splitlines()[0]
        results[name] = ("FAILED", msg)
        print(f"    FAILED: {msg}  ({time.time() - t0:.0f} s)")
print("summary:")
for k, v in results.items():
    print(f"  {k:8s} {v}")
