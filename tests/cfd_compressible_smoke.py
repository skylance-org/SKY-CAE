"""Short solver runs of the compressible setting of 1.1.9 at Mach 0.4 on a 500 mm plate, 10 mm thick, with rounded edges (the shape of
the friction checks of November 2026; gmsh refuses the surface mesh of the one-face sphere of shapes.py):

    1  inviscid: Roe second order with the limiter from a uniform field
    2  SST with the boundary layer resolved: first-order Roe start, then the second-order stage (until 1.1.8 the
       start asked for the incompressible FDS flux and could not run above Mach 0.3)

Not a validation: the runs are too short for settled forces. They show that SU2 takes the configurations, that both
stages run and that the result carries the 'local speed' check. python tests/cfd_compressible_smoke.py"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cfd import pipeline                 # noqa: E402
from cfd.study import CFDStudy           # noqa: E402
from cfd.validation import shapes        # noqa: E402

WORK = ROOT / "runs" / "validation" / "plate_mach04"


def study(name: str, turbulence: str) -> CFDStudy:
    s = CFDStudy.new(name)
    s.body_step = str(shapes.plate_elliptic(WORK / "plate_500x10_ell.step", 500.0, 200.0, 10.0))
    s.conditions.mach = 0.4
    s.fidelity = "coarse"
    s.domain.symmetry = "none"       # the plate has no cut face
    s.edge_refine = 1
    s.numerics.turbulence = turbulence
    return s


def main() -> int:
    checks = []
    logs: list[str] = []

    def log(t):
        logs.append(str(t))
        print(t, flush=True)

    # ---- 1 inviscid
    s = study("inviscid", "none")
    s.numerics.iterations = 250
    d = WORK / "inviscid"
    t0 = time.time()
    fm, _ = pipeline.load_or_generate_mesh(s, d, log=log)
    res, run = pipeline.run_study(s, fm, d, log=log)
    cfg = (d / "flow.cfg").read_text()
    names = [c.name for c in res.checks]
    checks.append(("inviscid Mach 0.4 ran with the Roe setting", run.finished and "SOLVER= EULER" in cfg
                   and "CONV_NUM_METHOD_FLOW= ROE" in cfg and "SLOPE_LIMITER_FLOW= VENKATAKRISHNAN" in cfg))
    # stagnation Cp at Mach 0.4 is 1.04; the air speeds up around the rounded leading edge
    checks.append((f"stagnation pressure and local speed plausible (Cp max {res.cp_peak:.2f}, local Mach {res.mach_local:.2f})",
                   0.75 <= res.cp_peak <= 1.15 and 0.4 <= res.mach_local <= 1.2 and "local speed" in names))   # cp_peak: over 0.1 % of the area; single cells overshoot on this coarse mesh (1.25 on 13 Dec 2026), and the inviscid FORCES on it mean nothing
    checks.append(("the log says how the study is calculated", any("compressible flow at Mach 0.40" in l for l in logs)))
    print(f"inviscid: {(time.time() - t0) / 60:.1f} min")
    # ---- 2 resolved wall
    logs.clear()
    s = study("resolved", "SST")
    s.numerics.first_order_iters = 80
    s.numerics.iterations = 120
    d = WORK / "resolved"
    t0 = time.time()
    fm, _ = pipeline.load_or_generate_mesh(s, d, log=log)
    res, run = pipeline.run_study(s, fm, d, log=log)
    cfg = (d / "flow.cfg").read_text()
    checks.append(("resolved Mach 0.4: both stages ran", run.finished and fm.layered and "SOLVER= RANS" in cfg
                   and (d / "history_stage1.csv").exists() and any("stage 2 done" in l for l in logs)))
    checks.append((f"resolved wall: y+ mean {res.yplus_mean:.1f}, friction present", 0.05 < res.yplus_mean < 6.0
                   and abs(sum(x * x for x in res.force_shear)) > 0.0))
    checks.append(("second attempt not needed", not any("retrying" in l for l in logs)))
    print(f"resolved: {(time.time() - t0) / 60:.1f} min")
    ok = all(g for _, g in checks)
    for name, g in checks:
        print(f"  {'pass' if g else 'FAIL'}  {name}")
    print("CFD COMPRESSIBLE SMOKE", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
