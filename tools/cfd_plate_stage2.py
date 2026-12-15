r"""Second-stage scheme trials on the round-nosed plate with a resolved wall (2026-11-10):
    python tools\cfd_plate_stage2.py [--iters 800] [--timeout 2400] [--turb SST|SA] [name ...]
One first-order start (300 iterations) is made once in runs\validation\plate\diag_stage2_round and
every candidate restarts from it. Prints status, shear vs Prandtl-Schlichting, pressure drag."""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd.study import CFDStudy                       # noqa: E402
from cfd import pipeline, su2_config, su2_runner, results   # noqa: E402
from cfd.validation import shapes                    # noqa: E402

args = sys.argv[1:]
iters = int(args[args.index("--iters") + 1]) if "--iters" in args else 800
timeout = float(args[args.index("--timeout") + 1]) if "--timeout" in args else 2400.0
turb = args[args.index("--turb") + 1] if "--turb" in args else "SST"
names = [a for a in args if not a.startswith("--") and a not in ("SST", "SA") and not a.isdigit()]

CANDIDATES = {
    "jst": {"CONV_NUM_METHOD_FLOW": "JST", "MUSCL_FLOW": "NO", "JST_SENSOR_COEFF": "( 0.5, 0.02 )"},
    "jst_lowdiss": {"CONV_NUM_METHOD_FLOW": "JST", "MUSCL_FLOW": "NO", "JST_SENSOR_COEFF": "( 0.5, 0.005 )"},
    "van_albada": {"SLOPE_LIMITER_FLOW": "VAN_ALBADA_EDGE"},
    "venkat1": {"SLOPE_LIMITER_FLOW": "VENKATAKRISHNAN_WANG", "VENKAT_LIMITER_COEFF": "1.0"},
    "gg_recon": {"NUM_METHOD_GRAD_RECON": "GREEN_GAUSS"},
    "venkat_wang": {"SLOPE_LIMITER_FLOW": "VENKATAKRISHNAN_WANG"},
    "unlimited_cfl1": {"SLOPE_LIMITER_FLOW": "NONE", "CFL_NUMBER": "1.0", "CFL_ADAPT": "NO"},
}
work = Path(__file__).resolve().parents[1] / "runs" / "validation" / "plate"
L = 0.25
step = shapes.plate_elliptic(work / f"plate_{L * 1e3:.0f}_ell.step", L * 1e3, 0.4 * L * 1e3, 2.0)
st = CFDStudy(name=f"diag_stage2_round_{turb}", body_step=str(step), fidelity="coarse")
st.conditions.speed = 50.0
st.domain.symmetry = "none"
st.numerics.turbulence = turb
st.numerics.wall_functions = False
st.numerics.iterations = iters
wd = work / st.name
wd.mkdir(parents=True, exist_ok=True)
fm, _ = pipeline.load_or_generate_mesh(st, wd, log=print)
su2 = wd / "fluid.su2"
if not su2.exists():
    fm.write_su2(su2, st.conditions.frame())
stage1 = wd / "restart_stage1.dat"
if not stage1.exists():
    cfg = su2_config.write(st, fm, wd, su2.name, iterations=300, extra={"MUSCL_FLOW": "NO"})
    print("stage 1: 300 first-order iterations ...")
    r1 = su2_runner.run(cfg, log=print)
    if not r1.finished:
        sys.exit("stage 1 failed")
    shutil.copyfile(wd / "restart_flow.dat", stage1)
    shutil.copyfile(wd / "history.csv", wd / "history_stage1.csv")
h1 = su2_runner.read_history(wd / "history_stage1.csv")
r1res = h1.residual
start = float(r1res[:10].max()) if r1res is not None and len(r1res) else None
out = {}
for name in (names or list(CANDIDATES)):
    extra = CANDIDATES[name]
    print(f"=== {name}: {extra}")
    shutil.copyfile(stage1, wd / "restart_flow.dat")
    cfg = su2_config.write(st, fm, wd, su2.name, restart=True, extra=extra)
    t0 = time.time()
    run = su2_runner.run(cfg, log=lambda *a: None, timeout=timeout)
    v = run.verdict
    if run.finished:
        res = results.evaluate(st, fm, wd, run.surface, run.history, run.seconds, run.ranks, log=print,
                               residual_start=start)
        out[name] = (v["status"], res.force_shear[0], res.force_pressure[0], res.yplus_mean)
        print(f"    {v['status']} after {v['iterations']} iterations, residual drop {res.convergence['residual_drop']:.1f}; "
              f"shear {res.force_shear[0]:.3f} N ({res.force_shear[0] / 0.369 * 100:.0f} % of Prandtl-Schlichting), "
              f"pressure {res.force_pressure[0]:.3f} N, y+ mean {res.yplus_mean:.1f}, {time.time() - t0:.0f} s")
        shutil.copyfile(wd / "surface_body.vtp", wd / f"surface_body_{name}.vtp")
        shutil.copyfile(wd / "history.csv", wd / f"history_{name}.csv")
    else:
        out[name] = (v["status"], None, None, None)
        print(f"    {v['status']} / not finished after {v['iterations']} iterations: "
              f"{'; '.join(run.errors[-2:]) or 'no error line'}  ({time.time() - t0:.0f} s)")
print("summary:")
for k, v in out.items():
    print(f"  {k:16s} {v}")
