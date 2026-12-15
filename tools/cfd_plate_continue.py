r"""Continue a finished resolved-wall plate run from its restart file with other numerics, to test
pseudo-time convergence (2026-11-10):
    python tools\cfd_plate_continue.py <run folder> [--cfl 200] [--iters 400] [--adapt]
Prints the shear before and after."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd.domain import FluidMesh                     # noqa: E402
from cfd.results import CFDResults                   # noqa: E402
from cfd.study import CFDStudy                       # noqa: E402
from cfd import su2_config, su2_runner, results      # noqa: E402

args = sys.argv[1:]
wd = Path(args[0])
cfl = float(args[args.index("--cfl") + 1]) if "--cfl" in args else 200.0
iters = int(args[args.index("--iters") + 1]) if "--iters" in args else 400
fm = FluidMesh.load(next(wd.glob("*.fluid.npz")))
before = CFDResults.load(wd / "summary.json")
L = fm.ref_length
# rebuild the study from the run folder name and the mesh settings
s = fm.settings
st = CFDStudy(name=wd.name, body_step=str(wd.parent / (wd.name.split("_coarse")[0].split("_medium")[0] + ".step")),
              fidelity=s["fidelity"])
st.conditions.speed = s["speed"]
st.domain.symmetry = "none"
st.numerics.turbulence = s["turbulence"]
st.numerics.wall_functions = False
shutil.copyfile(wd / "restart_flow.dat", wd / "restart_before_continue.dat")
shutil.copyfile(wd / "summary.json", wd / "summary_before_continue.json")
extra = {"CFL_NUMBER": f"{cfl:g}", "CFL_ADAPT": "YES" if "--adapt" in args else "NO",
         "CFL_ADAPT_PARAM": f"( 0.5, 1.2, {cfl / 4:g}, {cfl * 10:g} )"}
cfg = su2_config.write(st, fm, wd, "fluid.su2", restart=True, iterations=iters, extra=extra)
print(f"continuing {wd.name} for {iters} iterations at CFL {cfl:g}: shear before {before.force_shear[0]:.3f} N")
run = su2_runner.run(cfg, log=print)
if run.finished:
    res = results.evaluate(st, fm, wd, run.surface, run.history, run.seconds, run.ranks, log=print)
    print(f"after: shear {res.force_shear[0]:.3f} N (before {before.force_shear[0]:.3f}), pressure {res.force_pressure[0]:.3f} N, "
          f"{run.verdict['status']}, residual drop {run.verdict['residual_drop']:.1f}")
    print(f"{st.name}: shear / Prandtl-Schlichting {res.force_shear[0] / (0.074 / st.reynolds(L) ** 0.2 * st.dynamic_pressure() * 2 * L * 0.4 * L) * 100:.0f} %")
else:
    print("FAILED:", run.errors[-2:])
