"""Robustness experiments on the cube: the same mesh solved with different numerics.
python tools/cfd_cube_variants.py [--iters N] [variant ...]
variants: base (wall functions, CFL adapt) | nowf (no wall functions) | fixedcfl (CFL 5, no adapt)
          | sa (Spalart-Allmaras) | lowcfl (CFL 2 adapt up to 20)"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd.study import CFDStudy          # noqa: E402
from cfd import pipeline, domain        # noqa: E402
from cfd.domain import FluidMesh        # noqa: E402
from cfd.validation import shapes       # noqa: E402

args = sys.argv[1:]
iters = int(args[args.index("--iters") + 1]) if "--iters" in args else 800
names = [a for a in args if not a.startswith("--") and not a.isdigit()] or ["base", "nowf", "fixedcfl"]
work = Path(__file__).resolve().parents[1] / "runs" / "validation" / "cube"
step = work / "cube.step"
if not step.exists():
    shapes.cube(step, 100.0)
# one mesh for all variants
base = CFDStudy(name="cube_var", body_step=str(step), fidelity="coarse")
base.conditions.speed = 20.0
mesh_dir = work / "variants"
fm, _ = pipeline.load_or_generate_mesh(base, mesh_dir, log=print)
print("mesh:", fm.summary())
for name in names:
    st = CFDStudy.from_dict(base.to_dict())
    st.name = f"cube_{name}"
    st.numerics.iterations = iters
    if name == "nowf":
        st.numerics.wall_functions = False
    elif name == "fixedcfl":
        st.numerics.cfl, st.numerics.cfl_adapt = 5.0, False
    elif name == "sa":
        st.numerics.turbulence = "SA"
    elif name == "lowcfl":
        st.numerics.cfl = 2.0
    wd = mesh_dir / name
    wd.mkdir(parents=True, exist_ok=True)
    # share the mesh file
    p = domain.mesh_path(st, wd)
    if not p.exists():
        fm.save(p)
    t0 = time.time()
    try:
        res, run = pipeline.run_study(st, fm, wd, log=lambda s: None)
    except Exception as e:  # noqa: BLE001
        print(f"{name}: FAILED {e}")
        continue
    h = run.history
    cd = h.col("CD")
    r = h.residual
    marks = [int(i) for i in np.linspace(0, h.n - 1, 9)]
    print(f"{name}: {time.time() - t0:.0f} s, {h.n} it, {res.convergence['status']}, res drop {res.convergence['residual_drop']:.1f}, "
          f"Cd {res.cd:.3f}, Cp max {res.cp_max:.2f}, y+ band {res.yplus_in_band * 100:.0f} %")
    print("   CD:", " ".join(f"{cd[i]:.3f}" for i in marks))
    print("   res:", " ".join(f"{r[i]:.1f}" for i in marks))
    log = (wd / "su2.log").read_text(errors="replace")
    print("   y+ warnings:", log.count("did not converge"))
