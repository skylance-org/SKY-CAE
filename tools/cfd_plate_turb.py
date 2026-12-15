"""Flat-plate skin friction with a chosen turbulence model:
    python tools/cfd_plate_turb.py SA|SST [coarse|medium] [--nowf] [--square] [--wall mm] [--length L_m] [--iters N] [--ranks N]
                                  [--yplus 1] [--growth 1.15] [--layers N] [--edge 4 [--curvature-only]]
                                  [--set KEY=VALUE] [--tag name]
Compares the integrated wall shear with Cf = 0.074 / Re^0.2 (both sides). Written 2026-11-09 to
check why SA + wall functions gave laminar-level friction on the MK06 rocket. --nowf resolves the
wall with prism layers (no wall function), the trustworthy way to get friction (2026-11-10)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd.study import CFDStudy          # noqa: E402
from cfd import pipeline                # noqa: E402
from cfd.validation import shapes       # noqa: E402

args = sys.argv[1:]
turb = next((a for a in args if a in ("SA", "SST")), "SST")
fid = next((a for a in args if a in ("coarse", "medium", "fine")), "coarse")
ranks = int(args[args.index("--ranks") + 1]) if "--ranks" in args else 0
iters = int(args[args.index("--iters") + 1]) if "--iters" in args else 0
L = float(args[args.index("--length") + 1]) if "--length" in args else 0.25
# thickness scales with the length (2 mm at 250 mm): the nose radius must stay a few surface cells, a 1 mm
# nose under 15 mm cells on the 1.5 m plate was a knife edge for the prism extrusion (2026-11-10)
W, T = 0.4 * L, 0.008 * L
work = Path(__file__).resolve().parents[1] / "runs" / "validation" / "plate"
# --square: the old slab with square edges (its blunt leading edge thickens the boundary layer); default:
# elliptic leading and trailing edges, the shape to compare with the flat-plate formulas
square = "--square" in args
if square:
    step = shapes.plate(work / f"plate_{L * 1e3:.0f}.step", L * 1e3, W * 1e3, T * 1e3)
else:
    step = shapes.plate_elliptic(work / f"plate_{L * 1e3:.0f}_ell.step", L * 1e3, W * 1e3, T * 1e3)
st = CFDStudy(name=f"plate_{L * 1e3:.0f}{'' if square else '_ell'}_{fid}_{turb}", body_step=str(step), fidelity=fid)
st.conditions.speed = 50.0
st.domain.symmetry = "none"                            # the plate has no cut face; a long plate's top face was taken as one
st.numerics.turbulence = turb
st.numerics.wall_functions = "--nowf" not in args
if "--wall" in args:                                   # wall cell size in mm, overrides the y+ band
    st.wall_size = float(args[args.index("--wall") + 1]) * 1e-3
    st.name += f"_w{args[args.index('--wall') + 1]}"
if not st.numerics.wall_functions:
    st.name += "_nowf"
if "--yplus" in args:                                  # resolved wall: first-node y+ and layer growth
    st.numerics.yplus = float(args[args.index("--yplus") + 1])
    st.name += f"_y{args[args.index('--yplus') + 1]}"
if "--growth" in args:
    st.numerics.bl_growth = float(args[args.index("--growth") + 1])
    st.name += f"_g{args[args.index('--growth') + 1]}"
if "--layers" in args:
    st.numerics.bl_layers = int(args[args.index("--layers") + 1])
    st.name += f"_n{args[args.index('--layers') + 1]}"
if "--edge" in args:                                   # finer surface cells at curved and sharp edges (the nose)
    st.edge_refine = int(args[args.index("--edge") + 1])
    st.name += f"_e{st.edge_refine}"
    if "--curvature-only" in args:                     # leave the plate's sharp side edges alone (27k instead of
        from cfd import domain as _domain              # 62k triangles at --edge 4, the nose runs of 2026-11-17)
        _domain._sharp_convex_curves = lambda *a, **k: []
for i, a in enumerate(args):                           # --set KEY=VALUE: SU2 option override, --tag names the variant
    if a == "--set":
        k, v = args[i + 1].split("=", 1)
        st.numerics.su2_options[k] = v
if "--tag" in args:
    st.name += f"_{args[args.index('--tag') + 1]}"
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
cf_lam = 1.328 / math.sqrt(Re)
A = 2 * L * W
print(f"{turb}: Re {Re:.3g}; shear force along the flow {res.force_shear[0]:.3f} N; y+ mean {res.yplus_mean:.1f}")
print(f"flat plate, both sides: turbulent Prandtl-Schlichting {cf_ps * q * A:.3f} N, laminar Blasius {cf_lam * q * A:.3f} N")
print(f"shear / Prandtl-Schlichting: {res.force_shear[0] / (cf_ps * q * A) * 100:.0f} %")
print(f"pressure (edge) force {res.force_pressure[0]:.3f} N; total drag {res.drag:.3f} N")
