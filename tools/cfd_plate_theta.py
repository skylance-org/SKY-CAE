r"""Momentum thickness along the flat plate from a run's flow.vtu, following the prism columns
by index (the volume output keeps the mesh point order; columns near the nose are tilted):
    python tools\cfd_plate_theta.py <run folder> [--speed 50] [--length 0.25]
Prints theta(x) against the turbulent / laminar flat-plate values and the Cf implied by d(theta)/dx."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfd.domain import FluidMesh   # noqa: E402

args = sys.argv[1:]
folder = Path(args[0])
V = float(args[args.index("--speed") + 1]) if "--speed" in args else 50.0
L = float(args[args.index("--length") + 1]) if "--length" in args else 0.25
H = 0.5 * 0.008 * L                             # half thickness: the upper face sits at z = H
nu = 1.789e-5 / 1.225
fm = FluidMesh.load(next(folder.glob("*.fluid.npz")))
vol = pv.read(str(folder / "flow.vtu"))
from scipy.spatial import cKDTree   # noqa: E402
P = np.asarray(vol.points)
tree = cKDTree(P)                               # SU2 renumbers the points: match by position
u_all = np.asarray(vol.point_data["Velocity"])[:, 0] * V


def u_at(points: np.ndarray) -> np.ndarray:
    d, j = tree.query(points)
    if d.max() > 1e-7:
        sys.exit("prism column nodes not found in flow.vtu")
    return u_all[j]
n = fm.layers["n"]
nb = fm.layers["surface_nodes"]
ng = fm.n_points - n * nb                       # gmsh nodes (box, tets, the top level) come first
lvl0 = ng + np.arange(nb)                       # level 0 = the body nodes
Pw = fm.points[lvl0]
upper = np.flatnonzero((np.abs(Pw[:, 2] - H) < 1e-7) & (np.abs(Pw[:, 1]) < 0.18 * L))
print(f"{'x mm':>6s} {'theta mm':>9s} {'turb':>7s} {'lam':>7s} {'Cf=2dth/dx':>11s} {'Cf wall':>8s} {'ue/V':>6s} {'tilt':>5s}"
      f" {'H':>5s} {'Re_th':>6s} {'Cf L-T':>8s} {'wall/L-T':>8s}")
prev = None
surf = pv.read(str(folder / "surface_body.vtp"))
sc = surf.cell_centers().points
sn = np.asarray(surf.cell_data["normal"])
ssh = np.asarray(surf.cell_data["shear"])
q = 0.5 * 1.225 * V ** 2
theta_te = None
for frac in (0.008, 0.016, 0.028, 0.04, 0.06, 0.08, 0.12, 0.18, 0.24, 0.36, 0.48, 0.6, 0.76, 0.92):
    x = -L / 2 + frac * L
    i = upper[np.argmin(np.hypot(Pw[upper, 0] - x, Pw[upper, 1]))]
    idx = [ng + k * nb + i for k in range(n)]
    pts = fm.points[idx]
    d = pts[-1] - pts[0]
    h = np.linalg.norm(pts - pts[0], axis=1)
    uu = u_at(pts)
    ue = uu[-1]
    th = float(np.trapezoid((uu / ue) * (1 - uu / ue), h))
    xr = pts[0, 0] + L / 2
    rex = V * xr / nu
    tt = 0.036 * xr / rex ** 0.2
    tl = 0.664 * xr / np.sqrt(rex)
    m = (np.hypot(sc[:, 0] - pts[0, 0], sc[:, 1] - pts[0, 1]) < 2e-3) & (sn[:, 2] > 0.9)
    cfw = float(ssh[m, 0].mean() / q) if m.any() else float("nan")
    cf = "" if prev is None else f"{2 * (th - prev[1]) / (xr - prev[0]):.5f}"
    tilt = np.degrees(np.arccos(d[2] / np.linalg.norm(d)))
    # shape factor and the Ludwieg-Tillmann friction law: the Cf a turbulent layer with THIS profile has,
    # whatever its history (2026-11-11: separates a wrong wall shear from a layer that started too thick)
    ds = float(np.trapezoid(1 - uu / ue, h))
    Hs = ds / th
    reth = ue * th / nu
    cflt = 0.246 * 10 ** (-0.678 * Hs) * reth ** -0.268
    print(f"{xr * 1e3:6.1f} {th * 1e3:9.4f} {tt * 1e3:7.4f} {tl * 1e3:7.4f} {cf:>11s} {cfw:8.5f} {ue / V:6.3f} {tilt:5.1f}"
          f" {Hs:5.2f} {reth:6.0f} {cflt:8.5f} {cfw / cflt:8.2f}")
    prev = (xr, th)
    theta_te = th
W = 0.4 * L
rho = 1.225
reL = V * L / nu
print(f"momentum deficit at x = {prev[0] * 1e3:.0f} mm on both faces: rho V^2 theta W x 2 = "
      f"{rho * V ** 2 * theta_te * W * 2:.3f} N; Prandtl-Schlichting shear for the whole plate "
      f"{0.074 / reL ** 0.2 * 0.5 * rho * V ** 2 * 2 * L * W:.3f} N (theta would be {0.037 * L / reL ** 0.2 * 1e3:.3f} mm)")
