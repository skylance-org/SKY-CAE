r"""Velocity profile above the flat plate from a run's flow.vtu, against the log law:
    python tools\cfd_plate_profile.py runs\validation\plate\plate_250_coarse_SST_nowf [--x 150] [--speed 50]
x in mm from the leading edge (plate 250 x 100 x 2 mm centred on the origin, upper face z = 1 mm).
The nodes of the prism column nearest to (x, 0) are read directly (VTK cannot interpolate
SU2-ordered wedges). SU2's incompressible output is non-dimensional (velocity / V_ref).
Also prints the eddy-viscosity ratio along the centreline upstream of the plate (free-stream
decay of the inflow turbulence). 2026-11-10."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

args = sys.argv[1:]
folder = Path(args[0])
x_mm = float(args[args.index("--x") + 1]) if "--x" in args else 150.0
V = float(args[args.index("--speed") + 1]) if "--speed" in args else 50.0
L = 0.25
rho, mu = 1.225, 1.789e-5
nu = mu / rho
q = 0.5 * rho * V ** 2
vol = pv.read(str(folder / "flow.vtu"))
P = np.asarray(vol.points)
vel = np.asarray(vol.point_data["Velocity"])
mut = np.asarray(vol.point_data["Eddy_Viscosity"]) if "Eddy_Viscosity" in vol.point_data else None
mul = np.asarray(vol.point_data["Laminar_Viscosity"]) if "Laminar_Viscosity" in vol.point_data else None
scale = V if np.abs(vel).max() < 5.0 else 1.0                # non-dimensional output
print(f"velocity scale {scale:g}; mut/mu over the whole domain: max {float((mut / mul).max()):.2f}")
x = -L / 2 + x_mm * 1e-3
wall = np.flatnonzero((np.abs(P[:, 2] - 1e-3) < 1e-7) & (np.abs(P[:, 0]) < L / 2 - 5e-3) & (np.abs(P[:, 1]) < 0.045))
i0 = wall[np.argmin(np.hypot(P[wall, 0] - x, P[wall, 1]))]
x0, y0 = P[i0, 0], P[i0, 1]
col = np.flatnonzero((np.abs(P[:, 0] - x0) < 1e-7) & (np.abs(P[:, 1] - y0) < 1e-7) & (P[:, 2] >= 1e-3 - 1e-9))
col = col[np.argsort(P[col, 2])]
h = P[col, 2] - 1e-3
u = vel[col, 0] * scale
surf = pv.read(str(folder / "surface_body.vtp"))
c = surf.cell_centers().points
n = np.asarray(surf.cell_data["normal"])
sh = np.asarray(surf.cell_data["shear"])
m = (np.abs(c[:, 0] - x0) < 3e-3) & (n[:, 2] > 0.9) & (np.abs(c[:, 1] - y0) < 3e-3)
tau_run = float(sh[m, 0].mean())
rex = rho * V * (x0 + L / 2) / mu
tau_turb = 0.0592 / rex ** 0.2 * q
ut_run, ut_turb = math.sqrt(tau_run / rho), math.sqrt(tau_turb / rho)
tau_node = mu * u[1] / h[1] if len(h) > 1 else float("nan")
print(f"column at x = {(x0 + L / 2) * 1e3:.1f} mm, y = {y0 * 1e3:.1f} mm, {len(col)} nodes; Re_x {rex:.3g}: wall shear "
      f"run {tau_run:.3f} Pa (u_tau {ut_run:.3f} m/s), from the first node mu*u1/y1 {tau_node:.3f} Pa; turbulent "
      f"correlation {tau_turb:.3f} Pa (u_tau {ut_turb:.3f} m/s)")
print(f"{'y um':>9s} {'u m/s':>8s} {'y+ run':>8s} {'u+ run':>8s} {'loglaw':>8s} {'mut/mu':>8s}")
for i in range(len(col)):
    yp = h[i] * ut_run / nu
    law = 2.44 * math.log(max(yp, 1e-9)) + 5.0 if yp > 11 else yp
    print(f"{h[i] * 1e6:9.1f} {u[i]:8.3f} {yp:8.1f} {u[i] / ut_run:8.2f} {law:8.2f} "
          f"{(mut[col[i]] / mul[col[i]] if mut is not None else float('nan')):8.2f}")
theta = float(np.trapezoid((u / V) * (1 - u / V), h))
print(f"momentum thickness theta {theta * 1e3:.3f} mm; turbulent 0.036 x / Re_x^0.2 = {0.036 * (x0 + L / 2) / rex ** 0.2 * 1e3:.3f} mm, "
      f"laminar 0.664 x / sqrt(Re_x) = {0.664 * (x0 + L / 2) / math.sqrt(rex) * 1e3:.3f} mm")
# free-stream decay upstream of the plate along the centreline, 50 mm above it
tree = cKDTree(P)
print("upstream centreline (z = 50 mm): x [m] -> mut/mu")
for xs in np.linspace(P[:, 0].min() + 0.05, -L / 2 - 0.01, 10):
    _, j = tree.query([xs, 0.0, 0.05])
    print(f"   {xs:8.3f} -> {mut[j] / mul[j]:7.3f}   (node at {P[j, 0]:.3f}, {P[j, 1]:.3f}, {P[j, 2]:.3f})")
