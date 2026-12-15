r"""Skin-friction distribution along the flat plate from a finished run folder, against the
laminar (Blasius) and turbulent (0.0592 / Re_x^0.2) local curves:
    python tools\cfd_plate_cf.py runs\validation\plate\plate_250_coarse_SST_nowf [--length 0.25] [--speed 50]
Prints Cf in x bins (upper and lower face) and the laminar / turbulent share; writes cf_x.png (2026-11-10)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

args = sys.argv[1:]
folder = Path(args[0])
L = float(args[args.index("--length") + 1]) if "--length" in args else 0.25
V = float(args[args.index("--speed") + 1]) if "--speed" in args else 50.0
rho, mu = 1.225, 1.789e-5
q = 0.5 * rho * V ** 2
surf = pv.read(str(folder / "surface_body.vtp"))
c = surf.cell_centers().points
n = np.asarray(surf.cell_data["normal"])
a = np.asarray(surf.cell_data["area"])
s = np.asarray(surf.cell_data["shear"])
faces = np.abs(n[:, 2]) > 0.9                      # the two large faces (normal +-z), not the edges
x = c[faces, 0] + L / 2                            # 0 at the leading edge
cf = s[faces, 0] / q                               # streamwise shear coefficient
w = a[faces]
bins = np.linspace(0, L, 26)
print(f"{'x mm':>7s} {'Re_x':>9s} {'Cf run':>9s} {'Cf lam':>9s} {'Cf turb':>9s} {'run/turb':>9s}")
rows = []
for i in range(len(bins) - 1):
    m = (x >= bins[i]) & (x < bins[i + 1])
    if not m.any():
        continue
    xm = 0.5 * (bins[i] + bins[i + 1])
    rex = rho * V * xm / mu
    cfm = float((cf[m] * w[m]).sum() / w[m].sum())
    lam = 0.664 / math.sqrt(rex)
    tur = 0.0592 / rex ** 0.2
    rows.append((xm, rex, cfm, lam, tur))
    print(f"{xm * 1e3:7.1f} {rex:9.3g} {cfm:9.5f} {lam:9.5f} {tur:9.5f} {cfm / tur:9.2f}")
total = float((cf * w).sum() * q)
print(f"shear on the two faces {total:.3f} N; fully turbulent Prandtl-Schlichting {0.074 / (rho * V * L / mu) ** 0.2 * q * 2 * L * 0.4 * L:.3f} N")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = np.asarray(rows)
    fig, ax = plt.subplots(figsize=(7, 4), tight_layout=True)
    ax.plot(r[:, 0] * 1e3, r[:, 2], "o-", label="run")
    ax.plot(r[:, 0] * 1e3, r[:, 3], "--", label="laminar Blasius")
    ax.plot(r[:, 0] * 1e3, r[:, 4], "--", label="turbulent 0.0592/Re^0.2")
    ax.set_xlabel("x from the leading edge [mm]")
    ax.set_ylabel("Cf")
    ax.set_ylim(0, 0.012)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(folder.name)
    fig.savefig(folder / "cf_x.png", dpi=110)
    print("picture:", folder / "cf_x.png")
except Exception as e:  # noqa: BLE001
    print("no picture:", e)
