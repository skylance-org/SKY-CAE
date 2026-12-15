r"""Plausibility of the fin and nose pressure drag of an MK06 run: forward- and rear-facing
projected areas and their mean Cp, per part. python tools\mk06_fin_pressure.py <run folder> [...]"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mk06_drag_split import PARTS   # noqa: E402

d = np.array([0.0, 0.0, -1.0])
for f in sys.argv[1:]:
    surf = pv.read(str(Path(f) / "surface_body.vtp"))
    c = surf.cell_centers().points * 1e3
    n = np.asarray(surf.cell_data["normal"])
    a = np.asarray(surf.cell_data["area"])
    cp = np.asarray(surf.cell_data["cp"])
    q = float(surf.field_data["q"][0])
    r = np.hypot(c[:, 0], c[:, 1])
    part = np.full(len(c), "body", dtype=object)
    part[r > 25.5] = "fins"
    part[(c[:, 2] < 52.0) & (r <= 26.0)] = "boat tail"
    part[(c[:, 2] < 0.5) & (np.abs(n[:, 2] + 1) < 0.3)] = "base"
    part[c[:, 2] > 608.0] = "nose"
    proj = n @ (-d)                      # > 0: faces upstream (forward-facing)
    print(f"== {f}: q {q:.0f} Pa (half model areas x2)")
    print(f"{'part':10s} {'fwd cm2':>8s} {'Cp fwd':>7s} {'rear cm2':>9s} {'Cp rear':>8s} {'drag fwd N':>11s} {'drag rear N':>12s}")
    for name in PARTS:
        m = part == name
        fw = m & (proj > 0.05)
        rw = m & (proj < -0.05)
        A_f = float((a[fw] * proj[fw]).sum() * 2e4)
        A_r = float((a[rw] * -proj[rw]).sum() * 2e4)
        cp_f = float((cp[fw] * a[fw] * proj[fw]).sum() / max((a[fw] * proj[fw]).sum(), 1e-12))
        cp_r = float((cp[rw] * a[rw] * -proj[rw]).sum() / max((a[rw] * -proj[rw]).sum(), 1e-12))
        print(f"{name:10s} {A_f:8.2f} {cp_f:7.2f} {A_r:9.2f} {cp_r:8.2f} {cp_f * q * A_f * 1e-4:11.2f} {-cp_r * q * A_r * 1e-4:12.2f}")
