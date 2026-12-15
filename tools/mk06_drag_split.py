r"""Drag of the MK06 rocket split into parts and into pressure / friction, from a finished
run folder's surface_body.vtp (body frame, flow along -Z, half model doubled):

    python tools\mk06_drag_split.py runs\DH06-00133-V3_Habiert\cfd\MK06_100ms_half [more folders ...]

Parts: nose (z > 608 mm), base (z < 0.5 mm, facing -Z... the flat base at z = 0), boat tail
(z < 52 mm on the body, r < 26 mm), fins (r > 25.5 mm), body (the rest). Written 2026-11-10
to compare the resolved-wall run with the hand build-up of MK06_100ms_results_summary.md."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

PARTS = ("nose", "base", "boat tail", "fins", "body")


def split(folder: Path) -> dict:
    surf = pv.read(str(folder / "surface_body.vtp"))
    c = surf.cell_centers().points * 1e3                     # mm
    n = np.asarray(surf.cell_data["normal"])
    a = np.asarray(surf.cell_data["area"])
    p = np.asarray(surf.cell_data["p_gauge"])
    s = np.asarray(surf.cell_data["shear"])
    sym = int(surf.field_data["symmetry"][0]) if "symmetry" in surf.field_data else 0
    mult = 2.0 if sym else 1.0
    r = np.hypot(c[:, 0], c[:, 1])
    part = np.full(len(c), "body", dtype=object)
    part[r > 25.5] = "fins"
    part[(c[:, 2] < 52.0) & (r <= 26.0)] = "boat tail"
    part[(c[:, 2] < 0.5) & (np.abs(n[:, 2] + 1) < 0.3)] = "base"      # the flat base, normal -Z
    part[c[:, 2] > 608.0] = "nose"
    d = np.array([0.0, 0.0, -1.0])                                      # flow direction (drag is along -Z)
    dFp = -(p * a)[:, None] * n
    dFs = s * a[:, None]
    out = {"folder": str(folder), "parts": {}, "wetted_cm2": {}}
    for name in PARTS:
        m = part == name
        out["parts"][name] = (float((dFp[m] @ d).sum() * mult), float((dFs[m] @ d).sum() * mult))
        out["wetted_cm2"][name] = float(a[m].sum() * mult * 1e4)
    out["total"] = (float((dFp @ d).sum() * mult), float((dFs @ d).sum() * mult))
    yp = np.asarray(surf.cell_data["yplus"]) if "yplus" in surf.cell_data else None
    if yp is not None:
        out["yplus"] = (float(yp.min()), float((yp * a).sum() / a.sum()), float(yp.max()),
                        float(a[yp > 5].sum() / a.sum()))
    return out


def main(folders: list[str]) -> int:
    for f in folders:
        o = split(Path(f))
        print(f"== {o['folder']}")
        print(f"{'part':10s} {'wetted cm2':>11s} {'pressure N':>11s} {'friction N':>11s} {'total N':>9s}")
        for name in PARTS:
            fp, fs = o["parts"][name]
            print(f"{name:10s} {o['wetted_cm2'][name]:11.0f} {fp:11.3f} {fs:11.3f} {fp + fs:9.3f}")
        fp, fs = o["total"]
        print(f"{'TOTAL':10s} {sum(o['wetted_cm2'].values()):11.0f} {fp:11.3f} {fs:11.3f} {fp + fs:9.3f}")
        if "yplus" in o:
            lo, mean, hi, over = o["yplus"]
            print(f"y+ {lo:.1f} to {hi:.1f}, area-weighted mean {mean:.1f}, {over * 100:.0f} % of the area above 5")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
