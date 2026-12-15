r"""Close-up of the prism layers at a fin root of the MK06 resolved-wall mesh (cut normal to
the body axis): python tools\mk06_fin_root_picture.py [z_mm] -> <run>\MK06_100ms_half_resolved_fin_root.png"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfd.domain import FluidMesh   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
run = ROOT / "runs" / "DH06-00133-V3_Habiert" / "cfd" / "MK06_100ms_half_resolved"
z_mm = float(sys.argv[1]) if len(sys.argv) > 1 else 180.0
fm = FluidMesh.load(run / f"{run.name}.fluid.npz")
grid = fm.volume_grid()
sl = grid.slice(normal=[0, 0, 1], origin=[0, 0, z_mm * 1e-3])
body = fm.body_polydata()
# the fin direction from the cut itself: prism-layer points at r just outside the body radius
Q = np.asarray(sl.points)
rq = np.hypot(Q[:, 0], Q[:, 1])
fin = (rq > 27e-3) & (rq < 60e-3)
if not fin.any():
    sys.exit(f"no fin at z = {z_mm} mm")
th = np.arctan2(Q[fin][:, 1], Q[fin][:, 0])
cands = th[np.abs(Q[fin][:, 1]) > 5e-3]            # a fin off the symmetry plane, if there is one
theta = float(np.median(cands if len(cands) else th))
focal = np.array([26e-3 * np.cos(theta), 26e-3 * np.sin(theta), z_mm * 1e-3])
for name, scale in (("fin_root", 0.012), ("fin_root_wide", 0.045)):
    pl = pv.Plotter(off_screen=True, window_size=[1400, 1000])
    pl.set_background("white")
    pl.add_mesh(sl, show_edges=True, color="#dbe6f3", edge_color="#1f3b63", line_width=0.7)
    pl.add_mesh(body, color="#b8b8b8", opacity=0.5)
    pl.add_text(f"MK06 resolved wall: prism layers at the fin root, cut z = {z_mm:.0f} mm\n{fm.summary()}\n"
                f"{fm.layers['n']} layers, first {fm.layers['first'] * 1e6:.1f} um, growth {fm.layers['growth']:.2f}, "
                f"{fm.layers['thickness'] * 1e3:.1f} mm thick, thinned to {fm.layers['thickness_min'] * 1e3:.2f} mm in the corner",
                position="upper_left", font_size=10, color="black")
    pl.camera.focal_point = focal.tolist()
    pl.camera.position = (focal + np.array([0, 0, 1.0])).tolist()
    pl.camera.up = [np.cos(theta), np.sin(theta), 0]
    pl.camera.parallel_projection = True
    pl.camera.parallel_scale = scale
    out = run / f"{run.name}_{name}.png"
    pl.screenshot(str(out))
    pl.close()
    print("picture:", out)
