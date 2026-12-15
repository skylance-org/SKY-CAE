r"""Build the fluid mesh of a study with a resolved wall (prism layers) without solving,
check the prisms, write the SU2 file and render a cut through the layers:

    python tools\cfd_layers_check.py plate|cube|cube_half [coarse|medium] [--wall mm]
    python tools\cfd_layers_check.py MK06\MK06_flow.skycae.json MK06_100ms_half [--cut z_mm] [--remesh]

For a project study the cut is a plane normal to the flow axis at the given body
coordinate (default: a fin root region), plus a close-up at the body. Pictures land
next to the run as <study>_layers_*.png. Prints cells, work cells and the solve-time
estimate (2026-11-10)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd.study import CFDStudy          # noqa: E402
from cfd import pipeline, domain        # noqa: E402
from cfd.validation import shapes       # noqa: E402

args = sys.argv[1:]
if not args:
    print(__doc__)
    sys.exit(2)
ROOT = Path(__file__).resolve().parents[1]
fid = next((a for a in args if a in ("coarse", "medium", "fine")), "coarse")
remesh = "--remesh" in args
cut_at = float(args[args.index("--cut") + 1]) if "--cut" in args else None

if args[0].endswith(".json"):
    from cfem.model import Model
    model = Model.load(Path(args[0]))
    names = [a for a in args[1:] if not a.startswith("--") and a not in ("coarse", "medium", "fine")]
    st = next(CFDStudy.from_dict(d) for d in model.cfd_studies if d["name"] == names[0])
    st.numerics.wall_functions = False
    wd = Path(st.result_dir) if st.result_dir else pipeline.study_dir(st, Path(model.step_path).stem if model.step_path else None)
else:
    work = ROOT / "runs" / "validation" / args[0].split("_")[0]
    if args[0] == "plate":
        L = 0.25
        step = shapes.plate(work / f"plate_{L * 1e3:.0f}.step", L * 1e3, 0.4 * L * 1e3, 2.0)
        st = CFDStudy(name=f"plate_{L * 1e3:.0f}_{fid}_SST_nowf", body_step=str(step), fidelity=fid)
        st.conditions.speed = 50.0
    else:
        half = args[0] == "cube_half"
        step = shapes.cube(work / ("cube_half.step" if half else "cube.step"), 100.0, half=half)
        st = CFDStudy(name="cube_" + fid + ("_half" if half else "") + "_nowf", body_step=str(step), fidelity=fid)
        st.conditions.speed = 20.0
    st.numerics.wall_functions = False
    if "--wall" in args:
        st.wall_size = float(args[args.index("--wall") + 1]) * 1e-3
        st.name += f"_w{args[args.index('--wall') + 1]}"
    wd = work / st.name

wd.mkdir(parents=True, exist_ok=True)
t0 = time.time()
fm, _ = pipeline.load_or_generate_mesh(st, wd, log=print, force=remesh)
print(f"mesh ready in {time.time() - t0:.0f} s: {fm.summary()}")
print(f"work cells (tets + 3 prisms): {fm.work_cells:,}; estimated solve for {st.iterations()} iterations on 8 ranks: "
      f"{pipeline.estimate_seconds(fm.work_cells, st.iterations(), 8) / 60:.0f} min; "
      f"memory about {domain.memory_gb(fm.work_cells):.1f} GB")
print("layers:", fm.layers)

# prism shape: SU2's sub-tetrahedra (bottom (0,1,2) pointing away from the top), first-layer heights
import pyvista as pv
p = fm.points[fm.prisms.astype(np.int64)]
n_body = len(fm.markers["body"])
nb_ = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
nt_ = np.cross(p[:, 4] - p[:, 3], p[:, 5] - p[:, 3])
worst = np.inf
bad = np.zeros(len(p), bool)
for i in range(3):
    s1 = -np.einsum("ij,ij->i", nb_, p[:, 3 + i] - p[:, i])
    s2 = -np.einsum("ij,ij->i", nt_, p[:, 3 + i] - p[:, i])
    bad |= (s1 <= 0) | (s2 <= 0)
    worst = min(worst, float(s1.min()), float(s2.min()))
print(f"prisms: {int(bad.sum())} inside out or twisted (SU2 sub-tetrahedra test), worst {worst:.3e}")
first = np.linalg.norm(p[:n_body, 3:6] - p[:n_body, 0:3], axis=2)      # layer 0 heights at the three nodes
print(f"first layer height: {first.min() * 1e6:.1f} to {first.max() * 1e6:.1f} um (target {fm.layers['first'] * 1e6:.1f})")

su2 = wd / "fluid_check.su2"
t1 = time.time()
fm.write_su2(su2, st.conditions.frame())
print(f"wrote {su2.name} ({su2.stat().st_size / 1e6:.0f} MB) in {time.time() - t1:.0f} s")

# pictures: a cut normal to the flow axis through the layers, and a close-up
grid = fm.volume_grid()
bb = fm.body_bbox
kf = int(np.argmax(np.abs(np.asarray(domain.AXES[st.conditions.flow_axis]))))
if cut_at is None:
    cut_at = (0.25 * bb[0][kf] + 0.75 * bb[1][kf]) * 1e3 if st.conditions.flow_axis.startswith("-") else \
        (0.75 * bb[0][kf] + 0.25 * bb[1][kf]) * 1e3
normal = [0, 0, 0]
normal[kf] = 1
origin = [0.0, 0.0, 0.0]
origin[kf] = cut_at * 1e-3
sl = grid.slice(normal=normal, origin=origin)
body = fm.body_polydata()
ext = (bb[1] - bb[0]).max()
for name, zoom in (("overview", 1.0), ("closeup", 6.0)):
    pl = pv.Plotter(off_screen=True, window_size=[1400, 1000])
    pl.set_background("white")
    pl.add_mesh(sl, show_edges=True, color="#dbe6f3", edge_color="#1f3b63", line_width=0.6)
    pl.add_mesh(body, color="#c0c0c0", opacity=0.35)
    pl.add_text(f"{st.name}: cut at {'xyz'[kf]} = {cut_at:.0f} mm, {name}\n{fm.summary()}", position="upper_left",
                font_size=10, color="black")
    pl.view_vector(normal, viewup=[0, 0, 1] if kf != 2 else [0, 1, 0])
    c = np.asarray(body.center)
    c[kf] = origin[kf]
    pl.camera.focal_point = c.tolist()
    pl.camera.position = (c + np.asarray(normal) * ext * 3).tolist()
    pl.camera.parallel_projection = True
    pl.camera.parallel_scale = (0.5 * ext * 0.8) / zoom
    if name == "closeup":
        # look at the lowest point of the body section in the viewing plane (a fin root or the wall)
        pts = np.asarray(body.points)
        sel = np.abs(pts[:, kf] - origin[kf]) < 0.02 * ext
        if sel.any():
            k_up = 2 if kf != 2 else 1
            i = np.argmin(pts[sel][:, k_up])
            fp = pts[sel][i].copy()
            fp[kf] = origin[kf]
            pl.camera.focal_point = fp.tolist()
            pl.camera.position = (fp + np.asarray(normal) * ext * 3).tolist()
    out = wd / f"{st.name}_layers_{name}.png"
    pl.screenshot(str(out))
    pl.close()
    print("picture:", out)
