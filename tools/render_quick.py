"""Instant picture of a project set-up without meshing: parts as translucent
bounding boxes, highlighted parts in red, their fixed faces in blue, point masses
as spheres with labels, the load case acceleration as an arrow.

usage: python tools/render_quick.py project.cfem.json out.png [--highlight REGEX]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfem.geometry import Geometry   # noqa: E402
from cfem.model import Model         # noqa: E402
from cfem.units import G0            # noqa: E402


def box(bb):
    lo, hi = bb
    return pv.Box(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("out")
    ap.add_argument("--highlight", default="Lug")
    args = ap.parse_args()
    model = Model.load(args.project)
    geom = Geometry().load(model.step_path)
    names = {p.part_tag: p.name for p in model.parts}
    included = {p.part_tag for p in model.active_parts()}
    hl = re.compile(args.highlight, re.I)
    fixed = {f for c in model.constraints for f in c.face_tags}
    lc = model.load_cases[0] if model.load_cases else None
    a = lc.acceleration() if lc else np.zeros(3)
    size = geom.size

    pl = pv.Plotter(off_screen=True, shape=(1, 3), window_size=(2700, 900), border=False)
    pl.set_background("white")

    def draw(view, title, cam, zoom=1.0, labels=True):
        pl.subplot(0, view)
        for part in geom.parts:
            if part.tag not in included:
                continue
            red = bool(hl.search(names.get(part.tag, part.name)))
            pl.add_mesh(box(part.bbox), color="#d62728" if red else "#b8bec6", opacity=0.9 if red else 0.25,
                        show_edges=True, edge_color="#777777", line_width=0.5)
            for f in part.faces:
                if f.tag in fixed:
                    pl.add_mesh(box(f.bbox + np.array([[-1e-4, -1e-4, -1e-4], [1e-4, 1e-4, 1e-4]])), color="#1e6fd9")
        pts, txt = [], []
        mmax = max((p.mass for p in model.point_masses), default=1.0)
        for pm in model.point_masses:
            c = np.asarray(pm.location)
            pl.add_mesh(pv.Sphere(radius=0.004 + 0.012 * (pm.mass / mmax) ** 0.5, center=c), color="#ff8c00")
            if pm.mass >= 0.02:
                pts.append(c)
                txt.append(f"{pm.name.split(' (')[0][:26]}: {pm.mass*1e3:.0f} g")
        if labels and pts:
            pl.add_point_labels(np.array(pts), txt, font_size=11, point_size=0, shape_opacity=0.7, text_color="black",
                                always_visible=True, show_points=False)
        if np.linalg.norm(a) > 0:
            d = a / np.linalg.norm(a)
            start = np.array([0.0, 0.0, geom.bbox[1][2]]) + np.array([0.0, 0.0, 0.03 * size])
            pl.add_mesh(pv.Arrow(start=start, direction=d, scale=0.2 * size, tip_length=0.3, tip_radius=0.12,
                                 shaft_radius=0.05), color="#c71585")
            g = a / G0
            if labels:
                pl.add_point_labels([start + d * 0.2 * size], [f"{lc.name}: ({g[0]:.0f}, {g[1]:.0f}, {g[2]:.0f}) g"],
                                    font_size=12, point_size=0, shape_opacity=0.7, text_color="black",
                                    always_visible=True, show_points=False)
        if labels:
            for c in model.constraints:
                cs = [geom.faces[f].centroid for f in c.face_tags if f in geom.faces]
                if cs:
                    pl.add_point_labels([np.mean(cs, axis=0)], [f"fixed: {c.name}"], font_size=12, point_size=0,
                                        shape_opacity=0.7, text_color="#1e6fd9", always_visible=True, show_points=False)
        pl.add_text(title, position="upper_left", font_size=11, color="black")
        pl.add_axes()
        pl.camera_position = cam
        pl.camera.zoom(zoom)

    draw(0, "side view, looking along -X: body axis Z up, lug normal +Y to the right", "yz", 1.3)
    draw(1, "front view, looking along Z: lugs at +Y (top), 6 g along +Y, 1 g along +X", "xy", 1.2, labels=False)
    draw(2, "isometric", "iso", 1.2, labels=False)
    pl.screenshot(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
