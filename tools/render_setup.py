"""Picture of a project's set-up without meshing it for analysis: parts from a
coarse surface mesh, constraint faces blue, named parts highlighted, point masses
as spheres with labels, the load case acceleration as an arrow.

usage: python tools/render_setup.py project.cfem.json out.png [--highlight REGEX] [--focus Z1,Z2,...]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import gmsh
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfem.geometry import Geometry   # noqa: E402
from cfem.model import Model         # noqa: E402
from cfem.units import G0            # noqa: E402


def surfaces(geom: Geometry, size_mm: float, curv: int = 12) -> dict[int, pv.PolyData]:
    gmsh.option.setNumber("Mesh.MeshSizeMax", size_mm)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size_mm / 3)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curv)
    gmsh.option.setNumber("Mesh.Algorithm", 1)
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    gmsh.option.setNumber("General.AbortOnError", 0)
    gmsh.model.mesh.generate(2)
    out = {}
    for part in geom.parts:
        for f in part.faces:
            et, tags, nodes = gmsh.model.mesh.getElements(2, f.tag)
            tri = [np.asarray(n).reshape(-1, 3) for t, n in zip(et, nodes) if t == 2]
            if not tri:
                continue
            tri = np.vstack(tri)
            ids, xyz, _ = gmsh.model.mesh.getNodes(2, f.tag, includeBoundary=True)
            ids = np.asarray(ids)
            pts = np.asarray(xyz).reshape(-1, 3) * 1e-3
            order = np.argsort(ids)
            idx = order[np.searchsorted(ids[order], tri)]
            pd = pv.PolyData(pts, np.hstack([np.full((len(idx), 1), 3), idx]).ravel())
            out[f.tag] = pd
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("out")
    ap.add_argument("--highlight", default="Ramp|saddle", help="regex on part names drawn in red")
    ap.add_argument("--focus", default="", help="comma list of z positions (mm) for close-up views")
    ap.add_argument("--size", type=float, default=3.0, help="surface mesh size mm")
    ap.add_argument("--curv", type=int, default=12, help="nodes per curvature circle (lower = faster)")
    args = ap.parse_args()
    model = Model.load(args.project)
    geom = Geometry().load(model.step_path)
    names = {p.part_tag: p.name for p in model.parts}
    included = {p.part_tag for p in model.active_parts()}
    faces = surfaces(geom, args.size, args.curv)
    fixed = {f for c in model.constraints for f in c.face_tags}
    hl = re.compile(args.highlight, re.I)
    focus = [float(z) * 1e-3 for z in args.focus.split(",") if z.strip()]
    lc = model.load_cases[0] if model.load_cases else None
    a = lc.acceleration() if lc else np.zeros(3)
    size = geom.size

    n_views = 2 + len(focus)
    pl = pv.Plotter(off_screen=True, shape=(1, n_views), window_size=(900 * n_views, 900), border=False)
    pl.set_background("white")

    def draw(view: int, label: str, cam=None, zoom: float = 1.0, show_labels=True):
        pl.subplot(0, view)
        # one actor per part (thousands of per-face actors make VTK crawl)
        grey, red_, blue = [], [], []
        for part in geom.parts:
            if part.tag not in included:
                continue
            name = names.get(part.tag, part.name)
            red = bool(hl.search(name))
            for f in part.faces:
                pd = faces.get(f.tag)
                if pd is None:
                    continue
                (blue if f.tag in fixed else (red_ if red else grey)).append(pd)
        if grey:
            pl.add_mesh(pv.merge(grey), color="#c8cdd3", show_edges=False, opacity=0.55 if focus else 1.0)
        if red_:
            pl.add_mesh(pv.merge(red_), color="#d62728", show_edges=False, opacity=0.95)
        if blue:
            pl.add_mesh(pv.merge(blue), color="#1e6fd9", show_edges=False)
        pts, txt = [], []
        for pm in model.point_masses:
            c = np.asarray(pm.location)
            r = 0.004 + 0.012 * (pm.mass / max(p.mass for p in model.point_masses)) ** 0.5
            pl.add_mesh(pv.Sphere(radius=r, center=c), color="#ff8c00")
            pts.append(c)
            txt.append(f"{pm.name.split(' (')[0][:28]}: {pm.mass*1e3:.0f} g")
        if show_labels and pts:
            pl.add_point_labels(np.array(pts), txt, font_size=11, point_size=0, shape_opacity=0.7,
                                text_color="black", always_visible=True, show_points=False)
        if np.linalg.norm(a) > 0:
            d = a / np.linalg.norm(a)
            start = geom.bbox[1] + 0.04 * size
            pl.add_mesh(pv.Arrow(start=start, direction=d, scale=0.18 * size, tip_length=0.3, tip_radius=0.12,
                                 shaft_radius=0.05), color="#c71585")
            g = a / G0
            pl.add_point_labels([start], [f"{lc.name}: ({g[0]:.1f}, {g[1]:.1f}, {g[2]:.1f}) g"], font_size=12,
                                point_size=0, shape_opacity=0.7, text_color="black", always_visible=True, show_points=False)
        for c in model.constraints:
            cs = [geom.faces[f].centroid for f in c.face_tags if f in geom.faces]
            if cs:
                pl.add_point_labels([np.mean(cs, axis=0)], [f"fixed: {c.name}"], font_size=12, point_size=0,
                                    shape_opacity=0.7, text_color="#1e6fd9", always_visible=True, show_points=False)
        pl.add_text(label, position="upper_left", font_size=11, color="black")
        pl.add_axes()
        if cam is not None:
            pl.camera_position = cam
        else:
            pl.view_isometric()
        pl.camera.zoom(zoom)

    draw(0, "overview: grey structure, red ramp saddles, blue fixed backs, orange point masses, magenta acceleration")
    draw(1, "side view (x up, z along the body)", cam="yz", zoom=1.4, show_labels=False)
    for i, z in enumerate(focus):
        pl.subplot(0, 2 + i)
        draw(2 + i, f"close-up at z = {z*1e3:.0f} mm", show_labels=False)
        pl.camera.focal_point = (0.0, 0.0, z)
        pl.camera.position = (0.25, -0.2, z + 0.2)
        pl.camera.up = (0, 1, 0)
        pl.camera.zoom(1.0)
        pl.reset_camera_clipping_range()
    pl.screenshot(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
