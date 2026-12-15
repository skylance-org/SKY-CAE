"""pyvista data builders (no Qt here): BRep faces for picking, result grids for
contours, and off-screen screenshots for the report."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv

from .geometry import Geometry
from .mesh import Mesh
from .postprocess import Results, STATUS_OK, STATUS_TEST, STATUS_FAIL

VTK_QUADRATIC_TETRA = 24
STATUS_COLORS = {STATUS_OK: "#2e8b57", STATUS_TEST: "#e6a700", STATUS_FAIL: "#c62828"}


def face_polydata(mesh: Mesh, face_tag: int) -> pv.PolyData | None:
    tris = mesh.face_tris.get(face_tag)
    if tris is None or len(tris) == 0:
        return None
    corners = tris[:, :3]
    uniq, inv = np.unique(corners, return_inverse=True)
    pts = mesh.coords[mesh.index_of(uniq)]
    faces = np.hstack([np.full((len(corners), 1), 3), inv.reshape(-1, 3)]).ravel()
    pd = pv.PolyData(pts, faces)
    pd.point_data["node_id"] = uniq
    pd.field_data["face_tag"] = np.array([face_tag])
    return pd


def part_surface(mesh: Mesh, geom: Geometry, part_tag: int) -> pv.PolyData:
    """All boundary faces of a part as one PolyData with a 'face_tag' cell array."""
    blocks = []
    for f in geom.part_by_tag[part_tag].faces:
        pd = face_polydata(mesh, f.tag)
        if pd is None:
            continue
        pd.cell_data["face_tag"] = np.full(pd.n_cells, f.tag, dtype=np.int64)
        pd.cell_data["part_tag"] = np.full(pd.n_cells, part_tag, dtype=np.int64)
        blocks.append(pd)
    if not blocks:
        return pv.PolyData()
    return pv.merge(blocks) if len(blocks) > 1 else blocks[0]


def volume_grid(mesh: Mesh, part_tags=None) -> pv.UnstructuredGrid:
    """TET10 grid for all (or selected) parts with 'node_id' and 'part_tag' arrays."""
    conns, parts = [], []
    for ptag, (eids, conn) in mesh.part_elements.items():
        if part_tags is not None and ptag not in part_tags:
            continue
        conns.append(conn)
        parts.append(np.full(len(conn), ptag, dtype=np.int64))
    conn = np.vstack(conns)
    # VTK quadratic tetra ordering equals CalculiX (Abaqus) ordering
    idx = mesh.index_of(conn)
    cells = np.hstack([np.full((len(idx), 1), 10), idx]).ravel()
    types = np.full(len(idx), VTK_QUADRATIC_TETRA, dtype=np.uint8)
    grid = pv.UnstructuredGrid(cells, types, mesh.coords)
    grid.point_data["node_id"] = mesh.node_ids
    grid.cell_data["part_tag"] = np.concatenate(parts)
    return grid


def attach_results(grid: pv.UnstructuredGrid, res: Results) -> pv.UnstructuredGrid:
    grid.point_data["displacement"] = res.disp
    grid.point_data["disp_mm"] = res.disp_mag * 1e3
    grid.point_data["von_mises_MPa"] = res.vm / 1e6
    grid.point_data["s1_MPa"] = res.s_principal[:, 0] / 1e6
    grid.point_data["s3_MPa"] = res.s_principal[:, 2] / 1e6
    sf = np.minimum(res.sf, 100.0)
    grid.point_data["safety_factor"] = sf
    grid.point_data["status"] = res.status.astype(np.int32)
    return grid


def screenshot(grid: pv.UnstructuredGrid, scalars: str, path: Path, title: str = "",
               warp: float = 0.0, clim=None, cmap="jet", size=(1200, 800),
               categorical: bool = False, camera=None) -> Path:
    pl = pv.Plotter(off_screen=True, window_size=list(size))
    pl.set_background("white")
    surf = grid.extract_surface(algorithm="dataset_surface")
    if warp:
        surf = surf.warp_by_vector("displacement", factor=warp)
    kw = dict(scalars=scalars, show_edges=False, clim=clim)
    if categorical:
        kw.update(cmap=[STATUS_COLORS[STATUS_OK], STATUS_COLORS[STATUS_TEST], STATUS_COLORS[STATUS_FAIL]],
                  clim=[0, 2], categories=True, show_scalar_bar=False)
    else:
        kw.update(cmap=cmap, scalar_bar_args=dict(title=scalars, vertical=True, color="black", position_x=0.88,
                                                  position_y=0.12, width=0.06, height=0.7, title_font_size=16,
                                                  label_font_size=14, n_labels=6, fmt="%.3g"))
    pl.add_mesh(surf, **kw)
    if title:
        pl.add_text(title, position="upper_left", font_size=12, color="black")
    pl.add_axes()
    if camera is not None:
        pl.camera_position = camera
    else:
        pl.view_isometric()
    pl.screenshot(str(path))
    pl.close()
    return path
