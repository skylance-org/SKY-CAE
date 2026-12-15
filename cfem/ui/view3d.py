"""3D view: one actor per part built from the BRep face triangulation, face
picking by click, selection highlighting, and a results overlay."""
from __future__ import annotations

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Signal, QObject, QTimer
from PySide6.QtWidgets import QWidget, QHBoxLayout
from vtkmodules.vtkRenderingCore import vtkCellPicker

from ..geometry import Geometry
from ..mesh import Mesh
from ..postprocess import Results
from .. import viewer
from .range_scale import RangeScale

PART_PALETTE = np.array([
    [141, 170, 200], [205, 160, 120], [160, 190, 150], [190, 150, 190], [210, 200, 140],
    [150, 200, 200], [200, 150, 150], [170, 170, 170], [120, 160, 210], [220, 180, 150],
], dtype=np.uint8)
SEL_COLOR = np.array([255, 120, 0], dtype=np.uint8)
HILITE_COLOR = np.array([80, 200, 255], dtype=np.uint8)
SCALAR_LABELS = {
    "von_mises_MPa": "von Mises [MPa]", "disp_mm": "Displacement [mm]", "safety_factor": "Safety factor",
    "status": "Status map", "s1_MPa": "Max principal [MPa]", "s3_MPa": "Min principal [MPa]",
}


def _data_range(mesh, name: str) -> list[float]:
    arr = mesh.point_data.get(name) if name in mesh.point_data else mesh.cell_data.get(name)
    if arr is None or len(arr) == 0:
        return [0.0, 1.0]
    a = np.asarray(arr, float)
    if a.ndim > 1:
        a = np.linalg.norm(a, axis=1)
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    return [lo, hi if hi > lo else lo + 1.0]


def _band(mesh, name: str, lo: float, hi: float):
    """Cells of `mesh` whose value of `name` lies in [lo, hi] (point data: any point of the
    cell in the band). Streamline tubes are one long triangle strip per side, which would keep
    a whole line for a single point in the band: they are split into triangles first."""
    pref = "point" if name in mesh.point_data else "cell"
    try:
        if pref == "point" and getattr(mesh, "n_strips", 0) > 0:
            mesh = mesh.triangulate()
        return mesh.threshold([lo, hi], scalars=name, preference=pref, all_scalars=False)
    except Exception:  # noqa: BLE001
        return None


class View3D(QWidget):
    face_clicked = Signal(int, int)        # face_tag, part_tag
    cfd_face_clicked = Signal(int)         # flow scene: the "face" cell value of the clicked triangle (painting)
    pick_mode_changed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.plotter = QtInteractor(self)
        lay.addWidget(self.plotter.interactor, 1)
        # the flow scene's colour scale with the two band handles (hidden outside flow scenes)
        self.range_scale = RangeScale(self)
        self.range_scale.hide()
        self.range_scale.rangeChanged.connect(self._range_requested)
        lay.addWidget(self.range_scale, 0)
        self._cfd_scalar: list[tuple] = []           # (actor, original mesh, scalars name) of the coloured items
        self._range_pending: tuple[float, float] | None = None
        self._range_timer = QTimer(self)
        self._range_timer.setSingleShot(True)
        self._range_timer.setInterval(60)
        self._range_timer.timeout.connect(self._apply_pending_range)
        self.plotter.set_background("white")
        self.plotter.add_axes()
        self.plotter.enable_trackball_style()
        self.geom: Geometry | None = None
        self.mesh: Mesh | None = None
        self.part_pd: dict[int, pv.PolyData] = {}
        self.actors: dict[int, object] = {}
        self.actor_to_part: dict[int, int] = {}
        self.selected: set[int] = set()
        self.highlighted: set[int] = set()
        self.hidden_parts: set[int] = set()
        self.show_edges = False
        self.opacity = 1.0
        self.pick_mode = False
        self.result_actor = None
        self.result_grid: pv.UnstructuredGrid | None = None
        self.cfd_actors: list = []
        self.cfd_items: list[dict] | None = None
        self.cfd_shown = False
        self.cfd_pick_mode = False                   # flow scene: clicks on a "pick" item report its face
        self._cfd_pick: list[tuple] = []             # (actor, mesh) of the flow items that can be clicked
        self._press_pos = None
        self.picker = vtkCellPicker()
        self.picker.SetTolerance(0.0005)
        self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_press)
        self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_release)

    # ---------------------------------------------------------------- build
    def clear_all(self):
        self.plotter.clear()
        self.plotter.add_axes()
        self.part_pd.clear()
        self.actors.clear()
        self.actor_to_part.clear()
        self.selected.clear()
        self.highlighted.clear()
        self.result_actor = None
        self.result_grid = None
        self.ann_actors = []
        self.cfd_actors = []
        self._cfd_scalar = []
        self._cfd_pick = []
        self.cfd_shown = False
        self.range_scale.hide()

    # ------------------------------------------------------------ flow scene
    def set_cfd_scene(self, items: list[dict] | None, reset_camera: bool = True, focus=None):
        """Show the flow study's objects: dicts with mesh (pyvista), name, and either
        scalars/cmap/clim/title or color, plus style, show_edges, opacity, line_width,
        show_scalar_bar. `rgb`: name of a cell array of colours to draw directly (changed in
        place and redrawn with `render`); `pick`: clicks on the item emit cfd_face_clicked with
        its "face" cell value while cfd_pick_mode is on. None removes the scene. `focus`: bounds
        the camera frames (default: everything). Structural actors are hidden while a scene is shown."""
        for a in self.cfd_actors:
            try:
                self.plotter.remove_actor(a)
            except Exception:
                pass
        self.cfd_actors = []
        self.cfd_items = items
        self._cfd_scalar = []
        self._cfd_pick = []
        self._range_timer.stop()
        self._range_pending = None
        if items:
            for title in list(self.plotter.scalar_bars.keys()):
                try:
                    self.plotter.remove_scalar_bar(title)
                except Exception:
                    pass
            # the scale on the right belongs to the item that asked for the scalar bar (else the first coloured one)
            bar = next((it for it in items if it.get("scalars") and it.get("show_scalar_bar", True)),
                       next((it for it in items if it.get("scalars")), None))
            bar_title = bar.get("title", bar["scalars"]) if bar else None
            for it in items:
                kw = dict(name=it["name"], pickable=bool(it.get("pick")), reset_camera=False,
                          style=it.get("style", "surface"),
                          show_edges=it.get("show_edges", False), opacity=it.get("opacity", 1.0),
                          line_width=it.get("line_width", 1.0), lighting=it.get("lighting", True))
                if it.get("rgb"):
                    kw.update(scalars=it["rgb"], rgb=True)
                elif it.get("scalars"):
                    clim = it.get("clim")
                    if clim is None:
                        clim = _data_range(it["mesh"], it["scalars"])
                    kw.update(scalars=it["scalars"], cmap=it.get("cmap", "jet"), clim=list(clim), show_scalar_bar=False)
                else:
                    kw.update(color=it.get("color", "#9ecae1"))
                act = self.plotter.add_mesh(it["mesh"], **kw)
                self.cfd_actors.append(act)
                if it.get("pick"):
                    self._cfd_pick.append((act, it["mesh"]))
                if it.get("scalars") and it.get("title", it["scalars"]) == bar_title:
                    self._cfd_scalar.append((it["name"], it["mesh"], it["scalars"], kw))
            if bar is not None:
                clim = bar.get("clim") or _data_range(bar["mesh"], bar["scalars"])
                narrowed = self.range_scale.configure(bar_title, bar.get("cmap", "jet"), clim)
                self.range_scale.show()
                if narrowed:
                    self._apply_range(*self.range_scale.values())
            else:
                self.range_scale.hide()
            self.cfd_shown = True
            if reset_camera:
                if focus is not None:
                    self.plotter.reset_camera(bounds=list(focus))
                else:
                    self.plotter.reset_camera()
        else:
            self.cfd_shown = False
            self.range_scale.hide()
        self._apply_visibility()
        if self.result_actor is not None:
            self.result_actor.SetVisibility(not self.cfd_shown)
        self.plotter.render()

    # ---- band filter driven by the handles on the colour scale
    def _range_requested(self, lo: float, hi: float):
        """Handles moved: filter after a short pause so a drag does not threshold on every pixel."""
        self._range_pending = (lo, hi)
        self._range_timer.start()

    def _apply_pending_range(self):
        if self._range_pending is not None:
            lo, hi = self._range_pending
            self._range_pending = None
            self._apply_range(lo, hi)

    def _apply_range(self, lo: float, hi: float):
        """Show only the cells of the coloured flow objects whose value lies in [lo, hi];
        the full range puts the original meshes back."""
        full = not self.range_scale.is_narrowed()
        for name, mesh, scalars, kw in self._cfd_scalar:
            shown = mesh if full else _band(mesh, scalars, lo, hi)
            old = self.plotter.renderer.actors.get(name)
            if old is not None:
                self.plotter.remove_actor(old, render=False)
                self.cfd_actors = [a for a in self.cfd_actors if a is not old]
            if shown is None or shown.n_cells == 0:
                continue
            # add_mesh with the same name and the same colour settings: the actor is replaced, the colours stay
            act = self.plotter.add_mesh(shown, **kw)
            self.cfd_actors.append(act)
        self.plotter.render()

    def show_cfd(self, on: bool):
        """Switch between the structural view and the flow scene kept from the last call."""
        if on and self.cfd_items and not self.cfd_actors:
            self.set_cfd_scene(self.cfd_items, reset_camera=False)
            return
        if not on and self.cfd_actors:
            items = self.cfd_items
            self.set_cfd_scene(None)
            self.cfd_items = items

    def set_model(self, geom: Geometry, mesh: Mesh):
        self.clear_all()
        self.geom, self.mesh = geom, mesh
        for i, part in enumerate(geom.parts):
            pd = viewer.part_surface(mesh, geom, part.tag)
            if pd.n_cells == 0:
                continue
            base = PART_PALETTE[i % len(PART_PALETTE)]
            pd.cell_data["base"] = np.tile(base, (pd.n_cells, 1))
            pd.cell_data["colors"] = pd.cell_data["base"].copy()
            self.part_pd[part.tag] = pd
            actor = self.plotter.add_mesh(pd, scalars="colors", rgb=True, name=f"part_{part.tag}",
                                          show_edges=self.show_edges, opacity=self.opacity, pickable=True)
            self.actors[part.tag] = actor
            self.actor_to_part[id(actor)] = part.tag
        self.plotter.reset_camera()
        self.plotter.render()

    def set_results(self, res: Results | None, scalar: str = "von_mises_MPa", warp: float = 0.0, clim=None):
        if self.result_actor is not None:
            self.plotter.remove_actor(self.result_actor)
            self.result_actor = None
        if res is None or self.mesh is None:
            for a in self.actors.values():
                a.SetVisibility(True)
            self._apply_visibility()
            self.plotter.render()
            return
        # only the parts that were solved: an unticked part (a body replaced by its mass) has no
        # result and would stand undeformed next to the deformed shape
        solved = frozenset(p.part_tag for p in res.parts) or None
        if self.result_grid is None or getattr(self, "_result_parts", None) != solved:
            self.result_grid = viewer.volume_grid(self.mesh, solved)
            self._result_parts = solved
        viewer.attach_results(self.result_grid, res)
        surf = self.result_grid.extract_surface(algorithm="dataset_surface")
        if warp:
            surf = surf.warp_by_vector("displacement", factor=warp)
        for a in self.actors.values():
            a.SetVisibility(False)
        # drop stale colour bars; pyvista keeps one per title and they overlap
        for title in list(self.plotter.scalar_bars.keys()):
            try:
                self.plotter.remove_scalar_bar(title)
            except Exception:
                pass
        if scalar == "status":
            self.result_actor = self.plotter.add_mesh(
                surf, scalars="status", cmap=[viewer.STATUS_COLORS[0], viewer.STATUS_COLORS[1], viewer.STATUS_COLORS[2]],
                clim=[0, 2], categories=True, show_scalar_bar=False, show_edges=self.show_edges, name="results")
        else:
            cmap = "RdYlGn" if scalar == "safety_factor" else "jet"
            self.result_actor = self.plotter.add_mesh(
                surf, scalars=scalar, cmap=cmap, clim=clim, show_edges=self.show_edges, name="results",
                scalar_bar_args=dict(title=SCALAR_LABELS.get(scalar, scalar), vertical=True, color="black",
                                     position_x=0.88, position_y=0.12, width=0.06, height=0.7,
                                     title_font_size=16, label_font_size=14, n_labels=6, fmt="%.3g",
                                     font_family="arial", shadow=False))
        self.plotter.render()

    # ----------------------------------------------------------- annotations
    def set_annotations(self, prims: dict | None):
        """Draw constraints (blue faces), loads (arrows, spheres) and labels on top
        of either the setup or the results view."""
        for a in getattr(self, "ann_actors", []):
            try:
                self.plotter.remove_actor(a)
            except Exception:
                pass
        self.ann_actors = []
        self.ann_prims = prims
        if not prims or self.mesh is None:
            self.plotter.render()
            return
        vis = getattr(self, "ann_visible", True)
        for f in prims["faces"]:
            pds = [viewer.face_polydata(self.mesh, t) for t in f["face_tags"]]
            pds = [p for p in pds if p is not None]
            if not pds:
                continue
            pd = pv.merge(pds) if len(pds) > 1 else pds[0]
            act = self.plotter.add_mesh(pd, color=f["color"], show_edges=True, line_width=2, opacity=0.95,
                                        name="ann_" + f["name"], pickable=False, reset_camera=False)
            self.ann_actors.append(act)
        for ar in prims["arrows"]:
            arrow = pv.Arrow(start=ar["start"], direction=ar["direction"], scale=ar["length"],
                             tip_length=0.3, tip_radius=0.12, shaft_radius=0.045)
            act = self.plotter.add_mesh(arrow, color=ar["color"], name="ann_" + ar["name"], pickable=False,
                                        reset_camera=False)
            self.ann_actors.append(act)
        for sp in prims["spheres"]:
            act = self.plotter.add_mesh(pv.Sphere(radius=sp["radius"], center=sp["center"]), color=sp["color"],
                                        name="ann_" + sp["name"], pickable=False, reset_camera=False)
            self.ann_actors.append(act)
        if prims["labels"]:
            pts = np.array([p for p, _ in prims["labels"]])
            txt = [t for _, t in prims["labels"]]
            act = self.plotter.add_point_labels(pts, txt, name="ann_labels", font_size=12, point_size=0,
                                                shape_opacity=0.75, text_color="black", always_visible=True,
                                                show_points=False, reset_camera=False)
            self.ann_actors.append(act)
        for a in self.ann_actors:
            a.SetVisibility(vis)
        self.plotter.render()

    def set_annotations_visible(self, on: bool):
        self.ann_visible = on
        for a in getattr(self, "ann_actors", []):
            a.SetVisibility(on)
        self.plotter.render()

    # ------------------------------------------------------------ appearance
    def set_show_edges(self, on: bool):
        self.show_edges = on
        for a in self.actors.values():
            a.GetProperty().SetEdgeVisibility(on)
        if self.result_actor is not None:
            self.result_actor.GetProperty().SetEdgeVisibility(on)
        self.plotter.render()

    def set_opacity(self, value: float):
        self.opacity = value
        for a in self.actors.values():
            a.GetProperty().SetOpacity(value)
        self.plotter.render()

    def set_part_visible(self, part_tag: int, visible: bool):
        if visible:
            self.hidden_parts.discard(part_tag)
        else:
            self.hidden_parts.add(part_tag)
        self._apply_visibility()
        self.plotter.render()

    def _apply_visibility(self):
        for t, a in self.actors.items():
            a.SetVisibility(t not in self.hidden_parts and self.result_actor is None and not self.cfd_shown)

    def reset_camera(self):
        self.plotter.reset_camera()
        self.plotter.render()

    # -------------------------------------------------------------- selection
    def set_selected(self, faces, highlighted=()):
        self.selected = set(int(f) for f in faces)
        self.highlighted = set(int(f) for f in highlighted)
        self._recolor()

    def _recolor(self):
        for ptag, pd in self.part_pd.items():
            ft = pd.cell_data["face_tag"]
            col = pd.cell_data["base"].copy()
            if self.highlighted:
                m = np.isin(ft, list(self.highlighted))
                col[m] = HILITE_COLOR
            if self.selected:
                m = np.isin(ft, list(self.selected))
                col[m] = SEL_COLOR
            pd.cell_data["colors"] = col
        self.plotter.render()

    def set_pick_mode(self, on: bool):
        self.pick_mode = on
        self.pick_mode_changed.emit(on)

    # ---------------------------------------------------------------- picking
    def _pick_cfd_face(self, pos) -> int | None:
        """The "face" value of the flow-scene triangle under the screen position, or None."""
        self.picker.Pick(pos[0], pos[1], 0, self.plotter.renderer)
        actor, cell = self.picker.GetActor(), self.picker.GetCellId()
        if actor is None or cell < 0:
            return None
        addr = actor.GetAddressAsString("")
        mesh = next((m for a, m in self._cfd_pick if a.GetAddressAsString("") == addr), None)
        if mesh is None:
            ds = self.picker.GetDataSet()
            mesh = next((m for _, m in self._cfd_pick if ds is not None and m.n_cells == ds.GetNumberOfCells()
                         and m.n_points == ds.GetNumberOfPoints()), None)
        if mesh is None or "face" not in mesh.cell_data or cell >= mesh.n_cells:
            return None
        return int(mesh.cell_data["face"][cell])

    def cfd_face_at(self, point) -> int | None:
        """The "face" value of the pickable flow item at a 3D point (m): for tests, where no mouse clicks."""
        p = np.asarray(point, float)
        for _, mesh in self._cfd_pick:
            if "face" in mesh.cell_data:
                return int(mesh.cell_data["face"][mesh.find_closest_cell(p)])
        return None

    def _on_press(self, *args):
        self._press_pos = self.plotter.iren.get_event_position()

    def _on_release(self, *args):
        if self._press_pos is None:
            return
        pos = self.plotter.iren.get_event_position()
        moved = abs(pos[0] - self._press_pos[0]) + abs(pos[1] - self._press_pos[1])
        self._press_pos = None
        if moved <= 4 and self.cfd_shown:
            # flow scene: only its own pickable items answer (painting faces for the mesh refinement)
            if self.cfd_pick_mode and self._cfd_pick:
                face = self._pick_cfd_face(pos)
                if face is not None:
                    self.cfd_face_clicked.emit(face)
            return
        if moved > 4 or not self.pick_mode or self.result_actor is not None:
            return
        self.picker.Pick(pos[0], pos[1], 0, self.plotter.renderer)
        actor = self.picker.GetActor()
        cell = self.picker.GetCellId()
        if actor is None or cell < 0:
            return
        ptag = self.actor_to_part.get(id(actor))
        if ptag is None:
            # fall back: match by dataset
            ds = self.picker.GetDataSet()
            for t, pd in self.part_pd.items():
                if ds is not None and pd.n_cells == ds.GetNumberOfCells() and pd.n_points == ds.GetNumberOfPoints():
                    ptag = t
                    break
        if ptag is None:
            return
        ftag = int(self.part_pd[ptag].cell_data["face_tag"][cell])
        self.face_clicked.emit(ftag, ptag)
