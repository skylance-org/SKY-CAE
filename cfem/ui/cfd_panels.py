"""Flow (CFD) side panels: study set-up with domain preview, solve with a live
monitor, and results with checks, contours, cut planes and the hand-over to a
structural load case. Shared state on `ctx` (the main window): ctx.cfd_studies
(list of CFDStudy), ctx.cfd_current, ctx.cfd_meshes, ctx.cfd_results, ctx.cfd_plans."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QPushButton, QComboBox,
                               QCheckBox, QSpinBox, QLineEdit, QGroupBox, QFileDialog, QListWidget, QListWidgetItem,
                               QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox, QPlainTextEdit, QSlider)

from cfd.study import CFDStudy, PRESETS, AXES, safe_name
from .i18n import tr
from .panels import tip, _spin, _ro
from . import flow_guide

FLOW_SCALARS = [("cp", "Pressure coefficient Cp"), ("p_gauge", "Pressure [Pa]"), ("yplus", "y+"),
                ("shear_mag", "Wall shear [Pa]")]
EDGE_TIP = ("Smaller surface cells along the edges of the body. The program finds the edges itself: sharp outward "
            "edges (leading, trailing and tip edges of fins, the rim of a flat base) and curved ones (rounded noses "
            "and leading edges). 1 / 2: the cells there are half as large as with 'off', 1 / 4 a quarter. Coarse "
            "edges over-read the load at fin tips and trailing edges: the MK06 rocket at 6° gave 7 % less normal "
            "force and 9 to 19 % less fin load with 1 / 2, for 76 % more surface cells and 70 % more solve time. "
            "'Preview domain' draws the edges found in red and colours the body by cell size. A new study starts "
            "with 1 / 2.")
PAINT_TIP = ("Paint faces: click faces of the body in the 3D view to give them smaller surface cells, the wall cell "
             "size divided by the factor set here (1 / 2 = half the size). Click a painted face again to take it "
             "off, or with another factor to change it. For places that need more than the automatic edge "
             "refinement, for example the narrow leading-edge faces of fins. A knife edge has no face of its own: "
             "the edge refinement covers it. The mesh with the painted faces is drawn when you finish painting. "
             "A factor above 2 also lets curved edges elsewhere go down to that cell size.")
PAINT_BASE = (158, 202, 225)
PAINT_COLORS = {2: (253, 174, 97), 3: (244, 109, 67), 4: (215, 48, 39)}      # above 4: the last one, darker


def _paint_color(factor: int) -> tuple:
    return PAINT_COLORS.get(int(factor), (165, 0, 38))


def _grown(bounds, factor: float = 0.6) -> list[float]:
    """Bounds enlarged by `factor` of their size on every side (camera framing)."""
    b = np.asarray(bounds, float).reshape(3, 2)
    size = float(np.max(b[:, 1] - b[:, 0])) or 1.0
    return [b[0, 0] - factor * size, b[0, 1] + factor * size, b[1, 0] - factor * size, b[1, 1] + factor * size,
            b[2, 0] - factor * size, b[2, 1] + factor * size]


def _box_items(body_pd, bounds, body_scalars=None, extra=()):
    import pyvista as pv
    items = [dict(name="cfd_body", mesh=body_pd, color="#9ecae1", show_edges=True, opacity=1.0)]
    if body_scalars:
        items[0].update(body_scalars)
        items[0]["show_edges"] = False
    if bounds is not None:
        items.append(dict(name="cfd_box", mesh=pv.Box(bounds=list(bounds)), style="wireframe", color="#555555",
                          line_width=1.5))
    items.extend(extra)
    return items


# ================================================================== set-up
class FlowSetupPanel(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self._syncing = False
        lay = QVBoxLayout(self)
        lay.addWidget(flow_guide.link_row(ctx, [("start", "New to flow studies? Start here")]))
        row = QHBoxLayout()
        self.study = tip(QComboBox(), "Every flow study is one body, one set of free-stream conditions and one mesh. "
                                      "Add a study per speed, angle or body variant; all of them live in the project.")
        self.study.currentIndexChanged.connect(self._study_changed)
        row.addWidget(self.study, 1)
        b_add = QPushButton(tr("Add"))
        b_add.clicked.connect(self._add)
        b_rm = QPushButton(tr("Remove"))
        b_rm.clicked.connect(self._remove)
        row.addWidget(b_add)
        row.addWidget(b_rm)
        lay.addLayout(row)
        f = QFormLayout()
        self.name = QLineEdit()
        self.name.editingFinished.connect(self._renamed)
        f.addRow(tr("Name"), self.name)
        brow = QHBoxLayout()
        self.body_lbl = QLabel("")
        self.body_lbl.setWordWrap(True)
        brow.addWidget(self.body_lbl, 1)
        b_body = tip(QPushButton(tr("Load body STEP...")),
                     "One closed solid of the outer skin the air sees, in millimetres, in the same coordinates as the "
                     "structural assembly (so the pressures find the assembly's faces). Remove fillets under 1 mm, "
                     "close holes the air does not pass through. For a half model cut the body on a global "
                     "coordinate plane (x, y or z = 0); the planar cut face is recognised as the symmetry plane.")
        b_body.clicked.connect(self._load_body)
        brow.addWidget(b_body)
        f.addRow(tr("Body"), brow)
        lay.addLayout(f)

        g = QGroupBox(tr("Free stream"))
        cf = QFormLayout(g)
        cf.addRow(flow_guide.link_row(ctx, [("speed", "Speed and compressibility"), ("angle", "Angle of attack and sideslip")]))
        self.speed = tip(_spin(0.1, 2000, 50.0, 1, 1, " m/s"), "Air speed relative to the body. Used while the Mach "
                                                              "number field is 0. From Mach 0.3 on (about 102 m/s at sea "
                                                              "level) the program calculates compressible flow by itself; "
                                                              "the line under the Mach field says which one applies.")
        cf.addRow(tr("Speed"), self.speed)
        self.mach = tip(_spin(0, 3, 0.0, 0.05, 3), "0 = take the speed. Otherwise the speed follows from Mach and "
                                                  "altitude. Below 0.3 the flow is calculated as incompressible, from "
                                                  "0.3 on as compressible (0.7 to 1.3 is transonic: an estimate only).")
        cf.addRow(tr("Mach"), self.mach)
        self.regime_lbl = QLabel("")
        self.regime_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.regime_lbl.setWordWrap(False)      # a wrapping label in a form row asks for three lines of height
        self.regime_lbl.linkActivated.connect(lambda key: flow_guide.open_guide(ctx, key))
        cf.addRow("", self.regime_lbl)
        self.alt = tip(_spin(-1000, 30000, 0.0, 100, 0, " m"), "ISA altitude: sets density, pressure, temperature "
                                                              "and viscosity of the air.")
        cf.addRow(tr("Altitude"), self.alt)
        self.dT = tip(_spin(-50, 50, 0.0, 1, 1, " K"), "Temperature offset from the standard day (hot day: +20).")
        cf.addRow(tr("ISA offset"), self.dT)
        self.aoa = tip(_spin(-30, 30, 0.0, 0.5, 2, " °"), "Angle of attack: the flow comes from below the flow axis "
                                                         "by this angle (positive = nose up).")
        cf.addRow(tr("Angle of attack"), self.aoa)
        self.beta = tip(_spin(-30, 30, 0.0, 0.5, 2, " °"), "Sideslip: the flow comes from the side. Not possible with "
                                                          "a half model.")
        cf.addRow(tr("Sideslip"), self.beta)
        self.flow_axis = tip(QComboBox(), "Body axis the undisturbed air travels along (+X: the air moves towards +X, "
                                          "so the nose points to -X). The domain's inlet and outlet sit on this axis.")
        self.flow_axis.addItems(list(AXES))
        cf.addRow(tr("Flow axis"), self.flow_axis)
        self.up_axis = tip(QComboBox(), "Body axis that defines lift (and the plane of the angle of attack).")
        self.up_axis.addItems(list(AXES))
        self.up_axis.setCurrentText("+Z")
        cf.addRow(tr("Up axis"), self.up_axis)
        lay.addWidget(g)

        g = QGroupBox(tr("Domain"))
        df = QFormLayout(g)
        df.addRow(flow_guide.link_row(ctx, [("domain", "Domain and half model")]))
        self.upstream = tip(_spin(2, 100, 10, 1, 0, " L"), "Distance from the body to the inlet, in body lengths. "
                                                          "10 is safe for subsonic flow.")
        self.downstream = tip(_spin(2, 100, 20, 1, 0, " L"), "Distance from the body to the outlet, in body lengths; "
                                                            "the wake must have room: 20.")
        self.lateral = tip(_spin(2, 100, 10, 1, 0, " L"), "Distance from the body to the side faces, in body lengths. "
                                                         "Too small a box inflates the drag (blockage).")
        self.symmetry = tip(QComboBox(), "auto: a planar body face lying on a global coordinate plane at the edge of "
                                         "the body becomes the symmetry plane (half model, half the cells, forces "
                                         "doubled). none: full model. x, y, z: insist on that plane.")
        self.symmetry.addItems(["auto", "none", "x", "y", "z"])
        df.addRow(tr("Upstream"), self.upstream)
        df.addRow(tr("Downstream"), self.downstream)
        df.addRow(tr("Lateral"), self.lateral)
        df.addRow(tr("Symmetry"), self.symmetry)
        lay.addWidget(g)

        g = QGroupBox(tr("Mesh and model"))
        mf = QFormLayout(g)
        mf.addRow(flow_guide.link_row(ctx, [("mesh", "Mesh"), ("model", "Inviscid or with friction"), ("yplus", "y+"),
                                            ("wallfn", "Wall functions"), ("run", "Iterations and convergence")]))
        self.fidelity = tip(QComboBox(), "coarse: wall cells 1/50 of the body length, 800 iterations: first look, "
                                         "±25 % on drag. medium: 1/100, 1500 iterations: ±10 %. fine: 1/200, 2500 "
                                         "iterations: mesh-independence check. The wall size is kept inside the "
                                         "wall-function band (y+ 30 to 300).")
        self.fidelity.addItems(list(PRESETS))
        self.fidelity.setCurrentText("medium")
        mf.addRow(tr("Fidelity"), self.fidelity)
        self.wall = tip(_spin(0, 1000, 0.0, 0.1, 2, " mm"), "Edge length of the tetrahedra on the body. 0 = from the "
                                                           "fidelity preset and the y+ band. SU2's first point off the "
                                                           "wall is the first interior node, about 1.2 edge lengths "
                                                           "out; the y+ map after the run tells the truth.")
        self.wall.setSpecialValueText("auto")
        mf.addRow(tr("Wall cell size"), self.wall)
        self.edge = tip(QSpinBox(), EDGE_TIP)
        self.edge.setRange(1, 4)
        self.edge.setSpecialValueText(tr("off"))
        self.edge.setPrefix("1 / ")
        mf.addRow(tr("Edge refinement"), self.edge)
        prow = QHBoxLayout()
        self.paint_factor = tip(QSpinBox(), PAINT_TIP)
        self.paint_factor.setRange(2, 8)
        self.paint_factor.setPrefix("1 / ")
        self.btn_paint = tip(QPushButton(tr("Paint faces")), PAINT_TIP)
        self.btn_paint.setCheckable(True)
        self.btn_paint.toggled.connect(self._toggle_paint)
        self.btn_unpaint = tip(QPushButton(tr("Clear")), "Take the paint off all faces of this study.")
        self.btn_unpaint.clicked.connect(self._clear_paint)
        prow.addWidget(self.paint_factor)
        prow.addWidget(self.btn_paint, 1)
        prow.addWidget(self.btn_unpaint)
        mf.addRow(tr("Painted faces"), prow)
        self.paint_lbl = QLabel("")
        self.paint_lbl.setWordWrap(True)
        mf.addRow("", self.paint_lbl)
        self._paint: dict | None = None            # while painting: study, the preview it runs on, {face: factor}
        ctx.view.cfd_face_clicked.connect(self._face_painted)
        self.turb = tip(QComboBox(), "SST: two-equation model, right for separated flow around blunt bodies. SA: "
                                     "one equation, attached flow on streamlined shapes. none: inviscid, air without "
                                     "friction and without separation: normal force, centre of pressure, control "
                                     "moments and pressure loads up to about 12°, in minutes instead of hours; its "
                                     "drag is not usable.")
        self.turb.addItems(["SST", "SA", "none"])
        mf.addRow(tr("Turbulence"), self.turb)
        self.wf = tip(QCheckBox(), "On: bridge the boundary layer with a log-law wall function (first node at "
                                   "y+ 30 to 300, plain tetrahedra; SU2's wall function gives far too little "
                                   "friction on these meshes). Off: resolve it with prism layers on the body "
                                   "(first node at y+ about 2, 20 to 30 layers): trustworthy friction, more cells. A "
                                   "new study starts with Off.")
        self.wf.setChecked(False)
        mf.addRow(tr("Wall functions"), self.wf)
        self.yplus = tip(_spin(0.2, 10.0, 2.0, 0.5, 2), "Resolved boundary layer (wall functions off): y+ of the first mesh "
                                                       "point off the wall. It sets the height of the first prism layer. "
                                                       "2 is the setting of the reference solves; 1 is finer, for a look "
                                                       "at the boundary layer itself. Above 3 the friction loses accuracy.")
        mf.addRow(tr("Target y+"), self.yplus)
        self.growth = tip(_spin(1.05, 1.6, 1.3, 0.05, 3), "Resolved boundary layer: each prism layer is this much thicker "
                                                         "than the one below it. 1.3 is the setting of the reference "
                                                         "solves; 1.2 is finer and costs more layers and cells.")
        mf.addRow(tr("Layer growth"), self.growth)
        self.iters = tip(QSpinBox(), "Iteration budget. 0 = the preset. The run stops earlier when the drag is flat.")
        self.iters.setRange(0, 100000)
        self.iters.setSpecialValueText("preset")
        mf.addRow(tr("Iterations"), self.iters)
        lay.addWidget(g)

        self.info = QLabel("")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self.notice = tip(QLabel(""), "What the program will do with this study and what to keep in mind, in plain words. "
                                      "Blue: how it is calculated. Grey: worth knowing. Amber: the result may mislead. "
                                      "'explain' opens the page of the flow guide.")
        self.notice.setTextFormat(Qt.TextFormat.RichText)
        self.notice.setWordWrap(True)
        self.notice.linkActivated.connect(lambda key: flow_guide.open_guide(ctx, key))
        lay.addWidget(self.notice)
        row = QHBoxLayout()
        b_prev = tip(QPushButton(tr("Preview domain")), "Surface mesh of the body and the domain box in the 3D view, "
                                                         "with the expected cell count and run time. Seconds.")
        b_prev.clicked.connect(self.preview)
        b_mesh = tip(QPushButton(tr("Generate fluid mesh")), "Tetrahedral mesh of the air around the body. The mesh "
                                                              "is cached next to the run and reused while body and "
                                                              "settings are unchanged.")
        b_mesh.clicked.connect(self.generate)
        row.addWidget(b_prev)
        row.addWidget(b_mesh)
        lay.addLayout(row)
        for w in (self.speed, self.mach, self.alt, self.dT, self.aoa, self.beta, self.upstream, self.downstream,
                  self.lateral, self.wall, self.yplus, self.growth):
            w.valueChanged.connect(self.apply)
        for w in (self.flow_axis, self.up_axis, self.symmetry, self.fidelity, self.turb):
            w.currentIndexChanged.connect(self.apply)
        self.wf.stateChanged.connect(self.apply)
        self.iters.valueChanged.connect(self.apply)
        self.edge.valueChanged.connect(self.apply)

    # ---------------------------------------------------------------- state
    def current(self) -> CFDStudy | None:
        return self.ctx.cfd_current

    def refresh(self):
        self._syncing = True
        self.study.clear()
        for s in self.ctx.cfd_studies:
            self.study.addItem(s.name, s.name)
        cur = self.ctx.cfd_current
        if cur is None and self.ctx.cfd_studies:
            cur = self.ctx.cfd_current = self.ctx.cfd_studies[0]
        if cur is not None:
            self.study.setCurrentIndex(max(0, self.study.findData(cur.name)))
        self._syncing = False
        self.sync()

    def sync(self):
        s = self.current()
        self._syncing = True
        try:
            enabled = s is not None
            for w in (self.name, self.speed, self.mach, self.alt, self.dT, self.aoa, self.beta, self.flow_axis,
                      self.up_axis, self.upstream, self.downstream, self.lateral, self.symmetry, self.fidelity,
                      self.wall, self.edge, self.turb, self.wf, self.iters, self.paint_factor, self.btn_paint,
                      self.btn_unpaint, self.yplus, self.growth):
                w.setEnabled(enabled)
            if self._paint is not None and self._paint["study"] is not s:
                self._end_paint(show_mesh=False)        # another study: the painting session is over
            if s is None:
                self.body_lbl.setText("")
                self.paint_lbl.setText("")
                self.info.setText(tr("Add a flow study."))
                self.notice.setText("")
                self.regime_lbl.setText("")
                return
            self._paint_label()
            c, d, n = s.conditions, s.domain, s.numerics
            self.name.setText(s.name)
            self.body_lbl.setText(Path(s.body_step).name if s.body_step else tr("no body loaded"))
            self.speed.setValue(c.speed)
            self.mach.setValue(c.mach)
            self.alt.setValue(c.altitude)
            self.dT.setValue(c.dT)
            self.aoa.setValue(c.aoa)
            self.beta.setValue(c.sideslip)
            self.flow_axis.setCurrentText(c.flow_axis)
            self.up_axis.setCurrentText(c.up_axis)
            self.upstream.setValue(d.upstream)
            self.downstream.setValue(d.downstream)
            self.lateral.setValue(d.lateral)
            self.symmetry.setCurrentText(d.symmetry)
            self.fidelity.setCurrentText(s.fidelity)
            self.wall.setValue(s.wall_size * 1e3)
            self.edge.setValue(max(1, min(4, int(s.edge_refine))))
            self.turb.setCurrentText(n.turbulence)
            self.wf.setChecked(n.wall_functions)
            self.iters.setValue(n.iterations)
            self.yplus.setValue(n.yplus)
            self.growth.setValue(n.bl_growth)
        finally:
            self._syncing = False
        self._update_info()

    def apply(self, *_):
        if self._syncing:
            return
        s = self.current()
        if s is None:
            return
        c, d, n = s.conditions, s.domain, s.numerics
        c.speed, c.mach, c.altitude, c.dT = self.speed.value(), self.mach.value(), self.alt.value(), self.dT.value()
        c.aoa, c.sideslip = self.aoa.value(), self.beta.value()
        c.flow_axis, c.up_axis = self.flow_axis.currentText(), self.up_axis.currentText()
        d.upstream, d.downstream, d.lateral = self.upstream.value(), self.downstream.value(), self.lateral.value()
        d.symmetry = self.symmetry.currentText()
        s.fidelity = self.fidelity.currentText()
        s.wall_size = self.wall.value() * 1e-3
        s.edge_refine = self.edge.value()
        n.turbulence, n.wall_functions, n.iterations = self.turb.currentText(), self.wf.isChecked(), self.iters.value()
        n.yplus, n.bl_growth = round(self.yplus.value(), 3), round(self.growth.value(), 3)
        self._update_info()

    def _update_info(self):
        s = self.current()
        if s is None:
            return
        # the layer settings belong to the resolved wall; wall functions need a turbulence model
        self.wf.setEnabled(s.numerics.turbulence != "none")
        for w in (self.yplus, self.growth):
            w.setEnabled(s.numerics.resolved_wall)
        c = s.conditions
        M, V = c.mach_number(), c.velocity()
        if M >= 0.3:
            self.regime_lbl.setText(f"<b><font color='#4a90e2'>Mach {M:.2f} ({V:.0f} m/s): {tr('calculated as compressible flow')}</font></b>"
                                    f" <a href='speed'>{tr('explain')}</a>")
        else:
            self.regime_lbl.setText(f"<font color='#8a8a8a'>Mach {M:.2f} ({V:.0f} m/s): {tr('calculated as incompressible flow')}</font>")
        self.notice.setText(flow_guide.advice_html(s, flow_guide.study_length(self.ctx, s)))
        try:
            s.conditions.frame()
        except ValueError:
            self.info.setText(tr("Flow axis and up axis must differ."))
            return
        plan = self.ctx.cfd_plans.get(s.name)
        fm = self.ctx.cfd_meshes.get(s.name)
        L = fm.ref_length if fm is not None else (plan.ref_length if plan is not None else None)
        text = s.summary(L)
        if plan is not None:
            text += "\n" + plan.summary()
        if fm is not None:
            text += "\n" + tr("Fluid mesh") + ": " + fm.summary()
        self.info.setText(text)

    # -------------------------------------------------------------- actions
    def _study_changed(self, *_):
        if self._syncing:
            return
        name = self.study.currentData()
        self.ctx.cfd_current = next((s for s in self.ctx.cfd_studies if s.name == name), None)
        self.sync()
        self.ctx.cfd_study_changed()

    def _add(self):
        n = len(self.ctx.cfd_studies) + 1
        names = {s.name for s in self.ctx.cfd_studies}
        name = f"flow {n}"
        while name in names:
            n += 1
            name = f"flow {n}"
        s = CFDStudy.new(name)                   # resolved wall, edge refinement 1/2: the reference settings
        if self.ctx.cfd_studies:                 # start from the current study's settings
            src = self.ctx.cfd_current or self.ctx.cfd_studies[-1]
            s = CFDStudy.from_dict(src.to_dict())
            s.name = name
        self.ctx.cfd_studies.append(s)
        self.ctx.cfd_current = s
        self.refresh()
        self.ctx.cfd_study_changed()

    def _remove(self):
        s = self.current()
        if s is None:
            return
        self.ctx.cfd_studies.remove(s)
        for d in (self.ctx.cfd_meshes, self.ctx.cfd_results, self.ctx.cfd_plans):
            d.pop(s.name, None)
        self.ctx.cfd_current = self.ctx.cfd_studies[0] if self.ctx.cfd_studies else None
        self.refresh()
        self.ctx.cfd_study_changed()

    def _renamed(self):
        s = self.current()
        new = self.name.text().strip()
        if s is None or not new or new == s.name:
            return
        if any(o.name == new for o in self.ctx.cfd_studies):
            self.ctx.warn(tr("A study with this name exists"))
            self.name.setText(s.name)
            return
        for d in (self.ctx.cfd_meshes, self.ctx.cfd_results, self.ctx.cfd_plans):
            if s.name in d:
                d[new] = d.pop(s.name)
        for lc in self.ctx.model.load_cases:
            for ld in lc.loads:
                if ld.kind == "cfd" and ld.cfd_study == s.name:
                    ld.cfd_study = new
        s.name = new
        self.refresh()
        self.ctx.cfd_study_changed()

    def _load_body(self):
        s = self.current()
        if s is None:
            self._add()
            s = self.current()
        start = self.ctx.settings.value("last_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, tr("Load body STEP..."), start, "STEP (*.step *.stp *.STEP *.STP)")
        if not path:
            return
        self.ctx.settings.setValue("last_dir", str(Path(path).parent))
        s.body_step = str(path)
        self.ctx.cfd_meshes.pop(s.name, None)
        self.ctx.cfd_plans.pop(s.name, None)
        self.sync()
        self.preview()

    def _ready(self) -> CFDStudy | None:
        s = self.current()
        if s is None:
            self.ctx.warn(tr("Add a flow study."))
            return None
        if not s.body_step or not Path(s.body_step).exists():
            self.ctx.warn(tr("Load the flow body first"))
            return None
        try:
            s.conditions.frame()
        except ValueError:
            self.ctx.warn(tr("Flow axis and up axis must differ."))
            return None
        if s.conditions.sideslip and s.domain.symmetry != "none":
            self.ctx.log("note: sideslip with symmetry = auto; a half model will be rejected by the mesher if found")
        return s

    def preview(self):
        if self._paint is not None or self.btn_paint.isChecked():
            self._end_paint(show_mesh=False)            # the preview takes the scene: painting is finished
        self._preview_then(None)

    def _preview_then(self, after):
        """Preview the domain, then call after(preview dict) (painting starts from a fresh preview)."""
        s = self._ready()
        if s is None:
            return False
        from .workers import cfd_preview_job
        self.ctx.start_worker(cfd_preview_job, s, self.ctx.cfd_workdir(s),
                              on_done=lambda r: self._preview_done(s, r, after),
                              title=tr("Meshing the body surface..."))
        return True

    # ------------------------------------------------------------- painting
    def _paint_label(self):
        s = self.current()
        if s is None:
            return
        by: dict[int, int] = {}
        for e in s.refine_faces:
            by[int(e.get("factor", 2))] = by.get(int(e.get("factor", 2)), 0) + 1
        if not by:
            self.paint_lbl.setText(tr("no faces painted"))
        else:
            self.paint_lbl.setText(f"{sum(by.values())} {tr('faces')}: "
                                   + ", ".join(f"{n} × 1/{f}" for f, n in sorted(by.items())))

    def _toggle_paint(self, on: bool):
        if on:
            self.btn_paint.setText(tr("Done painting"))
            s = self.current()
            if not self._preview_then(lambda prev: self._paint_start(s, prev)):
                self._end_paint(show_mesh=False)
        else:
            self._end_paint(show_mesh=True)

    def _paint_start(self, s: CFDStudy, prev: dict):
        """The fresh preview is in: show the body with its faces to click on."""
        if not self.btn_paint.isChecked() or self.current() is not s or "face" not in prev["body"].cell_data:
            return
        self._paint = dict(study=s, prev=prev, tags={int(t): int(f) for t, f in (prev.get("painted") or {}).items()},
                           changed=False)
        self._paint_colors()
        self.ctx.view.set_cfd_scene([dict(name="cfd_body", mesh=prev["body"], rgb="colors", show_edges=True,
                                          pick=True)], reset_camera=False)
        self.ctx.view.cfd_pick_mode = True
        self.ctx.status(tr("Click faces to paint them; click again to take the paint off"))

    def _paint_colors(self):
        st = self._paint
        body = st["prev"]["body"]
        faces = np.asarray(body.cell_data["face"])
        col = np.tile(np.asarray(PAINT_BASE, np.uint8), (body.n_cells, 1))
        for tag, fac in st["tags"].items():
            col[faces == tag] = _paint_color(fac)
        body.cell_data["colors"] = col
        self.ctx.view.plotter.render()

    def _face_painted(self, tag: int):
        st = self._paint
        if st is None:
            return
        fac = self.paint_factor.value()
        if st["tags"].get(tag) == fac:
            del st["tags"][tag]
        else:
            st["tags"][tag] = fac
        points = st["prev"]["face_points"]
        st["study"].refine_faces = [dict(point=[float(x) for x in points[t]], factor=int(f))
                                    for t, f in sorted(st["tags"].items()) if t in points]
        st["changed"] = True
        self._paint_colors()
        self._paint_label()
        self._update_info()

    def _end_paint(self, show_mesh: bool):
        st, self._paint = self._paint, None
        self.ctx.view.cfd_pick_mode = False
        self.btn_paint.blockSignals(True)
        self.btn_paint.setChecked(False)
        self.btn_paint.blockSignals(False)
        self.btn_paint.setText(tr("Paint faces"))
        if show_mesh and st is not None:
            self._keep_camera = True                    # stay where the user was looking
            self._preview_then(None)                    # the mesh the painted faces give

    def _clear_paint(self):
        s = self.current()
        if s is None or not s.refine_faces:
            return
        s.refine_faces = []
        if self._paint is not None:
            self._paint["tags"].clear()
            self._paint["changed"] = True
            self._paint_colors()
        self._paint_label()
        self._update_info()

    def _preview_done(self, s: CFDStudy, result, after=None):
        plan, prev = result
        self.ctx.cfd_plans[s.name] = plan
        fm = self.ctx.cfd_meshes.get(s.name)
        est = prev["estimate_cells"]
        work = prev.get("estimate_work", est)           # prisms count as three tetrahedra for time and memory
        from cfd.pipeline import estimate_seconds
        from cfd.su2_runner import physical_cores
        ranks = s.threads or physical_cores()
        secs = estimate_seconds(work, s.iterations(), ranks, self.ctx.cfd_rate())
        self._update_info()
        from cfd.domain import cell_limit, memory_gb
        text = self.info.text() + "\n" + tr("Expected") + f": ~{est:,} {tr('cells')}" \
            + (f" ({prev['estimate_prisms']:,} {tr('prisms')})" if prev.get("estimate_prisms") else "") \
            + f" (~{memory_gb(work):.0f} GB), " \
            f"{tr('solve')} ~{secs / 60:.0f} min {tr('on')} {ranks} {tr('cores')} ({s.iterations()} {tr('iterations')})"
        problems = list(plan.warnings)
        if work > cell_limit():
            problems.insert(0, tr("Too many cells for this machine") + f" ({tr('limit')} ~{cell_limit():,}): "
                            + tr("the fluid mesh will be refused."))
        self.info.setText(text)
        items = _box_items(prev["body"], prev["bounds"])
        if (s.edge_refine > 1 or s.refine_faces) and "cell_mm" in prev["body"].cell_data:
            # refinement on: the picture shows where the small cells went (colour) and the sharp edges found (red)
            sizes = np.asarray(prev["body"].cell_data["cell_mm"])
            items[0].update(scalars="cell_mm", cmap="viridis", title=tr("Surface cell size [mm]"),
                            clim=[float(sizes.min()), float(np.percentile(sizes, 98))])
            if prev.get("edges") is not None:
                items.append(dict(name="cfd_edges", mesh=prev["edges"], color="#e41a1c", line_width=4.0,
                                  lighting=False))
        keep, self._keep_camera = getattr(self, "_keep_camera", False), False
        self.ctx.view.set_cfd_scene(items, reset_camera=not keep, focus=_grown(prev["body"].bounds))
        self.ctx.status(tr("Done"))
        if problems:
            self.info.setText(text + "\n\n" + "\n".join("! " + p for p in problems))
            QMessageBox.warning(self, "SKY-CAE", "\n\n".join(problems))
        if after is not None:
            after(prev)

    def generate(self, on_done=None):
        if self._paint is not None or self.btn_paint.isChecked():
            self._end_paint(show_mesh=False)
        s = self._ready()
        if s is None:
            return
        from .workers import cfd_mesh_job
        self.ctx.start_worker(cfd_mesh_job, s, self.ctx.cfd_workdir(s),
                              on_done=lambda r: self._mesh_done(s, r, on_done), title=tr("Meshing the fluid..."))

    def _mesh_done(self, s: CFDStudy, result, on_done=None):
        fm, prev = result
        self.ctx.cfd_meshes[s.name] = fm
        self._update_info()
        body = fm.body_polydata()
        self.ctx.view.set_cfd_scene(_box_items(body, fm.domain_bounds()), focus=_grown(body.bounds))
        self.ctx.cfd_panels["flow_solve"].sync()
        self.ctx.status(tr("Done"))
        if on_done:
            on_done(fm)


# =================================================================== solve
class FlowSolvePanel(QWidget):
    ask_before_run = True         # the window 'How this study will be calculated' (tests switch it off)

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        lay = QVBoxLayout(self)
        f = QFormLayout()
        self.ranks = tip(QSpinBox(), "MPI processes for SU2. auto = the physical cores of the machine; hyper-threads "
                                     "add nothing.")
        self.ranks.setRange(0, 128)
        self.ranks.setSpecialValueText("auto")
        f.addRow(tr("Processes"), self.ranks)
        self.estimate = QLabel("")
        self.estimate.setWordWrap(True)
        f.addRow(tr("Estimate"), self.estimate)
        lay.addLayout(f)
        self.btn = tip(QPushButton(tr("Run flow study")), "Writes the SU2 mesh and configuration, runs SU2 on all "
                                                          "processes and evaluates the result. The residual and the "
                                                          "drag are plotted while it runs; Cancel in the progress "
                                                          "window stops the solver.")
        self.btn.clicked.connect(self.run)
        lay.addWidget(self.btn)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        self.fig = Figure(figsize=(5, 4), tight_layout=True)
        self.ax_res = self.fig.add_subplot(211)
        self.ax_cd = self.fig.add_subplot(212, sharex=self.ax_res)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(300)
        lay.addWidget(self.canvas, 1)
        self._reset_plot()
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(3000)
        self.log.setMaximumHeight(140)
        lay.addWidget(self.log)
        self._hist = {"it": [], "res": [], "cd": []}

    def _reset_plot(self):
        for ax in (self.ax_res, self.ax_cd):
            ax.clear()
            ax.grid(True, alpha=0.3)
        self.ax_res.set_ylabel("log10 residual")
        self.ax_cd.set_ylabel("Cd")
        self.ax_cd.set_xlabel("iteration")
        self.canvas.draw_idle()

    def sync(self):
        s = self.ctx.cfd_current
        if s is None:
            self.estimate.setText("")
            return
        self.ranks.setValue(s.threads)
        fm = self.ctx.cfd_meshes.get(s.name)
        plan = self.ctx.cfd_plans.get(s.name)
        from cfd.pipeline import estimate_seconds
        from cfd.su2_runner import physical_cores
        ranks = s.threads or physical_cores()
        if fm is not None:
            # prisms count as three tetrahedra for time and memory (nodes and edges)
            secs = estimate_seconds(fm.work_cells, s.iterations(), ranks, self.ctx.cfd_rate())
            self.estimate.setText(f"{fm.n_cells:,} {tr('cells')}, {s.iterations()} {tr('iterations')} on {ranks} "
                                  f"{tr('cores')}: ~{secs / 60:.0f} min, ~{fm.work_cells * 1.5e-6:.1f} GB")
        elif plan is not None:
            self.estimate.setText(tr("no fluid mesh yet (it is generated when you run)"))
        else:
            self.estimate.setText(tr("no fluid mesh yet (it is generated when you run)"))

    def run(self):
        setup = self.ctx.cfd_panels["flow_setup"]
        s = setup._ready()
        if s is None:
            return
        s.threads = self.ranks.value()
        if self.ask_before_run and not flow_guide.RunCheckDialog.confirm(self.ctx, s, flow_guide.study_length(self.ctx, s)):
            return
        fm = self.ctx.cfd_meshes.get(s.name)
        if fm is not None:
            from cfd.domain import cell_limit, memory_gb
            if fm.work_cells > cell_limit():
                self.ctx.warn(f"{fm.n_cells:,} {tr('cells')} ~{memory_gb(fm.work_cells):.0f} GB: "
                              + tr("too many for this machine, SU2 would crash. Mesh again with larger wall cells, "
                                   "the coarse preset, a half model, or a simpler body."))
                return
        if fm is None:
            setup.generate(on_done=lambda fm: self._start(s, fm))
        else:
            self._start(s, fm)

    def _start(self, s: CFDStudy, fm):
        from .workers import cfd_run_job
        self._reset_plot()
        self._hist = {"it": [], "res": [], "cd": []}
        self.log.clear()
        self.status.setText(tr("starting SU2..."))
        self.ctx.start_worker(cfd_run_job, s, fm, self.ctx.cfd_workdir(s), s.threads,
                              on_done=lambda r: self._done(s, r), on_log=self.log.appendPlainText,
                              on_progress=self._progress, title=tr("Solving flow..."), cancellable=True)

    def _progress(self, v: dict):
        s = self.ctx.cfd_current
        it = v.get("iterations", 0)
        total = s.iterations() if s else 0
        secs = v.get("seconds", 0.0)
        eta = secs / max(it, 1) * max(total - it, 0)
        cd = v.get("drag")
        self.status.setText(f"{tr('iteration')} {it} / {total}, {tr('residual down')} {v.get('residual_drop', 0):.1f} "
                            f"{tr('orders')}, Cd {cd if cd is None else f'{cd:.4f}'}, {v.get('status')}; "
                            f"{secs / 60:.0f} min, {tr('about')} {eta / 60:.0f} min {tr('to go')}")
        if self.ctx.busy is not None:
            self.ctx.busy.set_detail(self.status.text())

    def _done(self, s: CFDStudy, result):
        res, history = result
        self.ctx.cfd_results[s.name] = res
        s.result_dir = str(self.ctx.cfd_workdir(s))
        # throughput for the next estimate
        fm = self.ctx.cfd_meshes.get(s.name)
        if fm is not None and history.n and res.solve_seconds > 0:
            rate = fm.work_cells * history.n / res.solve_seconds / max(res.ranks, 1)
            self.ctx.settings.setValue("cfd_rate", float(rate))
        self._plot_history(history)
        self.status.setText(res.summary())
        self.ctx.status(tr("Done"))
        self.ctx.cfd_panels["flow_results"].refresh(select=s.name)
        self.ctx.cfd_toolbox.setCurrentWidget(self.ctx.cfd_panels["flow_results"])

    def _plot_history(self, h):
        self._reset_plot()
        if h is None or not h.n:
            return
        it = h.iteration if h.iteration is not None else np.arange(h.n)
        r = h.residual
        cd = h.col("CD")
        if r is not None:
            self.ax_res.plot(it, r, lw=1)
        if cd is not None:
            self.ax_cd.plot(it, cd, lw=1, color="#d62728")
            tail = cd[-min(200, len(cd)):]
            self.ax_cd.set_ylim(min(tail.min() * 0.9, tail.min() - 1e-3), max(tail.max() * 1.1, tail.max() + 1e-3))
        self.canvas.draw_idle()


# ================================================================= results
class FlowResultsPanel(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self._surfaces: dict[str, object] = {}
        lay = QVBoxLayout(self)
        f = QFormLayout()
        self.study = QComboBox()
        self.study.currentIndexChanged.connect(self.show)
        f.addRow(tr("Study"), self.study)
        self.scalar = tip(QComboBox(), "Cp: pressure coefficient, 1 at the stagnation point, negative where the air "
                                       "accelerates or separates. Pressure: gauge pressure in Pa (this is what the "
                                       "structure gets). y+: first-cell wall distance in wall units, 30 to 300 wanted "
                                       "with wall functions. Wall shear: viscous stress on the skin.")
        for key, label in FLOW_SCALARS:
            self.scalar.addItem(tr(label), key)
        self.scalar.currentIndexChanged.connect(self.show)
        f.addRow(tr("Scalar"), self.scalar)
        lay.addLayout(f)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)
        lay.addWidget(flow_guide.link_row(ctx, [("results", "Reading the results"), ("run", "Convergence"), ("yplus", "y+")]))
        self.checks = tip(QListWidget(), "Automatic checks of the run: iterative convergence, y+ band, stagnation "
                                         "pressure, force balance between the integrated surface pressure and the "
                                         "solver's own monitor. Green passed, amber needs a look.")
        self.checks.setMaximumHeight(190)
        self.checks.setWordWrap(True)
        lay.addWidget(self.checks)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels([tr("Quantity"), tr("Value")])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        tip(self.table, "Forces and moments on the whole body in the body's coordinates (half models doubled). Drag "
                        "along the flow, lift along the up axis, side force to the right looking downstream. "
                        "Coefficients on the projected frontal area unless a reference area was set. Centre of "
                        "pressure: the point on the body axis where the force across the axis (normal force, from "
                        "angle of attack and sideslip together) acts, measured from the nose; behind the centre of "
                        "gravity means statically stable. At zero incidence there is none.")
        lay.addWidget(self.table)
        # ---- 3D views of the air around the body (from the volume result)
        from cfd.flowviz import PLANE_SCALARS, DETAIL, VORTEX_STRENGTH, ARROW_SPACING
        g3 = QGroupBox(tr("3D flow"))
        gf = QFormLayout(g3)
        self.plane_scalar = tip(QComboBox(), "What the cut planes show: speed, pressure coefficient or vorticity "
                                             "(how fast the air spins; high in boundary layers, shear layers and "
                                             "vortex cores).")
        for key, label in PLANE_SCALARS:
            self.plane_scalar.addItem(tr(label), key)
        gf.addRow(tr("Plane scalar"), self.plane_scalar)
        self.detail = tip(QComboBox(), "normal: planes cut straight through the CFD mesh. fine: planes resampled on "
                                       "a 400 x 400 grid with isolines, denser and thinner streamlines, smoothed "
                                       "vortex surfaces. Smoother and more readable, not more accurate: the "
                                       "information is bounded by the CFD mesh (0.9 mm at the wall, centimetres in "
                                       "the wake). Fine takes a few seconds longer.")
        for d in DETAIL:
            self.detail.addItem(tr(d), d)
        self.detail.setCurrentIndex(1)
        gf.addRow(tr("Detail"), self.detail)
        self.station = tip(QSlider(Qt.Orientation.Horizontal),
                           "Where the cross plane (cut planes) and the swirl section cut the body: percent of the "
                           "body length behind the nose, 0 = nose, 100 = base. All 101 stations are computed when "
                           "you press Cut planes or Swirl (half a minute); sliding then updates the view at once.")
        self.station.setRange(0, 100)
        self.station.setValue(60)
        self.station.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.station.setTickInterval(10)
        self.station.valueChanged.connect(self._station_moved)
        self.station_label = QLabel("60 %")
        self.station_label.setMinimumWidth(44)
        row_st = QHBoxLayout()
        row_st.addWidget(self.station, 1)
        row_st.addWidget(self.station_label)
        gf.addRow(tr("Cross plane behind the nose"), row_st)
        from cfd.flowviz import LONG_STEPS
        self.long_sliders, self.long_labels = {}, {}
        for which, label, text in (
                (1, "Vertical plane, sideways",
                 "Moves the vertical cut plane (the plane of the flow and the up axis) sideways, away from the body "
                 "axis: for example through a fin at mid span, or beside the body. Middle = through the axis. The "
                 "label shows the distance from the axis in mm. Press Cut planes first; the plane then follows the "
                 "slider at once."),
                (2, "Horizontal plane, up / down",
                 "Moves the horizontal cut plane (the plane of the flow and the side axis) up or down, away from "
                 "the body axis. Middle = through the axis. The label shows the distance from the axis in mm. Press "
                 "Cut planes first; the plane then follows the slider at once.")):
            sl = tip(QSlider(Qt.Orientation.Horizontal), text)
            sl.setRange(-LONG_STEPS, LONG_STEPS)
            sl.setValue(0)
            sl.setTickPosition(QSlider.TickPosition.TicksBelow)
            sl.setTickInterval(LONG_STEPS // 4)
            sl.valueChanged.connect(lambda v, w=which: self._long_moved(w, v))
            lb = QLabel("0 mm")
            lb.setMinimumWidth(56)
            row_l = QHBoxLayout()
            row_l.addWidget(sl, 1)
            row_l.addWidget(lb)
            gf.addRow(tr(label), row_l)
            self.long_sliders[which], self.long_labels[which] = sl, lb
        self.arrow_size = tip(QSlider(Qt.Orientation.Horizontal),
                              "Length of the swirl arrows: x0.25 to x4 of the default, where the strongest arrow "
                              "spans about 12 % of the plane. Changes apply at once.")
        self.arrow_size.setRange(0, 100)
        self.arrow_size.setValue(50)
        self.arrow_size.valueChanged.connect(self._arrows_changed)
        self.arrow_label = QLabel("x1.0")
        self.arrow_label.setMinimumWidth(44)
        row_ar = QHBoxLayout()
        row_ar.addWidget(self.arrow_size, 1)
        row_ar.addWidget(self.arrow_label)
        gf.addRow(tr("Arrow size"), row_ar)
        self.arrow_spacing = tip(QComboBox(), "How many arrows across the swirl plane: coarse 24, normal 36, dense 56. "
                                              "Changing it recomputes the swirl stations.")
        for k in ARROW_SPACING:
            self.arrow_spacing.addItem(tr(k), k)
        self.arrow_spacing.setCurrentIndex(1)
        self.arrow_spacing.currentIndexChanged.connect(self._spacing_changed)
        gf.addRow(tr("Arrow spacing"), self.arrow_spacing)
        self.stream_density = tip(QSlider(Qt.Orientation.Horizontal),
                                  "How many streamlines: x0.5 to x2 of the default seed grid in each direction "
                                  "(a quarter to four times the lines; the default is 5 rings x 28 sectors on the "
                                  "disc ahead of the nose). Press Streamlines again to redraw with the new count.")
        self.stream_density.setRange(0, 100)
        self.stream_density.setValue(50)
        self.stream_density.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.stream_density.setTickInterval(25)
        self.stream_density.valueChanged.connect(self._stream_density_changed)
        self.stream_label = QLabel("x1.0")
        self.stream_label.setMinimumWidth(44)
        row_sd = QHBoxLayout()
        row_sd.addWidget(self.stream_density, 1)
        row_sd.addWidget(self.stream_label)
        gf.addRow(tr("Streamline count"), row_sd)
        self.strength = tip(QComboBox(), "Level of the Q criterion drawn as the vortex surface: weak also shows "
                                         "shear layers along edges, strong only the rolled-up vortex cores.")
        for k in VORTEX_STRENGTH:
            self.strength.addItem(tr(k), k)
        self.strength.setCurrentIndex(1)
        gf.addRow(tr("Vortex strength"), self.strength)
        row = QHBoxLayout()
        b_cut = tip(QPushButton(tr("Cut planes")), "The chosen scalar on three planes: the vertical plane "
                                                    "(flow and up axis), the horizontal plane (flow and side "
                                                    "axis) and a cross plane. Each plane has a slider above: the "
                                                    "cross plane moves along the body, the vertical plane sideways, "
                                                    "the horizontal plane up and down. Reads the volume result once "
                                                    "per study (seconds to a minute).")
        b_cut.clicked.connect(self.cut_planes)
        b_stream = tip(QPushButton(tr("Streamlines")), "Paths of the air, seeded on a disc ahead of the nose and on a "
                                                        "small disc behind the base (the wake), coloured by speed. "
                                                        "Straight lines mean the body hardly disturbs the flow; "
                                                        "spirals mean vortices.")
        b_stream.clicked.connect(self.streamlines)
        b_vort = tip(QPushButton(tr("Vortex cores")), "Surfaces where the air rotates faster than it is strained "
                                                       "(Q criterion), coloured by Cp. At zero incidence a slender "
                                                       "body shows only thin shear layers at edges; angle of attack "
                                                       "or sideslip produces rolled-up vortices along the lee side.")
        b_vort.clicked.connect(self.vortex_cores)
        b_swirl = tip(QPushButton(tr("Swirl")), "Cross section at the station set above with arrows of the in-plane "
                                                 "velocity over the in-plane speed: a vortex shows as a ring of "
                                                 "arrows around a core.")
        b_swirl.clicked.connect(self.swirl)
        b_body = tip(QPushButton(tr("Body only")), "Back to the contour on the body.")
        b_body.clicked.connect(self.show)
        for b in (b_cut, b_stream, b_vort, b_swirl, b_body):
            row.addWidget(b)
        gf.addRow(row)
        lay.addWidget(g3)
        self._volumes: dict[str, object] = {}
        self._mode: str | None = None            # "planes" | "swirl": what the station slider drives
        self._planes_cache: dict = {}            # key -> (long items, {station: cross items})
        self._long_cache: dict = {}              # (planes key, which, step) -> items of a moved long plane (newest last)
        self._swirl_cache: dict = {}             # key -> ({station: data}, vmax)
        self._scene_body = None
        self._first_show = True
        row = QHBoxLayout()
        b_load = tip(QPushButton(tr("Add as structural load case")),
                     "Creates a load case in the structural study whose only load is this study's surface pressure, "
                     "mapped onto every exterior face of the active parts when the case is solved. Add the "
                     "acceleration and other loads in Structure > Load cases; the scale factor is there too.")
        b_load.clicked.connect(self.add_load_case)
        row.addWidget(b_load)
        lay.addLayout(row)
        row = QHBoxLayout()
        b_rep = tip(QPushButton(tr("Create report (HTML + PDF)")), "Conditions, mesh, forces, checks, convergence "
                                                                    "plot and contour pictures of this study.")
        b_rep.clicked.connect(self.report)
        b_open = QPushButton(tr("Open run folder"))
        b_open.clicked.connect(self._open_folder)
        b_saved = tip(QPushButton(tr("Load saved results")), "Read the result of an earlier run of the selected study "
                                                             "from its run folder. When there is none, or it is "
                                                             "already shown, choose a folder: one run folder, or a "
                                                             "results folder with its inviscid / resolved / "
                                                             "wallfunction runs inside. Each run comes in as a study "
                                                             "of its own, with contours, cut planes and swirl. A "
                                                             "folder that holds only copies of the saved numbers "
                                                             "(study.json, summary.json) leads to the full result.")
        b_saved.clicked.connect(self.load_saved)
        row.addWidget(b_rep)
        row.addWidget(b_open)
        row.addWidget(b_saved)
        lay.addLayout(row)

    def refresh(self, select: str | None = None):
        self.study.blockSignals(True)
        self.study.clear()
        for name in self.ctx.cfd_results:
            self.study.addItem(name, name)
        self.study.blockSignals(False)
        if select and self.study.findData(select) >= 0:
            self.study.setCurrentIndex(self.study.findData(select))
        if self.study.count():
            self.show()
        else:
            self.summary.setText(tr("No flow results yet."))
            self.checks.clear()
            self.table.setRowCount(0)

    def current(self):
        name = self.study.currentData()
        return self.ctx.cfd_results.get(name) if name else None

    def _study_of(self, name: str) -> CFDStudy | None:
        return next((s for s in self.ctx.cfd_studies if s.name == name), None)

    def _surface(self, res):
        import pyvista as pv
        from cfd.results import SURFACE_FILE
        key = res.workdir
        pd = self._surfaces.get(key)
        if pd is None:
            p = Path(res.workdir) / SURFACE_FILE
            if not p.exists():
                raise FileNotFoundError(f"{p} missing")
            pd = pv.read(str(p))
            pd.cell_data["shear_mag"] = np.linalg.norm(np.asarray(pd.cell_data["shear"]), axis=1)
            self._surfaces[key] = pd
        return pd

    def show(self, *_):
        res = self.current()
        if res is None:
            return
        key = self.scalar.currentData()
        try:
            pd = self._surface(res)
        except Exception as e:  # noqa: BLE001
            self.ctx.log(f"flow surface: {e}")
            return
        clim = {"cp": [-1.5, 1.0], "yplus": [0, 300]}.get(key)
        label = dict(FLOW_SCALARS).get(key, key)
        items = _box_items(pd, None, body_scalars=dict(scalars=key, cmap="jet", clim=clim, title=tr(label)))
        if getattr(self.ctx, "study_mode", "cfd") == "cfd":
            self.ctx.view.set_cfd_scene(items, reset_camera=not self.ctx.view.cfd_actors)
        else:
            self.ctx.view.cfd_items = items          # drawn when the user switches to the flow study
        self._fill(res)

    def _cp_rows(self, res) -> list[tuple[str, str]]:
        """Normal force and centre of pressure for the results table (computed from the saved forces and moments,
        so it also works for results of earlier versions)."""
        from cfd.results import centre_of_pressure
        s = self._study_of(res.study)
        if s is None:
            return []
        try:
            cp = centre_of_pressure(s, res, self._surface(res))
        except Exception as e:  # noqa: BLE001
            self.ctx.log(f"centre of pressure: {e}")
            return []
        if cp is None:
            return [("Centre of pressure", tr("none: no force across the body axis"))]
        rows = [("Normal force (across the axis) [N]", f"{cp['normal']:.3f}")]
        if "from_nose" in cp:
            rows.append(("Centre of pressure behind the nose", f"{cp['from_nose'] * 1e3:.0f} mm = {cp['percent']:.1f} % "
                         + tr("of the length") + f" ({cp['length'] * 1e3:.0f} mm)"))
        return rows

    def _fill(self, res):
        self.summary.setText(res.summary())
        self.checks.clear()
        for ck in res.checks:
            it = QListWidgetItem(("OK  " if ck.ok else "CHECK  ") + ck.name + ": " + ck.text)
            it.setBackground(QColor("#d8f0dc" if ck.ok else "#fff0c2"))
            it.setForeground(QColor("#1a1a1a"))            # readable on the light background in the dark theme too
            self.checks.addItem(it)
        rows = [("Drag [N]", f"{res.drag:.3f}"), ("Lift [N]", f"{res.lift:.3f}"), ("Side force [N]", f"{res.side:.3f}"),
                ("Cd / Cl / Cs", f"{res.cd:.3f} / {res.cl:.3f} / {res.cs:.3f}"),
                ("Reference area [cm2]", f"{res.ref_area * 1e4:.1f}"),
                ("Force x, y, z [N]", ", ".join(f"{v:.3f}" for v in res.force)),
                ("of which pressure [N]", ", ".join(f"{v:.3f}" for v in res.force_pressure)),
                ("of which shear [N]", ", ".join(f"{v:.3f}" for v in res.force_shear)),
                ("Moment x, y, z [N m]", ", ".join(f"{v:.4f}" for v in res.moment)),
                *self._cp_rows(res),
                ("Dynamic pressure [Pa]", f"{res.q:.1f}"), ("Cp max / min", f"{res.cp_max:.2f} / {res.cp_min:.2f}"),
                ("y+ min / mean / max", f"{res.yplus_min:.0f} / {res.yplus_mean:.0f} / {res.yplus_max:.0f}"),
                ("Cells", f"{res.n_cells:,}"), ("Iterations", f"{res.convergence.get('iterations', 0)}"),
                ("Solve time [min]", f"{res.solve_seconds / 60:.1f} on {res.ranks} processes")]
        self.table.setRowCount(0)
        for k, v in rows:
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, _ro(tr(k)))
            self.table.setItem(r, 1, _ro(v))
        self.table.resizeRowsToContents()

    # ------------------------------------------------------------ 3D views
    def _flow_view(self, kind: str):
        """Compute one 3D view in a worker (the volume is read once per study and kept)."""
        res = self.current()
        if res is None:
            return
        s = self._study_of(res.study)
        if s is None:
            return
        from .workers import cfd_view_job
        opts = dict(scalar=self.plane_scalar.currentData(), station=float(self.station.value()),
                    fine=self.detail.currentData() == "fine", strength=self.strength.currentData(),
                    density=self._stream_scale())
        self.ctx.start_worker(cfd_view_job, kind, s, Path(res.workdir), self._volumes, opts,
                              on_done=lambda r: self._view_done(res, r),
                              title=tr("Reading the volume result..." if res.workdir not in self._volumes
                                       else "Computing the flow view..."))

    def _arrow_scale(self) -> float:
        return 0.25 * 16.0 ** (self.arrow_size.value() / 100.0)        # x0.25 .. x4, x1 in the middle

    def _stream_scale(self) -> float:
        return 0.5 * 4.0 ** (self.stream_density.value() / 100.0)      # x0.5 .. x2, x1 in the middle

    def _stream_density_changed(self, *_):
        self.stream_label.setText(f"x{self._stream_scale():.2g}")

    def _n_arrow(self) -> int:
        from cfd.flowviz import ARROW_SPACING
        return ARROW_SPACING.get(self.arrow_spacing.currentData(), 36)

    def _planes_key(self, res):
        return (res.workdir, self.plane_scalar.currentData(), self.detail.currentData() == "fine")

    def _swirl_key(self, res):
        return (res.workdir, self.detail.currentData() == "fine", self._n_arrow())

    def cut_planes(self):
        res = self.current()
        if res is not None and self._planes_key(res) in self._planes_cache:
            self._mode = "planes"
            self._show_station(reset=True)
            return
        self._flow_view("planes_all")

    def streamlines(self):
        self._mode = None
        self._flow_view("streamlines")

    def vortex_cores(self):
        self._mode = None
        self._flow_view("vortex")

    def swirl(self):
        res = self.current()
        if res is not None and self._swirl_key(res) in self._swirl_cache:
            self._mode = "swirl"
            self._show_station(reset=True)
            return
        self._flow_view("swirl_all")

    def _view_done(self, res, result):
        body, extra = result
        self._scene_body = body
        if isinstance(extra, tuple) and len(extra) == 2:
            if isinstance(extra[0], dict):                       # swirl_all: ({station: data}, vmax)
                self._swirl_cache = {self._swirl_key(res): (body, extra[0], float(extra[1]))}
                self._mode = "swirl"
            else:                                                # planes_all: (long items, {station: items})
                self._planes_cache = {self._planes_key(res): (body, list(extra[0]), extra[1])}
                self._long_cache.clear()
                self._mode = "planes"
                for w, sl in self.long_sliders.items():      # labels in mm now that the body size is known
                    self._long_label(w, sl.value())
            self._show_station(reset=True)
            self.ctx.status(tr("Done"))
            return
        if not extra:
            self.ctx.warn(tr("Nothing to show for this view (see the log)."))
            return
        self._set_scene(list(extra), reset=True)
        self.ctx.status(tr("Done"))

    def _set_scene(self, extra: list[dict], reset: bool):
        body = self._scene_body
        if body is None:
            return
        for it in extra:
            if it.get("title"):
                it["title"] = tr(it["title"])
        items = [dict(name="cfd_body", mesh=body, color="#bbbbbb", show_edges=False)] + extra
        self.ctx.view.set_cfd_scene(items, reset_camera=reset, focus=_grown(body.bounds, 0.2) if reset else None)

    def _show_station(self, reset: bool = False):
        """Draw the cached cross plane / swirl section at the slider's station (instant)."""
        res = self.current()
        if res is None or self._mode is None:
            return
        st = int(self.station.value())
        if self._mode == "planes":
            cached = self._planes_cache.get(self._planes_key(res))
            if cached is None:
                return
            self._scene_body, long_items, per_station = cached
            extra = self._long_items(res, long_items) + list(per_station.get(st, []))
        else:
            cached = self._swirl_cache.get(self._swirl_key(res))
            if cached is None:
                return
            self._scene_body, per_station, vmax = cached
            data = per_station.get(st)
            if data is None:
                return
            from cfd import flowviz
            fv = self._volumes.get(res.workdir)
            if fv is None:
                return
            extra = flowviz.swirl_items(fv, data, self._arrow_scale(), vmax)
        self._set_scene(extra, reset=reset)

    def _long_items(self, res, at_axis: list[dict]) -> list[dict]:
        """The two long planes at the positions of their sliders. Through the axis they come from the cache of
        Cut planes; moved planes are cut from the volume when first needed (under 0.1 s) and the last ones kept."""
        from cfd import flowviz
        fv = self._volumes.get(res.workdir)
        key = self._planes_key(res)
        out = []
        for which, name in ((1, "cfd_cut1"), (2, "cfd_cut2")):
            step = int(self.long_sliders[which].value())
            base = [it for it in at_axis if it["name"].startswith(name)]
            if step == 0 or fv is None or not self.ctx.worker_idle:
                out += base
                continue
            ck = (key, which, step)
            items = self._long_cache.pop(ck, None)
            if items is None:
                try:
                    items = flowviz.long_plane(fv, which, step / flowviz.LONG_STEPS * flowviz.long_reach(fv, which),
                                               key[1], key[2], log=self.ctx.log)
                except Exception as e:  # noqa: BLE001
                    self.ctx.log(f"cut plane: {e}")
                    items = base
            self._long_cache[ck] = items
            while len(self._long_cache) > 16:
                self._long_cache.pop(next(iter(self._long_cache)))
            out += items
        return out

    def _long_label(self, which: int, value: int):
        from cfd import flowviz
        res = self.current()
        fv = self._volumes.get(res.workdir) if res is not None else None
        if fv is not None:
            mm = 1e3 * value / flowviz.LONG_STEPS * flowviz.long_reach(fv, which)
            self.long_labels[which].setText(f"{mm:+.0f} mm" if value else "0 mm")
        else:
            self.long_labels[which].setText(f"{int(round(100 * value / flowviz.LONG_STEPS)):+d} %" if value else "0 mm")

    def _long_moved(self, which: int, value: int):
        self._long_label(which, value)
        if self._mode == "planes":
            self._show_station(reset=False)

    def _station_moved(self, value: int):
        self.station_label.setText(f"{int(value)} %")
        if self._mode:
            self._show_station(reset=False)

    def _arrows_changed(self, *_):
        self.arrow_label.setText(f"x{self._arrow_scale():.2g}")
        if self._mode == "swirl":
            self._show_station(reset=False)

    def _spacing_changed(self, *_):
        if self._mode == "swirl":
            self.swirl()                                        # other arrow grid: resample the stations

    def add_load_case(self):
        res = self.current()
        if res is None:
            return
        from ..model import LoadCase, Load
        name = f"aero {res.study}"
        base = f"aero {res.study}"
        k = 2
        while any(lc.name == name for lc in self.ctx.model.load_cases):
            name = f"{base} {k}"
            k += 1
        down = list(self.ctx.model.load_cases[0].down_direction) if self.ctx.model.load_cases else [0.0, 0.0, -1.0]
        lc = LoadCase(name, [0.0, 0.0, -1.0], 0.0, False, down, 1)
        lc.loads = [Load(f"aero {res.study}", kind="cfd", cfd_study=res.study, cfd_scale=1.0)]
        self.ctx.model.load_cases.append(lc)
        self.ctx.sync_cfd_to_model()
        self.ctx.panels["loads"].refresh()
        QMessageBox.information(self, "SKY-CAE", tr("Load case added") + f": '{name}'. " +
                                tr("Add the acceleration and other loads under Structure > Load cases, then solve."))

    def report(self):
        res = self.current()
        if res is None:
            return
        s = self._study_of(res.study)
        if s is None:
            return
        from cfd.report import build
        from ..report import to_pdf
        fm = self.ctx.cfd_meshes.get(s.name)
        try:
            html = self.ctx.run_blocking(tr("Writing report..."), build, s, fm, res, Path(res.workdir), log=self.ctx.log)
        except Exception as e:  # noqa: BLE001
            self.ctx.log(f"report failed: {e}")
            self.ctx.warn(f"Report failed: {e}")
            return
        try:
            to_pdf(html)
        except Exception as e:  # noqa: BLE001
            self.ctx.log(f"PDF export failed: {e}")
        self.ctx.status(tr("Report written"))
        self.ctx.log(str(html))
        if "--batch" not in sys.argv:
            try:
                os.startfile(str(html))
            except Exception:
                pass

    def _open_folder(self):
        res = self.current()
        d = Path(res.workdir) if res else (self.ctx.cfd_workdir(self.ctx.cfd_current) if self.ctx.cfd_current else None)
        if d and d.exists():
            os.startfile(str(d))

    def load_saved(self, *_, folder=None):
        """Show saved results. The selected study's own run folder is read when it holds a result that is not shown
        yet; otherwise the user picks a folder: one run folder, or a results folder with one run per flow model
        inside (inviscid, resolved, wallfunction). Runs from other projects or from the batch runner come in as
        studies of their own."""
        from cfd.pipeline import result_folders
        from cfd.results import SUMMARY_FILE
        s = self.ctx.cfd_current
        if folder is None and s is not None:
            own = Path(s.result_dir) if s.result_dir and Path(s.result_dir).exists() else self.ctx.cfd_workdir(s)
            shown = self.ctx.cfd_results.get(s.name)
            if (own / SUMMARY_FILE).exists() and (shown is None or Path(shown.workdir) != own):
                folder = own
        if folder is None:
            start = str(self.ctx.settings.value("cfd_results_dir", "") or "")
            if not start or not Path(start).exists():
                start = str(Path(s.body_step).parent) if s is not None and s.body_step else ""
            folder = QFileDialog.getExistingDirectory(self, tr("Folder with saved flow results"), start)
            if not folder:
                return
            self.ctx.settings.setValue("cfd_results_dir", str(Path(folder).parent))
        folder = Path(folder)
        before = list(self.ctx.cfd_studies)
        last = None
        for d in result_folders(folder):
            try:
                last = self._adopt(d) or last
            except Exception as e:  # noqa: BLE001
                self.ctx.log(f"saved flow result in {d} unreadable ({e})")
        if last is None:
            self.ctx.warn(tr("No saved flow result in") + f" {folder}")
            return
        # the empty study the app made on entering the flow mode is in the way once results are loaded
        if len(before) == 1 and not before[0].body_step and before[0].name not in self.ctx.cfd_results \
                and before[0] in self.ctx.cfd_studies:
            self.ctx.cfd_studies.remove(before[0])
        self.ctx.cfd_current = last
        self.ctx.cfd_panels["flow_setup"].refresh()
        self.ctx.cfd_study_changed()
        self.refresh(select=last.name)

    def _adopt(self, d: Path) -> CFDStudy | None:
        """Read the result in run folder `d` and make its study part of the project. Returns the study."""
        from cfd.pipeline import load_results, load_saved_study
        from cfd.results import SURFACE_FILE
        if not (d / SURFACE_FILE).exists():
            # a folder with only the saved numbers (a copy of the json files): the study in it says where the run is
            st0 = load_saved_study(d)
            real = Path(st0.result_dir) if st0 is not None and st0.result_dir else None
            if real is not None and real != d and (real / SURFACE_FILE).exists():
                self.ctx.log(f"{d.name}: only the saved numbers are here, reading the full result from {real}")
                d = real
            else:
                self.ctx.log(f"{d}: no surface result ({SURFACE_FILE}) here, only numbers; choose the full results folder")
                return None
        res = load_results(d)
        if res is None:
            return None
        existing = self._study_of(res.study)
        own = existing is not None and (
            (existing.result_dir and Path(existing.result_dir) == d) or self.ctx.cfd_workdir(existing) == d)
        st = load_saved_study(d)
        if st is None:
            if own:
                st = existing
            else:
                st = CFDStudy(name=res.study)
                st.conditions.speed = float(res.velocity)
                self.ctx.log(f"{d}: no study.json next to the result (run of an older version). Flow and up axis "
                             f"are the defaults; set them under Flow set-up if the cut planes look wrong.")
        st.name = res.study                       # the results panel finds the study by the name stored in the result
        st.result_dir = str(d)
        if existing is not None and existing is not st:
            if own or (not existing.body_step and existing.name not in self.ctx.cfd_results):
                self.ctx.cfd_studies[self.ctx.cfd_studies.index(existing)] = st       # the same run, read again
            else:                                                                   # another study of that name
                k = 2
                while self._study_of(f"{res.study} ({k})") is not None:
                    k += 1
                st.name = res.study = f"{res.study} ({k})"
                self.ctx.cfd_studies.append(st)
        elif existing is None:
            self.ctx.cfd_studies.append(st)
        res.workdir = str(d)
        for cache in (self.ctx.cfd_meshes, self.ctx.cfd_plans):
            cache.pop(st.name, None)
        for cache in (self._surfaces, self._volumes):
            cache.pop(str(d), None)
        self.ctx.cfd_results[st.name] = res
        self.ctx.log(f"saved flow result loaded from {d}: {res.summary()}")
        return st
