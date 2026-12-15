"""Side panels. Each panel takes `ctx` (the main window) for shared state:
ctx.geom, ctx.mesh, ctx.model, ctx.lib, ctx.results, ctx.view, ctx.log(), ctx.start_worker()."""
from __future__ import annotations

import datetime as dt
import os
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QComboBox, QDoubleSpinBox, QSpinBox, QCheckBox,
                               QListWidget, QLineEdit, QGroupBox, QHeaderView, QAbstractItemView, QDialog,
                               QDialogButtonBox, QPlainTextEdit)

from ..model import (PartSetup, Constraint, PointMass, LoadCase, Load, Fastener, LEVEL_SHORT, LEVEL_EXPLANATION,
                     CONSTRAINT_KINDS)
from ..materials import Material
from ..fasteners import PRESETS, PRESET_BY_NAME, KINDS
from ..postprocess import STATUS_OK, STATUS_TEST, STATUS_FAIL
from ..units import G0
from .i18n import tr
from .panels_text import TIP_CONSTRAINT_KIND, TIP_CONSTRAINT_FRICTION, TIP_CONSTRAINT_DOF

LOAD_KINDS = ("force", "mass", "pressure", "cfd")
STATUS_LABEL ={STATUS_OK: "OK", STATUS_TEST: "TEST", STATUS_FAIL: "FAIL"}
STATUS_COLOR = {STATUS_OK: "#2e8b57", STATUS_TEST: "#e6a700", STATUS_FAIL: "#c62828"}


def tip(widget, text: str):
    """Attach an explainer tooltip (shown after the delay set in main.py)."""
    widget.setToolTip(tr(text))
    return widget


def _spin(lo, hi, val, step=None, dec=3, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setValue(val)
    if step:
        s.setSingleStep(step)
    if suffix:
        s.setSuffix(suffix)
    return s


def _vec_widget(vec, dec=2, width=70):
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    spins = []
    for v in vec:
        s = _spin(-1e9, 1e9, float(v), dec=dec)
        s.setFixedWidth(width)
        h.addWidget(s)
        spins.append(s)
    w.spins = spins
    w.value = lambda: [s.value() for s in spins]

    def set_value(vals):
        for s, v in zip(spins, vals):
            s.blockSignals(True)
            s.setValue(float(v))
            s.blockSignals(False)
    w.set_value = set_value
    return w


def _ro(text: str) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return it


# ====================================================================== parts
class PartsPanel(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        lay = QVBoxLayout(self)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["👁", tr("Part"), tr("Material"), tr("Target SF"),
                                              tr("Mesh size [mm]"), tr("Include")])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._on_select)
        tip(self.table, "One row per solid in the STEP. Eye: show/hide in the 3D view. Double-click the name to rename. "
                        "Material: from the library (all values SI). Target SF: required safety factor; below it the part "
                        "is FAIL. Mesh size: per-part override of the global size. Include: untick to leave the part out "
                        "of the analysis entirely.")
        lay.addWidget(self.table)
        row = QHBoxLayout()
        b1 = tip(QPushButton(tr("Material library...")), "View, edit and add materials. Changes are saved to the library "
                                                          "file and are available in every project.")
        b1.clicked.connect(self._open_library)
        b2 = tip(QPushButton("Guess materials from names"), "Match CAD part names against library names, e.g. a part "
                                                            "called 'bracket 6061' gets Aluminium 6061-T6.")
        b2.clicked.connect(self._guess)
        row.addWidget(b1)
        row.addWidget(b2)
        lay.addLayout(row)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self._rename_connected = False

    def refresh(self):
        ctx = self.ctx
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        if ctx.geom is None:
            self.table.blockSignals(False)
            return
        names = ctx.lib.names()
        for part in ctx.geom.parts:
            ps = ctx.model.part(part.tag)
            if ps is None:
                ps = PartSetup(part.tag, names[0], part.name)
                ctx.model.parts.append(ps)
            if not ps.name:
                ps.name = part.name
            r = self.table.rowCount()
            self.table.insertRow(r)
            vis = QCheckBox()
            vis.setChecked(part.tag not in ctx.view.hidden_parts)
            vis.stateChanged.connect(lambda st, t=part.tag: ctx.view.set_part_visible(t, bool(st)))
            self.table.setCellWidget(r, 0, vis)
            it = QTableWidgetItem(ps.name)
            it.setToolTip(f"P{part.tag}, {part.volume*1e9:.0f} mm³, {len(part.faces)} faces")
            it.setData(Qt.ItemDataRole.UserRole, part.tag)
            self.table.setItem(r, 1, it)
            cb = QComboBox()
            for cat in ctx.lib.categories():
                for n in ctx.lib.names(cat):
                    cb.addItem(n)
            cb.setCurrentText(ps.material)
            cb.currentTextChanged.connect(lambda txt, p=ps: setattr(p, "material", txt))
            self.table.setCellWidget(r, 2, cb)
            sf = _spin(0.5, 20, ps.target_sf, 0.1, 2)
            sf.valueChanged.connect(lambda v, p=ps: setattr(p, "target_sf", v))
            self.table.setCellWidget(r, 3, sf)
            ms = _spin(0, 1000, (ps.mesh_size or 0) * 1e3, 0.5, 2)
            ms.setSpecialValueText("global")
            ms.valueChanged.connect(lambda v, p=ps: setattr(p, "mesh_size", v * 1e-3 if v > 0 else None))
            self.table.setCellWidget(r, 4, ms)
            inc = QCheckBox()
            inc.setChecked(ps.include)
            inc.stateChanged.connect(lambda st, p=ps: setattr(p, "include", bool(st)))
            self.table.setCellWidget(r, 5, inc)
        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.info.setText(f"{len(ctx.geom.parts)} parts, {len(ctx.geom.faces)} faces")
        if not self._rename_connected:
            self.table.itemChanged.connect(self._renamed)
            self._rename_connected = True

    def _renamed(self, item):
        if item.column() != 1 or self.ctx.geom is None:
            return
        tag = item.data(Qt.ItemDataRole.UserRole)
        ps = self.ctx.model.part(tag)
        if ps and item.text().strip():
            ps.name = item.text().strip()
            self.ctx.geom.part_by_tag[tag].name = ps.name

    def _on_select(self):
        rows = {i.row() for i in self.table.selectedItems()}
        faces = []
        for r in rows:
            tag = self.table.item(r, 1).data(Qt.ItemDataRole.UserRole)
            faces += [f.tag for f in self.ctx.geom.part_by_tag[tag].faces]
        self.ctx.view.set_selected(self.ctx.current_pick_faces(), highlighted=faces)

    def _guess(self):
        for r in range(self.table.rowCount()):
            tag = self.table.item(r, 1).data(Qt.ItemDataRole.UserRole)
            m = self.ctx.lib.guess(self.ctx.geom.part_by_tag[tag].name)
            if m:
                self.table.cellWidget(r, 2).setCurrentText(m.name)

    def _open_library(self):
        MaterialDialog(self.ctx, self).exec()
        self.refresh()


class MaterialDialog(QDialog):
    FIELDS = [("name", "Name", str), ("category", "Category", str), ("E", "E [MPa]", 1e6), ("nu", "nu", 1.0),
              ("rho", "rho [kg/m³]", 1.0), ("failure", "ductile/brittle", str), ("yield_", "Yield [MPa]", 1e6),
              ("ultimate", "Ultimate [MPa]", 1e6), ("strength_in_layer", "In-layer [MPa]", 1e6),
              ("strength_cross_layer", "Cross-layer [MPa]", 1e6), ("anisotropy", "isotropic/layered/fibre", str),
              ("notes", "Notes", str)]

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle(tr("Material library..."))
        self.resize(1100, 600)
        lay = QVBoxLayout(self)
        self.table = QTableWidget(0, len(self.FIELDS))
        self.table.setHorizontalHeaderLabels([f[1] for f in self.FIELDS])
        tip(self.table, "Edit cells directly. E in MPa, strengths in MPa, density in kg/m³. 'ductile' compares von Mises "
                        "with yield; 'brittle' compares max principal stress with the ultimate strength. In-layer / "
                        "cross-layer are the strong and weak direction strengths of printed, fibre or wood materials.")
        lay.addWidget(self.table)
        row = QHBoxLayout()
        b_add = QPushButton(tr("Add material"))
        b_add.clicked.connect(self._add)
        b_save = QPushButton(tr("Save library"))
        b_save.clicked.connect(self._save)
        row.addWidget(b_add)
        row.addWidget(b_save)
        row.addStretch()
        lay.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._fill()

    def _fill(self):
        self.table.setRowCount(0)
        for m in self.ctx.lib.materials.values():
            self._add_row(m)
        self.table.resizeColumnsToContents()

    def _add_row(self, m: Material):
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c, (key, _, kind) in enumerate(self.FIELDS):
            v = getattr(m, key)
            txt = (v or "") if kind is str else ("" if v is None else f"{v / kind:g}")
            self.table.setItem(r, c, QTableWidgetItem(txt))

    def _add(self):
        self._add_row(Material(name="New material", category="plastic", E=2e9, nu=0.35, rho=1100, failure="brittle",
                               ultimate=40e6))

    def _save(self):
        mats = {}
        for r in range(self.table.rowCount()):
            d = {}
            for c, (key, _, kind) in enumerate(self.FIELDS):
                it = self.table.item(r, c)
                txt = it.text().strip() if it else ""
                d[key] = txt if kind is str else (float(txt.replace(",", ".")) * kind if txt else None)
            if not d["name"]:
                continue
            d["yield"] = d.pop("yield_")
            mats[d["name"]] = Material.from_dict(d)
        self.ctx.lib.materials = mats
        self.ctx.lib.save()
        self.ctx.log(f"material library saved ({len(mats)} materials)")


# ======================================================================= mesh
class MeshPanel(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        f = QFormLayout(self)
        self.smax = tip(_spin(0.05, 1000, ctx.model.mesh_size_max * 1e3, 0.5, 2),
                        "Largest element edge anywhere. Halving it roughly multiplies element count by 8. "
                        "Use per-part sizes in the Parts table for thin or highly stressed parts instead of refining everything.")
        self.smin = tip(_spin(0.01, 1000, ctx.model.mesh_size_min * 1e3, 0.1, 2),
                        "Smallest element edge allowed; stops curvature refinement from going too fine on tiny fillets.")
        self.curv = tip(QSpinBox(), "How many elements around a full circle of curvature. 16 is a good default; "
                                     "lower for speed, higher for accurate stresses at holes and fillets.")
        self.curv.setRange(0, 64)
        self.curv.setValue(ctx.model.curvature_nodes)
        f.addRow(tr("Max element size [mm]"), self.smax)
        f.addRow(tr("Min element size [mm]"), self.smin)
        f.addRow(tr("Nodes per curvature circle"), self.curv)
        self.btn = tip(QPushButton(tr("Generate mesh")),
                       "Quadratic tetrahedral mesh of every included part. Interfaces, constraints and loads are "
                       "defined on the CAD faces, so remeshing does not lose them. Results are cleared.")
        self.btn.clicked.connect(self.generate)
        f.addRow(self.btn)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        f.addRow(self.info)

    def sync(self):
        self.smax.setValue(self.ctx.model.mesh_size_max * 1e3)
        self.smin.setValue(self.ctx.model.mesh_size_min * 1e3)
        self.curv.setValue(self.ctx.model.curvature_nodes)

    def generate(self):
        ctx = self.ctx
        if ctx.geom is None:
            ctx.warn(tr("No geometry loaded"))
            return
        ctx.model.mesh_size_max = self.smax.value() * 1e-3
        ctx.model.mesh_size_min = self.smin.value() * 1e-3
        ctx.model.curvature_nodes = self.curv.value()
        from .workers import mesh_job
        ctx.start_worker(mesh_job, ctx.model, ctx.geom, on_done=self._done, title=tr("Meshing..."))

    def _done(self, mesh):
        self.ctx.set_mesh(mesh)
        self.info.setText(mesh.summary())
        self.ctx.status(tr("Done"))


# ================================================================= interfaces
class InterfacesPanel(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel(tr("Free gap [mm]")))
        self.gap = tip(_spin(0.001, 100, ctx.model.free_gap * 1e3, 0.05, 3),
                       "Faces of different parts closer than this (or intersecting) are treated as touching. "
                       "Set it to your printing tolerance: a 0.1 mm CAD clearance is often a press fit after printing.")
        top.addWidget(self.gap)
        self.btn = tip(QPushButton(tr("Detect interfaces")),
                       "Scan all part pairs for touching, nearly touching or intersecting faces. Existing "
                       "classifications are kept; new pairs default to bonded.")
        self.btn.clicked.connect(self.detect)
        top.addWidget(self.btn)
        lay.addLayout(top)
        note = tip(QLabel(tr("Interfaces are detected on the geometry; mesh is independent.") + " " +
                          tr("In a linear static analysis (type 1) every interface is tied; a contact interface only "
                             "behaves as frictional contact in a nonlinear analysis (type 2).")), LEVEL_EXPLANATION)
        note.setWordWrap(True)
        lay.addWidget(note)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels([tr("Interface"), tr("Type"), tr("Gap [mm]"), tr("Overlap"), tr("Friction")])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._on_select)
        tip(self.table, "bonded: the faces are tied rigidly (fast, cannot open). contact: the faces can separate and "
                        "slide with Coulomb friction, but only in a load case of type 2 'Nonlinear static, frictional "
                        "contact'; in type 1 'Linear static, tied interfaces' they are tied like bonded ones. ignore: no "
                        "connection; use this where a fastener carries the joint instead. Gap: negative = interference. "
                        "Overlap: share of the smaller face that actually faces the other part. Select a row to "
                        "highlight both faces in the 3D view.")
        lay.addWidget(self.table)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("Set selected to")))
        for kind in ("bonded", "contact", "ignore"):
            b = QPushButton(tr(kind))
            b.clicked.connect(lambda _, k=kind: self._set_selected(k))
            row.addWidget(b)
        b_all = QPushButton(tr("All bonded"))
        b_all.clicked.connect(lambda: self._set_all("bonded"))
        row.addWidget(b_all)
        lay.addLayout(row)

    def detect(self):
        ctx = self.ctx
        if ctx.geom is None:
            ctx.warn(tr("No geometry loaded"))
            return
        ctx.model.free_gap = self.gap.value() * 1e-3
        from ..interfaces import DetectSettings
        from .workers import detect_job
        ctx.start_worker(detect_job, ctx.geom, DetectSettings(free_gap=ctx.model.free_gap), on_done=self._done,
                         title=tr("Detecting interfaces..."))

    def _done(self, found):
        from ..interfaces import merge
        self.ctx.model.interfaces = merge(self.ctx.model.interfaces, found)
        self.refresh()
        self.ctx.status(f"{len(found)} interfaces")

    def refresh(self):
        self.gap.setValue(self.ctx.model.free_gap * 1e3)
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for itf in self.ctx.model.interfaces:
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, _ro(itf.name or f"F{itf.face_a} - F{itf.face_b}"))
            cb = QComboBox()
            for k in ("bonded", "contact", "ignore"):
                cb.addItem(tr(k), k)
            cb.setCurrentIndex(["bonded", "contact", "ignore"].index(itf.kind))
            cb.currentIndexChanged.connect(lambda i, o=itf, c=cb: setattr(o, "kind", c.itemData(i)))
            self.table.setCellWidget(r, 1, cb)
            self.table.setItem(r, 2, _ro(f"{itf.gap*1e3:+.3f}" + ("  " + tr("Interference") if itf.gap < -1e-7 else "")))
            self.table.setItem(r, 3, _ro(f"{itf.overlap*100:.0f} %"))
            fr = _spin(0, 2, itf.friction, 0.05, 2)
            fr.valueChanged.connect(lambda v, o=itf: setattr(o, "friction", v))
            self.table.setCellWidget(r, 4, fr)
        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)

    def _rows(self):
        return sorted({i.row() for i in self.table.selectedItems()})

    def _on_select(self):
        faces = []
        for r in self._rows():
            itf = self.ctx.model.interfaces[r]
            faces += [itf.face_a, itf.face_b]
        self.ctx.view.set_selected(self.ctx.current_pick_faces(), highlighted=faces)

    def _set_selected(self, kind):
        for r in self._rows():
            self.table.cellWidget(r, 1).setCurrentIndex(["bonded", "contact", "ignore"].index(kind))

    def _set_all(self, kind):
        for r in range(self.table.rowCount()):
            self.table.cellWidget(r, 1).setCurrentIndex(["bonded", "contact", "ignore"].index(kind))


# ============================================================ face-pick base
class FacePickPanel(QWidget):
    """Common machinery: a current item whose faces are edited by clicking in the 3D view."""

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.current = None
        self.picking = False
        self.btn_pick: QPushButton | None = None
        self.lbl_faces: QLabel | None = None

    def toggle_pick(self, on: bool):
        self.picking = on
        self.ctx.view.set_pick_mode(on)
        self.ctx.active_picker = self if on else None
        if self.btn_pick:
            self.btn_pick.setText(tr("Done picking") if on else tr("Pick faces"))
        self.ctx.status("Click faces in the 3D view to add/remove them. Hide parts in the Parts table to reach "
                        "inner faces." if on else tr("Ready"))
        self.show_faces()

    def picked_faces(self) -> list[int]:
        return list(self.current.face_tags) if self.current else []

    def apply_pick(self, ftag: int, ptag: int):
        faces = self.current.face_tags
        if ftag in faces:
            faces.remove(ftag)
        else:
            faces.append(ftag)

    def on_face(self, ftag: int, ptag: int):
        if self.current is None:
            return
        self.apply_pick(ftag, ptag)
        self.show_faces()
        self.after_pick()

    def after_pick(self):
        pass

    def show_faces(self):
        faces = self.picked_faces()
        self.ctx.view.set_selected(faces)
        if self.lbl_faces:
            self.lbl_faces.setText(tr("Faces") + ": " + (", ".join(f"F{f}" for f in faces) or "–"))
        self.ctx.refresh_annotations()


# ================================================================ constraints
class ConstraintsPanel(FacePickPanel):
    def __init__(self, ctx):
        super().__init__(ctx)
        lay = QVBoxLayout(self)
        self.list = tip(QListWidget(), "Each constraint holds its faces: a fixed one clamps the chosen directions of "
                                       "every node (fix all three for a rigid mount, only the normal direction for a "
                                       "sliding support), a resting one lets the faces press on a rigid ground but "
                                       "also lift off (compression-only).")
        self.list.currentRowChanged.connect(self._select)
        lay.addWidget(self.list)
        row = QHBoxLayout()
        b_add = QPushButton(tr("Add constraint"))
        b_add.clicked.connect(self._add)
        b_rm = QPushButton(tr("Remove"))
        b_rm.clicked.connect(self._remove)
        row.addWidget(b_add)
        row.addWidget(b_rm)
        lay.addLayout(row)
        g = QGroupBox()
        f = QFormLayout(g)
        self.name = QLineEdit()
        self.name.textChanged.connect(self._name_changed)
        f.addRow(tr("Name"), self.name)
        self.kind = tip(QComboBox(), TIP_CONSTRAINT_KIND)
        for k in CONSTRAINT_KINDS:
            self.kind.addItem(tr(k), k)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        f.addRow(tr("Type"), self.kind)
        dofrow = QHBoxLayout()
        self.dofs = [tip(QCheckBox(tr(t)), TIP_CONSTRAINT_DOF) for t in ("Fix X", "Fix Y", "Fix Z")]
        for i, c in enumerate(self.dofs):
            c.stateChanged.connect(lambda st, k=i: self._dof_changed(k, bool(st)))
            dofrow.addWidget(c)
        f.addRow(dofrow)
        self.friction = tip(_spin(0, 2, 0.3, 0.05, 2), TIP_CONSTRAINT_FRICTION)
        self.friction.valueChanged.connect(self._friction_changed)
        f.addRow(tr("Friction"), self.friction)
        self.btn_pick = tip(QPushButton(tr("Pick faces")), "Toggle picking, then click faces in the 3D view. "
                                                           "Click a selected face again to remove it.")
        self.btn_pick.setCheckable(True)
        self.btn_pick.toggled.connect(self.toggle_pick)
        f.addRow(self.btn_pick)
        self.lbl_faces = QLabel("")
        self.lbl_faces.setWordWrap(True)
        f.addRow(self.lbl_faces)
        lay.addWidget(g)

    @property
    def items(self):
        return self.ctx.model.constraints

    @staticmethod
    def _label(c: Constraint) -> str:
        return f"{c.name}  [{tr(c.kind)}]  ({len(c.face_tags)} faces)"

    def refresh(self):
        self.list.clear()
        for c in self.items:
            self.list.addItem(self._label(c))
        if self.items:
            self.list.setCurrentRow(0)

    def _select(self, row):
        self.current = self.items[row] if 0 <= row < len(self.items) else None
        if self.current:
            for wdg in (self.name, self.kind, self.friction, *self.dofs):
                wdg.blockSignals(True)
            self.name.setText(self.current.name)
            self.kind.setCurrentIndex(max(0, self.kind.findData(self.current.kind)))
            self.friction.setValue(self.current.friction)
            for c, v in zip(self.dofs, self.current.dofs):
                c.setChecked(v)
            for wdg in (self.name, self.kind, self.friction, *self.dofs):
                wdg.blockSignals(False)
        self._sync_enabled()
        self.show_faces()

    def _sync_enabled(self):
        """DOF ticks belong to fixed constraints, the friction field to resting supports."""
        resting = bool(self.current and self.current.is_resting)
        for c in self.dofs:
            c.setEnabled(not resting)
        self.friction.setEnabled(resting)

    def _add(self):
        self.items.append(Constraint(f"fix{len(self.items)+1}", []))
        self.refresh()
        self.list.setCurrentRow(len(self.items) - 1)

    def _remove(self):
        r = self.list.currentRow()
        if 0 <= r < len(self.items):
            del self.items[r]
            self.refresh()

    def _name_changed(self, t):
        if self.current:
            self.current.name = t
            self.after_pick()

    def _kind_changed(self, i):
        if self.current:
            self.current.kind = self.kind.itemData(i) or "fixed"
            self._sync_enabled()
            self.after_pick()
            self.ctx.refresh_annotations()

    def _friction_changed(self, v):
        if self.current:
            self.current.friction = float(v)
            self.ctx.refresh_annotations()

    def _dof_changed(self, k, v):
        if self.current:
            self.current.dofs[k] = v
            self.ctx.refresh_annotations()

    def after_pick(self):
        if self.list.currentItem() and self.current:
            self.list.currentItem().setText(self._label(self.current))


# =============================================================== point masses
class MassesPanel(FacePickPanel):
    def __init__(self, ctx):
        super().__init__(ctx)
        lay = QVBoxLayout(self)
        self.list = tip(QListWidget(), "Non-structural masses (battery, motor, payload). They add inertial load "
                                       "m x acceleration in every load case, applied through the attached faces. "
                                       "For a load in only one case use a 'mass' load in that load case instead.")
        self.list.currentRowChanged.connect(self._select)
        lay.addWidget(self.list)
        row = QHBoxLayout()
        b_add = QPushButton(tr("Add point mass"))
        b_add.clicked.connect(self._add)
        b_rm = QPushButton(tr("Remove"))
        b_rm.clicked.connect(self._remove)
        row.addWidget(b_add)
        row.addWidget(b_rm)
        lay.addLayout(row)
        g = QGroupBox()
        f = QFormLayout(g)
        self.name = QLineEdit()
        self.name.textChanged.connect(lambda t: self._set("name", t))
        f.addRow(tr("Name"), self.name)
        self.mass = tip(_spin(0, 1e6, 0.1, 0.01, 4), "Mass in kg.")
        self.mass.valueChanged.connect(lambda v: self._set("mass", v))
        f.addRow(tr("Mass [kg]"), self.mass)
        self.loc = tip(_vec_widget([0, 0, 0], dec=2), "Where the mass sits (centre of gravity). An offset from the "
                                                       "attached faces creates a moment, as in reality.")
        for s in self.loc.spins:
            s.valueChanged.connect(lambda _: self._set("location", [v * 1e-3 for v in self.loc.value()]))
        f.addRow(tr("Location [mm]"), self.loc)
        self.dir_auto = tip(QCheckBox(tr("Direction follows the case acceleration")),
                            "Ticked: the mass is inertial, its force is mass x the load case's acceleration vector. "
                            "Untick to give it a fixed direction; the force is then mass x |acceleration| along it, "
                            "e.g. a cable always pulling the same way.")
        self.dir_auto.setChecked(True)
        self.dir_auto.stateChanged.connect(self._dir_auto_changed)
        f.addRow(self.dir_auto)
        self.dir = tip(_vec_widget([0, 0, -1], dec=2), "Direction of the force (any length, normalised).")
        self.dir.setEnabled(False)
        for s in self.dir.spins:
            s.valueChanged.connect(lambda _: self._set("direction", self.dir.value()))
        f.addRow(tr("Direction"), self.dir)
        b_c = QPushButton(tr("Use selected face centre"))
        b_c.clicked.connect(self._use_centre)
        f.addRow(b_c)
        self.btn_pick = tip(QPushButton(tr("Pick faces")), "Faces the mass is bolted or glued to.")
        self.btn_pick.setCheckable(True)
        self.btn_pick.toggled.connect(self.toggle_pick)
        f.addRow(self.btn_pick)
        self.lbl_faces = QLabel("")
        self.lbl_faces.setWordWrap(True)
        f.addRow(self.lbl_faces)
        lay.addWidget(g)

    @property
    def items(self):
        return self.ctx.model.point_masses

    def refresh(self):
        self.list.clear()
        for pm in self.items:
            self.list.addItem(f"{pm.name}  {pm.mass:.3f} kg")
        if self.items:
            self.list.setCurrentRow(0)

    def _select(self, row):
        self.current = self.items[row] if 0 <= row < len(self.items) else None
        if self.current:
            for w in (self.name, self.mass, self.dir_auto):
                w.blockSignals(True)
            self.name.setText(self.current.name)
            self.mass.setValue(self.current.mass)
            self.loc.set_value([v * 1e3 for v in self.current.location])
            self.dir_auto.setChecked(self.current.direction is None)
            self.dir.set_value(self.current.direction or [0, 0, -1])
            self.dir.setEnabled(self.current.direction is not None)
            for w in (self.name, self.mass, self.dir_auto):
                w.blockSignals(False)
        self.show_faces()

    def _dir_auto_changed(self, st):
        self.dir.setEnabled(not st)
        if self.current:
            self.current.direction = None if st else list(self.dir.value())
            self.ctx.refresh_annotations()

    def _set(self, attr, v):
        if self.current:
            setattr(self.current, attr, v)
            if self.list.currentItem():
                self.list.currentItem().setText(f"{self.current.name}  {self.current.mass:.3f} kg")
            self.ctx.refresh_annotations()

    def _add(self):
        c = self.ctx.geom.bbox.mean(axis=0).tolist() if self.ctx.geom else [0, 0, 0]
        self.items.append(PointMass(f"mass{len(self.items)+1}", 0.1, c, []))
        self.refresh()
        self.list.setCurrentRow(len(self.items) - 1)

    def _remove(self):
        r = self.list.currentRow()
        if 0 <= r < len(self.items):
            del self.items[r]
            self.refresh()

    def _use_centre(self):
        if self.current and self.current.face_tags and self.ctx.geom:
            cs = [self.ctx.geom.faces[f].centroid for f in self.current.face_tags if f in self.ctx.geom.faces]
            if cs:
                self.loc.set_value(np.mean(cs, axis=0) * 1e3)
                self._set("location", [v * 1e-3 for v in self.loc.value()])


# ================================================================= load cases
class LoadCasesPanel(FacePickPanel):
    """Load cases (acceleration field) with per-case loads on faces."""

    def __init__(self, ctx):
        super().__init__(ctx)
        self.current_case: LoadCase | None = None
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel(tr("Down direction")))
        self.down = tip(_vec_widget([0, 0, -1], dec=2), "Global 'down' used by the '+1 g down' option, e.g. (0,0,-1) "
                                                         "for Z up (Inventor) or (0,-1,0) for Y up (Fusion 360 default).")
        for s in self.down.spins:
            s.valueChanged.connect(lambda _: self.apply_down())
        top.addWidget(self.down)
        top.addStretch()
        lay.addLayout(top)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels([tr("Name"), "gx", "gy", "gz", tr("Amplitude [g]"), tr("+1 g down"),
                                              tr("Analysis"), tr("Total [g]")])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._case_selected)
        tip(self.table, "One row per load case; every case is solved separately. gx gy gz: direction of the "
                        "acceleration field (any length), Amplitude: its size in g. The whole assembly and all point "
                        "masses feel this acceleration. +1 g down adds normal gravity. Total shows the resulting "
                        "acceleration vector in g. Analysis: 1 = linear static with tied interfaces, 2 = nonlinear "
                        "static with frictional contact; rest the cursor on the selector for the full explanation.")
        lay.addWidget(self.table)
        row = QHBoxLayout()
        b_add = QPushButton(tr("Add load case"))
        b_add.clicked.connect(self._add)
        b_rm = QPushButton(tr("Remove"))
        b_rm.clicked.connect(self._remove)
        row.addWidget(b_add)
        row.addWidget(b_rm)
        lay.addLayout(row)

        g = QGroupBox(tr("Loads of the selected case"))
        gl = QVBoxLayout(g)
        self.loads = tip(QListWidget(), "Extra loads in this case, applied to faces: a force vector in N, a mass in kg "
                                        "(force = mass x this case's acceleration, i.e. a payload felt in this case only) "
                                        "or a pressure in Pa normal to the faces.")
        self.loads.currentRowChanged.connect(self._load_selected)
        gl.addWidget(self.loads)
        lr = QHBoxLayout()
        b_la = QPushButton(tr("Add load"))
        b_la.clicked.connect(self._add_load)
        b_lr = QPushButton(tr("Remove"))
        b_lr.clicked.connect(self._remove_load)
        lr.addWidget(b_la)
        lr.addWidget(b_lr)
        gl.addLayout(lr)
        f = QFormLayout()
        self.l_name = QLineEdit()
        self.l_name.textChanged.connect(lambda t: self._lset("name", t))
        f.addRow(tr("Name"), self.l_name)
        self.l_kind = tip(QComboBox(), "force: total force vector [N] spread over the faces. mass: kg x case acceleration. "
                                       "pressure: Pa, positive pushes on the face. flow study: the surface pressures "
                                       "of a solved flow (CFD) study, mapped onto every exterior face of the active "
                                       "parts when the case is solved; no faces to pick.")
        for k in LOAD_KINDS:
            self.l_kind.addItem(tr(k), k)
        self.l_kind.currentIndexChanged.connect(self._kind_changed)
        f.addRow(tr("Type"), self.l_kind)
        self.l_cfd = tip(QComboBox(), "The flow study whose pressures act. It must have been solved (Flow > Results) "
                                      "before this load case is solved.")
        self.l_cfd.currentIndexChanged.connect(lambda i: self._lset("cfd_study", self.l_cfd.currentData() or ""))
        f.addRow(tr("Flow study"), self.l_cfd)
        self.l_cfd_scale = tip(_spin(0, 1000, 1.0, 0.1, 3), "Multiplier on the flow pressures: a margin, or another "
                                                            "speed (pressure scales with speed squared: 1.44 for "
                                                            "20 % more speed).")
        self.l_cfd_scale.valueChanged.connect(lambda v: self._lset("cfd_scale", v))
        f.addRow(tr("Scale"), self.l_cfd_scale)
        self.l_mag = tip(_spin(0, 1e9, 100.0, 10, 2), "Size of the force in N, total over the picked faces.")
        self.l_mag.valueChanged.connect(lambda v: self._force_changed())
        f.addRow(tr("Magnitude [N]"), self.l_mag)
        self.l_mass = tip(_spin(0, 1e6, 1.0, 0.1, 4), "Mass in kg; its force is mass x acceleration of this case "
                                                      "(or mass x |acceleration| along the direction you set).")
        self.l_mass.valueChanged.connect(lambda v: self._lset("mass", v))
        f.addRow(tr("Mass [kg]"), self.l_mass)
        self.l_press = tip(_spin(-1e9, 1e9, 0.1, 0.01, 4), "Pressure in MPa. Normal to the faces (positive = pushing) "
                                                            "unless you set a direction; then it is a uniform traction "
                                                            "in that direction, force = pressure x face area.")
        self.l_press.valueChanged.connect(lambda v: self._lset("pressure", v * 1e6))
        f.addRow(tr("Pressure [MPa]"), self.l_press)
        self.l_dir_auto = tip(QCheckBox(tr("Direction automatic")),
                              "Ticked: a mass follows the case acceleration and a pressure acts normal to the face. "
                              "Untick to set the direction yourself (a force always has one).")
        self.l_dir_auto.setChecked(True)
        self.l_dir_auto.stateChanged.connect(self._l_dir_auto_changed)
        f.addRow(self.l_dir_auto)
        self.l_dir = tip(_vec_widget([0, 0, -1], dec=2), "Direction in global axes (any length, normalised). "
                                                          "For a force: magnitude x this direction.")
        for s in self.l_dir.spins:
            s.valueChanged.connect(lambda _: self._l_dir_changed())
        f.addRow(tr("Direction"), self.l_dir)
        self.l_center = tip(QCheckBox(tr("Act at face centre")), "Untick to enter where the resultant acts; an offset "
                                                                 "adds a moment.")
        self.l_center.setChecked(True)
        self.l_center.stateChanged.connect(self._center_changed)
        f.addRow(self.l_center)
        self.l_loc = _vec_widget([0, 0, 0], dec=2)
        for s in self.l_loc.spins:
            s.valueChanged.connect(lambda _: self._lset("location", [v * 1e-3 for v in self.l_loc.value()]))
        f.addRow(tr("Location [mm]"), self.l_loc)
        self.btn_pick = tip(QPushButton(tr("Pick faces")), "Faces the load acts on.")
        self.btn_pick.setCheckable(True)
        self.btn_pick.toggled.connect(self.toggle_pick)
        f.addRow(self.btn_pick)
        self.lbl_faces = QLabel("")
        self.lbl_faces.setWordWrap(True)
        f.addRow(self.lbl_faces)
        gl.addLayout(f)
        lay.addWidget(g)
        note = tip(QLabel(tr("Analysis 1 'Linear static, tied interfaces': one linear solve, every interface tied. "
                             "Analysis 2 'Nonlinear static, frictional contact': contact interfaces can open and slide, "
                             "solved in increments.")), LEVEL_EXPLANATION)
        note.setWordWrap(True)
        lay.addWidget(note)

    # ----- cases
    def refresh_cfd_list(self):
        self.l_cfd.blockSignals(True)
        cur = self.l_cfd.currentData()
        self.l_cfd.clear()
        for s in getattr(self.ctx, "cfd_studies", []):
            self.l_cfd.addItem(s.name, s.name)
        if cur and self.l_cfd.findData(cur) >= 0:
            self.l_cfd.setCurrentIndex(self.l_cfd.findData(cur))
        self.l_cfd.blockSignals(False)

    def refresh(self):
        self.refresh_cfd_list()
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for lc in self.ctx.model.load_cases:
            self._row(lc)
        self.table.blockSignals(False)
        if self.ctx.model.load_cases:
            self.down.set_value(self.ctx.model.load_cases[0].down_direction)
            self.table.selectRow(0)
        self._case_selected()

    def _row(self, lc: LoadCase):
        r = self.table.rowCount()
        self.table.insertRow(r)
        name = QLineEdit(lc.name)
        name.textChanged.connect(lambda t, o=lc: setattr(o, "name", t))
        self.table.setCellWidget(r, 0, name)
        for i in range(3):
            s = _spin(-1e3, 1e3, lc.g_direction[i], 0.1, 2)
            s.valueChanged.connect(lambda v, o=lc, k=i, rr=r: (o.g_direction.__setitem__(k, v), self._total(rr)))
            self.table.setCellWidget(r, 1 + i, s)
        amp = _spin(0, 1e4, lc.g_amplitude, 0.5, 2)
        amp.valueChanged.connect(lambda v, o=lc, rr=r: (setattr(o, "g_amplitude", v), self._total(rr)))
        self.table.setCellWidget(r, 4, amp)
        dn = QCheckBox()
        dn.setChecked(lc.add_1g_down)
        dn.stateChanged.connect(lambda st, o=lc, rr=r: (setattr(o, "add_1g_down", bool(st)), self._total(rr)))
        self.table.setCellWidget(r, 5, dn)
        lv = tip(QComboBox(), LEVEL_EXPLANATION)
        for level in (1, 2):
            lv.addItem(tr(LEVEL_SHORT[level]), level)
        lv.setCurrentIndex(lc.level - 1)
        lv.currentIndexChanged.connect(lambda i, o=lc: setattr(o, "level", i + 1))
        self.table.setCellWidget(r, 6, lv)
        self.table.setItem(r, 7, _ro(""))
        self._total(r)

    def _total(self, r):
        if 0 <= r < len(self.ctx.model.load_cases) and self.table.item(r, 7):
            g = self.ctx.model.load_cases[r].g_vector()
            self.table.item(r, 7).setText(f"({g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f}) = {np.linalg.norm(g):.2f} g")
            if self.ctx.model.load_cases[r] is self.current_case:
                self.ctx.refresh_annotations()

    def _add(self):
        n = len(self.ctx.model.load_cases) + 1
        # new cases start as plain 1 g gravity; the user adds the extra acceleration
        lc = LoadCase(f"case{n}", [1, 0, 0], 0.0, True, self.down.value(), 1)
        self.ctx.model.load_cases.append(lc)
        self._row(lc)
        self.table.selectRow(self.table.rowCount() - 1)

    def _remove(self):
        r = self.table.currentRow()
        if 0 <= r < len(self.ctx.model.load_cases):
            del self.ctx.model.load_cases[r]
            self.refresh()

    def apply_down(self):
        d = self.down.value()
        for lc in self.ctx.model.load_cases:
            lc.down_direction = list(d)
        for r in range(self.table.rowCount()):
            self._total(r)

    def _case_selected(self):
        rows = {i.row() for i in self.table.selectedItems()}
        r = min(rows) if rows else (0 if self.ctx.model.load_cases else -1)
        self.current_case = self.ctx.model.load_cases[r] if 0 <= r < len(self.ctx.model.load_cases) else None
        self._refresh_loads()
        self.ctx.refresh_annotations()

    # ----- loads
    def _refresh_loads(self):
        self.loads.clear()
        if self.current_case:
            for ld in self.current_case.loads:
                self.loads.addItem(self._load_label(ld))
            if self.current_case.loads:
                self.loads.setCurrentRow(0)
            else:
                self.current = None
                self.show_faces()
        else:
            self.current = None

    @staticmethod
    def _dir_text(d) -> str:
        return f"({d[0]:.2f}, {d[1]:.2f}, {d[2]:.2f})" if d else "auto"

    @classmethod
    def _load_label(cls, ld: Load) -> str:
        n = len(ld.face_tags)
        if ld.kind == "force":
            v = np.asarray(ld.vector, float)
            m = float(np.linalg.norm(v))
            d = (v / m).tolist() if m > 0 else [0, 0, 0]
            return f"{ld.name}: force {m:.1f} N along {cls._dir_text(d)} on {n} faces"
        if ld.kind == "mass":
            return f"{ld.name}: mass {ld.mass:.3f} kg, direction {cls._dir_text(ld.direction)} on {n} faces"
        if ld.kind == "cfd":
            return f"{ld.name}: pressures of flow study '{ld.cfd_study or '?'}' x {ld.cfd_scale:g} on all exterior faces"
        return f"{ld.name}: pressure {ld.pressure/1e6:.4f} MPa, direction {cls._dir_text(ld.direction) if ld.direction else 'normal'} on {n} faces"

    def _load_selected(self, row):
        lds = self.current_case.loads if self.current_case else []
        self.current = lds[row] if 0 <= row < len(lds) else None
        ld = self.current
        if ld:
            ws = (self.l_name, self.l_kind, self.l_mag, self.l_mass, self.l_press, self.l_center, self.l_dir_auto,
                  self.l_cfd, self.l_cfd_scale)
            for w in ws:
                w.blockSignals(True)
            self.l_name.setText(ld.name)
            self.l_kind.setCurrentIndex(LOAD_KINDS.index(ld.kind) if ld.kind in LOAD_KINDS else 0)
            if self.l_cfd.findData(ld.cfd_study) >= 0:
                self.l_cfd.setCurrentIndex(self.l_cfd.findData(ld.cfd_study))
            self.l_cfd_scale.setValue(ld.cfd_scale)
            v = np.asarray(ld.vector, float)
            m = float(np.linalg.norm(v))
            self.l_mag.setValue(m)
            if ld.kind == "force":
                self.l_dir.set_value((v / m).tolist() if m > 0 else [0, 0, -1])
            else:
                self.l_dir.set_value(ld.direction or [0, 0, -1])
            self.l_dir_auto.setChecked(ld.kind != "force" and ld.direction is None)
            self.l_mass.setValue(ld.mass)
            self.l_press.setValue(ld.pressure / 1e6)
            self.l_center.setChecked(ld.location is None)
            self.l_loc.set_value([v * 1e3 for v in (ld.location or [0, 0, 0])])
            for w in ws:
                w.blockSignals(False)
            self._kind_changed()
        self.show_faces()

    def _kind_changed(self, *_):
        kind = self.l_kind.currentData()
        if self.current:
            self.current.kind = kind
            if kind == "cfd" and not self.current.cfd_study and self.l_cfd.count():
                self.current.cfd_study = self.l_cfd.currentData() or ""
            self.after_pick()
        cfd = kind == "cfd"
        self.l_cfd.setEnabled(cfd)
        self.l_cfd_scale.setEnabled(cfd)
        self.btn_pick.setEnabled(not cfd)
        self.l_mag.setEnabled(kind == "force")
        self.l_mass.setEnabled(kind == "mass")
        self.l_press.setEnabled(kind == "pressure")
        self.l_dir_auto.setEnabled(kind not in ("force", "cfd"))
        auto = kind != "force" and self.l_dir_auto.isChecked()
        self.l_dir.setEnabled(not auto and not cfd)
        self.l_center.setEnabled((kind != "pressure" or not auto) and not cfd)
        self.l_loc.setEnabled(self.l_center.isEnabled() and not self.l_center.isChecked())
        if self.current:
            self.ctx.refresh_annotations()

    def _force_changed(self):
        """force: vector = magnitude x unit(direction)"""
        if self.current and self.current.kind == "force":
            d = np.asarray(self.l_dir.value(), float)
            n = float(np.linalg.norm(d))
            d = d / n if n > 0 else np.array([0.0, 0.0, -1.0])
            self._lset("vector", (d * self.l_mag.value()).tolist())

    def _l_dir_changed(self):
        if not self.current:
            return
        if self.current.kind == "force":
            self._force_changed()
        elif not self.l_dir_auto.isChecked():
            self._lset("direction", list(self.l_dir.value()))

    def _l_dir_auto_changed(self, st):
        self.l_dir.setEnabled(not st or (self.current and self.current.kind == "force"))
        if self.current and self.current.kind != "force":
            self._lset("direction", None if st else list(self.l_dir.value()))
        self._kind_changed()

    def _center_changed(self, st):
        if self.current:
            self.current.location = None if st else [v * 1e-3 for v in self.l_loc.value()]
        self.l_loc.setEnabled(not st)

    def _lset(self, attr, v):
        if self.current:
            setattr(self.current, attr, v)
            self.after_pick()
            self.ctx.refresh_annotations()

    def after_pick(self):
        if self.loads.currentItem() and self.current:
            self.loads.currentItem().setText(self._load_label(self.current))

    def _add_load(self):
        if not self.current_case:
            return
        self.current_case.loads.append(Load(f"load{len(self.current_case.loads)+1}", "force", [], [0, 0, -100]))
        self._refresh_loads()
        self.loads.setCurrentRow(len(self.current_case.loads) - 1)

    def _remove_load(self):
        r = self.loads.currentRow()
        if self.current_case and 0 <= r < len(self.current_case.loads):
            del self.current_case.loads[r]
            self._refresh_loads()


# ================================================================== fasteners
class FastenersPanel(FacePickPanel):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.slot = "a"
        lay = QVBoxLayout(self)
        self.list = tip(QListWidget(), "A fastener joins one face of a part (A) to one face of another part (B). "
                                       "Screws, bolts, rivets and pins are modelled as a stiff connector between the "
                                       "faces and report the axial and shear force per fastener against the allowables. "
                                       "Glue and weld tie the faces and report the mean normal and shear stress. For "
                                       "the fastener to carry load, set the interface between the same faces to "
                                       "'ignore' (Level 1) or 'contact' (Level 2); a bonded interface would carry it instead.")
        self.list.currentRowChanged.connect(self._select)
        lay.addWidget(self.list)
        row = QHBoxLayout()
        b_add = QPushButton(tr("Add fastener"))
        b_add.clicked.connect(self._add)
        b_rm = QPushButton(tr("Remove"))
        b_rm.clicked.connect(self._remove)
        row.addWidget(b_add)
        row.addWidget(b_rm)
        lay.addLayout(row)
        g = QGroupBox()
        f = QFormLayout(g)
        self.name = QLineEdit()
        self.name.textChanged.connect(lambda t: self._set("name", t))
        f.addRow(tr("Name"), self.name)
        self.preset = tip(QComboBox(), "Catalogue presets fill in diameter and allowables. Presets marked TEST have "
                                       "only a guessed pull-out value: confirm by a destructive test.")
        self.preset.addItem("(custom)", "")
        for p in PRESETS:
            self.preset.addItem(p.name, p.name)
        self.preset.currentIndexChanged.connect(self._preset_changed)
        f.addRow(tr("Preset"), self.preset)
        self.kind = QComboBox()
        for k in KINDS:
            self.kind.addItem(k, k)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        f.addRow(tr("Type"), self.kind)
        self.count = tip(QSpinBox(), "Number of identical fasteners this entry represents, e.g. 4 for a four-bolt flange "
                                     "picked as one face pair. Forces are reported per fastener.")
        self.count.setRange(1, 1000)
        self.count.valueChanged.connect(lambda v: self._set("count", v))
        f.addRow(tr("Count"), self.count)
        self.dia = tip(_spin(0.1, 100, 4.0, 0.5, 2), "Nominal shank diameter in mm (stiffness only; strength comes from the allowables).")
        self.dia.valueChanged.connect(lambda v: self._set("diameter", v * 1e-3))
        f.addRow(tr("Diameter [mm]"), self.dia)
        self.length = tip(_spin(0, 1000, 0, 0.5, 2), "Clamped length in mm; 0 = distance between the two faces.")
        self.length.setSpecialValueText("auto")
        self.length.valueChanged.connect(lambda v: self._set("length", v * 1e-3 if v > 0 else None))
        f.addRow(tr("Length [mm]"), self.length)
        self.at = tip(_spin(0, 1e9, 1000, 100, 0), "Allowable axial (pull) force per fastener in N: proof load, or the "
                                                   "pull-out force of the thread in the weaker part.")
        self.at.valueChanged.connect(lambda v: self._set("allow_tension", v))
        f.addRow(tr("Allowable tension [N]"), self.at)
        self.ash = tip(_spin(0, 1e9, 1000, 100, 0), "Allowable shear force per fastener in N.")
        self.ash.valueChanged.connect(lambda v: self._set("allow_shear", v))
        f.addRow(tr("Allowable shear [N]"), self.ash)
        self.ats = tip(_spin(0, 1e4, 10, 1, 2), "Allowable tensile stress of the glue / weld in MPa.")
        self.ats.valueChanged.connect(lambda v: self._set("allow_tension_stress", v * 1e6))
        f.addRow(tr("Allowable tension [MPa]"), self.ats)
        self.ass = tip(_spin(0, 1e4, 6, 1, 2), "Allowable shear stress of the glue / weld in MPa (lap shear).")
        self.ass.valueChanged.connect(lambda v: self._set("allow_shear_stress", v * 1e6))
        f.addRow(tr("Allowable shear [MPa]"), self.ass)
        self.tsf = tip(_spin(0.5, 20, 1.5, 0.1, 2), "Required safety factor for this joint.")
        self.tsf.valueChanged.connect(lambda v: self._set("target_sf", v))
        f.addRow(tr("Target SF"), self.tsf)
        pr = QHBoxLayout()
        self.btn_a = tip(QPushButton(tr("Pick face A")), "Click the face on the first part (e.g. the seat under the screw head).")
        self.btn_a.setCheckable(True)
        self.btn_a.toggled.connect(lambda on: self._pick_slot("a", on))
        self.btn_b = tip(QPushButton(tr("Pick face B")), "Click the face on the second part (e.g. the threaded hole face or the mating flange).")
        self.btn_b.setCheckable(True)
        self.btn_b.toggled.connect(lambda on: self._pick_slot("b", on))
        pr.addWidget(self.btn_a)
        pr.addWidget(self.btn_b)
        f.addRow(pr)
        self.lbl_faces = QLabel("")
        self.lbl_faces.setWordWrap(True)
        f.addRow(self.lbl_faces)
        self.notes = QLabel("")
        self.notes.setWordWrap(True)
        f.addRow(self.notes)
        lay.addWidget(g)
        self.btn_pick = None

    @property
    def items(self):
        return self.ctx.model.fasteners

    def refresh(self):
        self.list.clear()
        for fs in self.items:
            self.list.addItem(self._label(fs))
        if self.items:
            self.list.setCurrentRow(0)
        else:
            self.current = None

    @staticmethod
    def _label(fs: Fastener) -> str:
        return f"{fs.name}: {fs.kind} x{fs.count}  F{fs.face_a} - F{fs.face_b}"

    def _select(self, row):
        self.current = self.items[row] if 0 <= row < len(self.items) else None
        fs = self.current
        if fs:
            ws = (self.name, self.preset, self.kind, self.count, self.dia, self.length, self.at, self.ash, self.ats,
                  self.ass, self.tsf)
            for w in ws:
                w.blockSignals(True)
            self.name.setText(fs.name)
            self.preset.setCurrentIndex(max(0, self.preset.findData(fs.preset)))
            self.kind.setCurrentIndex(max(0, KINDS.index(fs.kind) if fs.kind in KINDS else 0))
            self.count.setValue(fs.count)
            self.dia.setValue(fs.diameter * 1e3)
            self.length.setValue((fs.length or 0) * 1e3)
            self.at.setValue(fs.allow_tension)
            self.ash.setValue(fs.allow_shear)
            self.ats.setValue(fs.allow_tension_stress / 1e6)
            self.ass.setValue(fs.allow_shear_stress / 1e6)
            self.tsf.setValue(fs.target_sf)
            for w in ws:
                w.blockSignals(False)
            self.notes.setText(fs.notes)
            self._enable_fields()
        self.show_faces()

    def _enable_fields(self):
        area = self.current.is_area if self.current else False
        for w in (self.dia, self.length, self.at, self.ash, self.count):
            w.setEnabled(not area)
        for w in (self.ats, self.ass):
            w.setEnabled(area)

    def _set(self, attr, v):
        if self.current:
            setattr(self.current, attr, v)
            if self.list.currentItem():
                self.list.currentItem().setText(self._label(self.current))

    def _kind_changed(self, *_):
        if self.current:
            self.current.kind = self.kind.currentData()
            self._enable_fields()
            self._set("kind", self.current.kind)

    def _preset_changed(self, *_):
        name = self.preset.currentData()
        fs = self.current
        if not fs:
            return
        fs.preset = name
        p = PRESET_BY_NAME.get(name)
        if p:
            fs.kind, fs.E, fs.notes = p.kind, p.E, p.notes
            if p.diameter:
                fs.diameter = p.diameter
            fs.allow_tension, fs.allow_shear = p.allow_tension, p.allow_shear
            fs.allow_tension_stress, fs.allow_shear_stress = p.allow_tension_stress, p.allow_shear_stress
            self._select(self.list.currentRow())

    def _add(self):
        self.items.append(Fastener(f"fastener{len(self.items)+1}", "bolt", "M4 8.8", 0, 0, 1, 4e-3, None, 210e9,
                                   5268, 3160))
        self.refresh()
        self.list.setCurrentRow(len(self.items) - 1)

    def _remove(self):
        r = self.list.currentRow()
        if 0 <= r < len(self.items):
            del self.items[r]
            self.refresh()

    # picking: two single-face slots
    def _pick_slot(self, slot, on):
        self.slot = slot
        other = self.btn_b if slot == "a" else self.btn_a
        if on:
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
        self.picking = on
        self.ctx.view.set_pick_mode(on)
        self.ctx.active_picker = self if on else None
        self.ctx.status(f"Click face {slot.upper()} in the 3D view" if on else tr("Ready"))
        self.show_faces()

    def picked_faces(self):
        if not self.current:
            return []
        return [f for f in (self.current.face_a, self.current.face_b) if f]

    def apply_pick(self, ftag, ptag):
        if self.slot == "a":
            self.current.face_a = ftag
        else:
            self.current.face_b = ftag

    def after_pick(self):
        if self.list.currentItem() and self.current:
            self.list.currentItem().setText(self._label(self.current))

    def show_faces(self):
        faces = self.picked_faces()
        self.ctx.view.set_selected(faces)
        if self.lbl_faces and self.current:
            self.lbl_faces.setText(f"A: F{self.current.face_a or '–'}    B: F{self.current.face_b or '–'}")


# ====================================================================== solve
class SolvePanel(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        lay = QVBoxLayout(self)
        f = QFormLayout()
        self.threads = tip(QSpinBox(), "CPU threads for the solver; auto = all but one.")
        self.threads.setRange(0, 64)
        self.threads.setValue(ctx.model.threads)
        self.threads.setSpecialValueText("auto")
        f.addRow(tr("Threads"), self.threads)
        self.solver = tip(QComboBox(), "Direct (PaStiX): fastest, but it stores the complete LU factor; on a multi-part "
                                       "assembly that was 40 GB per million degrees of freedom, so above about 0.7 million "
                                       "DOF on a 32 GB machine it starves and never finishes. "
                                       "Direct, less memory (SPOOLES): symmetric storage, about half the memory, slower. "
                                       "Iterative: a few GB regardless of size, several times slower, linear cases and "
                                       "tied/bonded models only (frictional contact falls back to the direct solver).")
        self.solver.addItem(tr("Direct (PaStiX)"), "direct")
        self.solver.addItem(tr("Direct, less memory (SPOOLES)"), "spooles")
        self.solver.addItem(tr("Iterative (low memory)"), "iterative")
        self.solver.setCurrentIndex(max(0, self.solver.findData(ctx.model.solver)))
        f.addRow(tr("Solver"), self.solver)
        lay.addLayout(f)
        g = QGroupBox(tr("Contact settings"))
        g.setToolTip(tr("Used only by load cases of type 2 'Nonlinear static, frictional contact'.") + "\n\n"
                     + tr(LEVEL_EXPLANATION))
        cf = QFormLayout(g)
        cs = ctx.model.contact
        self.ctype = tip(QComboBox(), "S2S (surface to surface) is more accurate for contact pressure; N2S (node to "
                                      "surface) is about 3x faster and more forgiving.")
        self.ctype.addItems(["S2S", "N2S"])
        self.ctype.setCurrentText(cs.type)
        cf.addRow(tr("Contact type"), self.ctype)
        self.kf = tip(_spin(0.1, 1000, cs.k_factor, 1, 1), "Penalty stiffness as a multiple of the softer material's E "
                                                             "per mm. 10 is the validated default; raise it if parts "
                                                             "visibly penetrate, lower it if the run does not converge.")
        cf.addRow(tr("Stiffness factor"), self.kf)
        self.sf = tip(_spin(0.001, 10, cs.stick_factor, 0.01, 3), "Friction stick slope as a fraction of the normal stiffness (manual: ~0.1).")
        cf.addRow(tr("Stick slope factor"), self.sf)
        self.inc = tip(_spin(0.001, 1, cs.initial_increment, 0.01, 3), "Fraction of the load applied in the first increment. Smaller is slower but safer.")
        cf.addRow(tr("Initial increment"), self.inc)
        self.stab = tip(QCheckBox(), "Adds very soft springs to parts held only by contact so they have no free rigid-body motion.")
        self.stab.setChecked(cs.stabilize)
        cf.addRow(tr("Stabilise free parts"), self.stab)
        self.closegaps = tip(QCheckBox(), "Bonded faces with a small gap between them (design clearances, coarse chords on "
                                          "curved faces) are closed before solving: the nodes of one face are moved onto the "
                                          "other and joined by exact equations. Without it the bond across the gap cannot "
                                          "rotate with the parts and acts like a spring to the ground, which can shift the "
                                          "support reactions badly. Leave on.")
        self.closegaps.setChecked(getattr(cs, "close_gaps", True))
        cf.addRow(tr("Close bonded gaps"), self.closegaps)
        self.adj = tip(QCheckBox(), "Snap contact slave nodes within the gap onto the master surface at the start.")
        self.adj.setChecked(cs.adjust)
        cf.addRow(tr("Snap slave nodes (ADJUST)"), self.adj)
        lay.addWidget(g)
        row = QHBoxLayout()
        self.b_all = tip(QPushButton(tr("Run all load cases")), "Write the CalculiX input for every load case, solve "
                                                                 "them one after the other and evaluate. Earlier runs "
                                                                 "stay available in Results for comparison.")
        self.b_all.clicked.connect(lambda: self.run(None))
        row.addWidget(self.b_all)
        lay.addLayout(row)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        lay.addWidget(self.log)

    def apply(self):
        m = self.ctx.model
        m.threads = self.threads.value()
        m.solver = self.solver.currentData()
        m.contact.type = self.ctype.currentText()
        m.contact.k_factor = self.kf.value()
        m.contact.stick_factor = self.sf.value()
        m.contact.initial_increment = self.inc.value()
        m.contact.stabilize = self.stab.isChecked()
        m.contact.close_gaps = self.closegaps.isChecked()
        m.contact.adjust = self.adj.isChecked()

    def sync(self):
        cs = self.ctx.model.contact
        self.threads.setValue(self.ctx.model.threads)
        self.solver.setCurrentIndex(max(0, self.solver.findData(self.ctx.model.solver)))
        self.ctype.setCurrentText(cs.type)
        self.kf.setValue(cs.k_factor)
        self.sf.setValue(cs.stick_factor)
        self.inc.setValue(cs.initial_increment)
        self.stab.setChecked(cs.stabilize)
        self.closegaps.setChecked(getattr(cs, "close_gaps", True))
        self.adj.setChecked(cs.adjust)

    def run(self, cases):
        ctx = self.ctx
        if ctx.geom is None:
            ctx.warn(tr("No geometry loaded"))
            return
        if ctx.mesh is None:
            ctx.warn(tr("Mesh first"))
            return
        if not ctx.model.constraints or not any(c.face_tags for c in ctx.model.constraints):
            ctx.warn(tr("At least one constraint is required"))
            return
        if not ctx.model.load_cases:
            ctx.warn(tr("Add load case"))
            return
        self.apply()
        ctx.panels["loads"].apply_down()
        from .workers import solve_job
        cases = cases or list(ctx.model.load_cases)
        self.log.clear()
        ctx.start_worker(solve_job, ctx.model, ctx.geom, ctx.mesh, cases, ctx.workdir, ctx.lib,
                         on_done=self._done, on_log=self.log.appendPlainText, title=tr("Solving..."), cancellable=True)

    def _done(self, results: dict):
        ctx = self.ctx
        ctx.add_run(results)
        ctx.status(tr("Done"))
        ctx.panels["results"].refresh()
        ctx.toolbox.setCurrentWidget(ctx.panels["results"])


# ==================================================================== results
class ResultsPanel(QWidget):
    SCALARS = [("von_mises_MPa", "von Mises [MPa]"), ("disp_mm", "Displacement [mm]"), ("safety_factor", "Safety factor"),
               ("status", "Status map"), ("s1_MPa", "Max principal [MPa]"), ("s3_MPa", "Min principal [MPa]")]

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        lay = QVBoxLayout(self)
        f = QFormLayout()
        self.run = tip(QComboBox(), "Every solve is kept as a run so you can change a parameter, solve again and compare.")
        self.run.currentIndexChanged.connect(self._run_changed)
        f.addRow(tr("Run"), self.run)
        self.case = QComboBox()
        self.case.currentIndexChanged.connect(self.show)
        f.addRow(tr("Load case"), self.case)
        self.scalar = tip(QComboBox(), "von Mises: equivalent stress (ductile check). Displacement: magnitude. Safety "
                                       "factor: strength / demand, capped at 10 in the colours. Status map: green OK, "
                                       "amber TEST, red FAIL. Principal stresses: max (tension) and min (compression).")
        for key, label in self.SCALARS:
            self.scalar.addItem(tr(label), key)
        self.scalar.currentIndexChanged.connect(self.show)
        f.addRow(tr("Scalar"), self.scalar)
        self.warp = tip(_spin(0, 1e6, 0, 1, 1), "Exaggeration of the deformed shape in the 3D view. 0 = undeformed. "
                                                 "Auto scale makes the largest displacement 10 % of the model size.")
        self.warp.setSpecialValueText("off")
        self.warp.valueChanged.connect(self.show)
        f.addRow(tr("Deformation scale"), self.warp)
        self.b_auto = QPushButton("Auto scale")
        self.b_auto.clicked.connect(self._auto_scale)
        f.addRow(self.b_auto)
        self.show_cb = tip(QCheckBox(tr("Show results in 3D view")), "Untick to go back to the setup view (picking faces, "
                                                                     "checking interfaces) while keeping the results.")
        self.show_cb.setChecked(True)
        self.show_cb.stateChanged.connect(self.show)
        f.addRow(self.show_cb)
        self.ann_cb = tip(QCheckBox(tr("Show constraints and loads")), "Blue faces: fixed constraints. Cyan faces: resting "
                                                                       "supports. Magenta arrow: acceleration of the load "
                                                                       "case. Orange: point masses. Red arrows: forces. "
                                                                       "Green: mass loads. Pink faces: pressures. "
                                                                       "Same switch as View > Show constraints and loads.")
        self.ann_cb.setChecked(True)
        self.ann_cb.stateChanged.connect(lambda st: self.ctx.set_annotations_visible(bool(st)))
        f.addRow(self.ann_cb)
        lay.addLayout(f)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels([tr("Part"), tr("Material"), tr("Max vM [MPa]"), tr("Max disp [mm]"),
                                              tr("SF"), tr("SF cross"), tr("Status")])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        tip(self.table, "Per part: peak von Mises stress, peak displacement, safety factor (strength / demand) and the "
                        "cross-layer safety factor for printed, fibre and wood materials. FAIL: below the part's target. "
                        "TEST: exceeds only the weak-direction strength, so it depends on print orientation; test it.")
        lay.addWidget(self.table)
        self.ftable = QTableWidget(0, 6)
        self.ftable.setHorizontalHeaderLabels([tr("Fastener"), tr("Type"), tr("Axial [N]"), tr("Shear [N]"), tr("SF"), tr("Status")])
        self.ftable.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        tip(self.ftable, "Per fastener: axial force (+ tension, - compression) and shear force, per single fastener. "
                         "Glue/weld rows show the total normal and shear force; their stresses are in the report. "
                         "SF is the combined interaction safety factor against the allowables.")
        lay.addWidget(self.ftable)
        row = QHBoxLayout()
        b_rep = tip(QPushButton(tr("Create report (HTML + PDF)")), "Writes report.html and report.pdf with tables and "
                                                                    "plots for every load case of the selected run into "
                                                                    "the run folder.")
        b_rep.clicked.connect(self.report)
        b_open = QPushButton(tr("Open run folder"))
        b_open.clicked.connect(lambda: os.startfile(str(self.ctx.workdir)) if self.ctx.workdir.exists() else None)
        b_load = tip(QPushButton(tr("Load saved results")), "Read the results of load cases solved earlier (in the app "
                                                            "or with the batch runner) from the run folder, for the "
                                                            "current mesh, and show them like a fresh run.")
        b_load.clicked.connect(lambda: self.ctx.load_saved_results())
        row.addWidget(b_rep)
        row.addWidget(b_open)
        row.addWidget(b_load)
        lay.addLayout(row)

    def refresh(self):
        self.run.blockSignals(True)
        self.run.clear()
        for r in reversed(self.ctx.runs):
            self.run.addItem(r["label"], r)
        self.run.blockSignals(False)
        if self.ctx.runs:
            self.run.setCurrentIndex(0)
            self._run_changed()

    def _run_changed(self, *_):
        r = self.run.currentData()
        self.ctx.results = dict(r["results"]) if r else {}
        self.case.blockSignals(True)
        self.case.clear()
        for name in self.ctx.results:
            self.case.addItem(name)
        self.case.blockSignals(False)
        if self.ctx.results:
            self.case.setCurrentIndex(0)
            self._auto_scale()
            self.show()

    def current(self):
        return self.ctx.results.get(self.case.currentText())

    def _auto_scale(self):
        res = self.current()
        if res and self.ctx.geom and res.max_disp > 0:
            self.warp.setValue(round(0.1 * self.ctx.geom.size / res.max_disp, 1))

    def show(self, *_):
        res = self.current()
        if res is None:
            self.ctx.view.set_results(None)
            return
        if not self.show_cb.isChecked():
            self.ctx.view.set_results(None)
        else:
            key = self.scalar.currentData()
            clim = [0, 10] if key == "safety_factor" else None
            if key == "von_mises_MPa":
                # a single singular node (CAD sliver, bond or constraint edge) would stretch the scale
                # until the model is dark blue: colours end at the 99.9th percentile
                vm = res.vm[np.isfinite(res.vm)] / 1e6
                if len(vm):
                    top = float(np.percentile(vm, 99.9))
                    if top > 0 and float(vm.max()) > 1.5 * top:
                        clim = [0.0, top]
            self.ctx.view.set_results(res, key, warp=self.warp.value(), clim=clim)
        self.ctx.refresh_annotations(res.load_case)
        lab, col = STATUS_LABEL, STATUS_COLOR
        worst = max(res.worst_status, max((f.status for f in res.fasteners), default=0))
        # reaction totals per constraint (for a resting support: the contact force on its ground)
        cons = self.ctx.model.constraints
        reac = []
        for key, v in res.reactions.items():
            i = int(key[3:]) if key.startswith("FIX") and key[3:].isdigit() else -1
            c = cons[i] if 0 <= i < len(cons) else None
            who = f"{c.name} ({tr(c.kind)})" if c else key
            reac.append(f"{who} ({v[0]:.1f}, {v[1]:.1f}, {v[2]:.1f}) N")
        self.summary.setText(f"<b>{res.load_case}</b>: max displacement {res.max_disp*1e3:.4f} mm, "
                             f"solve {res.solve_seconds:.1f} s, overall "
                             f"<span style='color:{col[worst]}'><b>{tr(lab[worst])}</b></span>"
                             + (f"<br>{tr('Reactions')}: " + "; ".join(reac) if reac else ""))
        self.table.setRowCount(0)
        for p in res.parts:
            r = self.table.rowCount()
            self.table.insertRow(r)
            vals = [p.name, p.material, f"{p.max_vm/1e6:.1f}", f"{p.max_disp*1e3:.4f}",
                    f"{p.sf:.2f}" if p.sf < 1000 else ">1000",
                    ("–" if p.sf_cross is None else (f"{p.sf_cross:.2f}" if p.sf_cross < 1000 else ">1000")),
                    tr(lab[p.status])]
            for c, v in enumerate(vals):
                it = _ro(v)
                if c == 6:
                    it.setBackground(QColor(col[p.status]))
                    it.setForeground(QColor("white"))
                self.table.setItem(r, c, it)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.ftable.setRowCount(0)
        for fr in res.fasteners:
            r = self.ftable.rowCount()
            self.ftable.insertRow(r)
            vals = [fr.name, f"{fr.kind} x{fr.count}", f"{fr.axial:.1f}", f"{fr.shear:.1f}",
                    f"{fr.sf:.2f}" if fr.sf < 1000 else ">1000", tr(lab[fr.status])]
            for c, v in enumerate(vals):
                it = _ro(v)
                if c == 5:
                    it.setBackground(QColor(col[fr.status]))
                    it.setForeground(QColor("white"))
                self.ftable.setItem(r, c, it)
        self.ftable.setVisible(bool(res.fasteners))

    def report(self):
        """Build the report on the GUI thread: its plots render with VTK, which must
        not run in a second thread next to the interactive view."""
        ctx = self.ctx
        if not ctx.results:
            return
        from ..report import build, to_pdf
        results = [ctx.results[n] for n in ctx.results]
        out = ctx.workdir / "report"
        try:
            html = ctx.run_blocking("Writing report...", build, ctx.model, ctx.geom, ctx.mesh, results, out, ctx.lib,
                                    title=Path(ctx.model.step_path).stem, log=ctx.log)
        except Exception as e:  # noqa: BLE001
            ctx.log(f"report failed: {e}")
            ctx.warn(f"Report failed: {e}")
            return
        try:
            pdf = to_pdf(html)
            ctx.log(f"{pdf}")
        except Exception as e:  # noqa: BLE001
            ctx.log(f"PDF export failed: {e}")
        ctx.status(tr("Report written"))
        ctx.log(f"{html}")
        if "--batch" not in sys.argv:
            try:
                os.startfile(str(html))
            except Exception:
                pass
