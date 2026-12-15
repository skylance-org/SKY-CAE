"""Main window."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import datetime as dt
import time

from PySide6.QtCore import Qt, QSettings, QTimer, QObject, QEvent
from PySide6.QtGui import QAction, QKeySequence, QFont, QCursor
from PySide6.QtWidgets import (QMainWindow, QApplication, QDockWidget, QToolBox, QPlainTextEdit, QFileDialog,
                               QMessageBox, QLabel, QWidget, QScrollArea, QDialog, QVBoxLayout, QHBoxLayout,
                               QProgressBar, QPushButton, QToolTip, QStackedWidget, QButtonGroup)

APP_NAME = "SKY-CAE"


def control_label(w) -> str:
    """A short human name for a control: its own text or title, else the label in
    front of it in a form, else the class name."""
    from PySide6.QtWidgets import QLabel, QFormLayout, QTableWidget, QAbstractButton, QGroupBox, QComboBox
    if isinstance(w, QTableWidget):
        heads = [w.horizontalHeaderItem(i).text() for i in range(w.columnCount()) if w.horizontalHeaderItem(i)]
        return "Table: " + ", ".join(h for h in heads if h)[:60]
    if isinstance(w, (QAbstractButton, QGroupBox)):
        s = w.text() if isinstance(w, QAbstractButton) else w.title()
        if s.strip():
            return s.strip()
    if isinstance(w, QLabel) and w.text().strip():
        return w.text().strip()[:60] + ("…" if len(w.text().strip()) > 60 else "")
    p = w.parentWidget()
    while p is not None:
        for fl in p.findChildren(QFormLayout):
            lbl = fl.labelForField(w)
            if lbl is not None and getattr(lbl, "text", lambda: "")().strip():
                return lbl.text().strip()
        p = p.parentWidget()
    if isinstance(w, QComboBox):
        return "Selection"
    return w.__class__.__name__.lstrip("Q")


class TipPopup(QWidget):
    """Explainer opened by a right-click on a control: a small window at the cursor
    that closes on click, Escape or when it loses focus."""

    def __init__(self, title: str, text: str, pos):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet("TipPopup { background: #fffbe6; border: 1px solid #8a8a8a; }"
                           "QLabel { color: #222; background: transparent; }")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 8)
        head = QLabel(title)
        f = head.font()
        f.setBold(True)
        head.setFont(f)
        lay.addWidget(head)
        body = QLabel(text)
        body.setWordWrap(True)
        body.setTextFormat(Qt.TextFormat.PlainText)
        body.setMaximumWidth(560)
        lay.addWidget(body)
        hint = QLabel("click, Esc or move away to close")
        hint.setStyleSheet("color: #777; font-size: 9pt;")
        lay.addWidget(hint)
        self.adjustSize()
        # keep the popup on screen
        scr = QApplication.screenAt(pos) or QApplication.primaryScreen()
        g = scr.availableGeometry()
        x = min(pos.x() + 12, g.right() - self.width() - 4)
        y = min(pos.y() + 12, g.bottom() - self.height() - 4)
        self.move(max(g.left(), x), max(g.top(), y))

        self.anchor = pos

    def mousePressEvent(self, ev):
        self.close()

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key.Key_Escape:
            self.close()


class HoverTips(QObject):
    """Explainer tooltips: after the cursor has been on a control for 3 s, or at
    once as a popup window on a right-click.

    Qt's own tooltip timer restarts on every mouse move, so with a long delay the
    slightest hand movement keeps the tip from ever appearing. This filter counts
    from the moment the cursor entered the control (or the nearest ancestor that
    carries a tooltip, e.g. a table whose cells hold combo boxes), and shows the
    text word-wrapped."""

    DELAY_MS = 3000

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.widget = None
        self.popup = None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._show)
        app.installEventFilter(self)

    @staticmethod
    def _tip_owner(w):
        while w is not None:
            if w.toolTip():
                return w
            w = w.parentWidget()
        return None

    def show_popup(self, owner):
        if self.popup is not None:
            try:
                self.popup.close()
            except RuntimeError:
                pass
        self.popup = TipPopup(control_label(owner), owner.toolTip(), QCursor.pos())
        self.popup.show()
        return self.popup

    def popup_open(self) -> bool:
        try:
            return self.popup is not None and self.popup.isVisible()
        except RuntimeError:                  # already deleted on close
            self.popup = None
            return False

    def close_popup(self):
        if self.popup_open():
            self.popup.close()
        self.popup = None

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QEvent.Type.ToolTip:
            return True                       # suppress Qt's own tooltips
        if self.popup_open():
            # the popup closes on any click, Escape, or when the cursor wanders off
            if t == QEvent.Type.MouseButtonPress and not isinstance(obj, TipPopup):
                self.close_popup()
            elif t == QEvent.Type.KeyPress and getattr(ev, "key", lambda: None)() == Qt.Key.Key_Escape:
                self.close_popup()
                return True
            elif t == QEvent.Type.MouseMove:
                d = QCursor.pos() - self.popup.anchor
                if abs(d.x()) + abs(d.y()) > 300:
                    self.close_popup()
        if t in (QEvent.Type.MouseMove, QEvent.Type.Enter):
            # Enter covers a control appearing under a resting cursor (new window, new row)
            owner = self._tip_owner(self.app.widgetAt(QCursor.pos()))
            if owner is not self.widget:
                self.widget = owner
                QToolTip.hideText()
                if owner is not None:
                    self.timer.start(self.DELAY_MS)
                else:
                    self.timer.stop()
        elif t == QEvent.Type.MouseButtonPress and getattr(ev, "button", lambda: None)() == Qt.MouseButton.RightButton:
            self.timer.stop()
            QToolTip.hideText()
            owner = self._tip_owner(self.app.widgetAt(QCursor.pos()))
            if owner is not None and not isinstance(obj, TipPopup):
                self.show_popup(owner)
                return True                   # the popup replaces the control's own context menu
        elif t in (QEvent.Type.MouseButtonPress, QEvent.Type.Wheel, QEvent.Type.KeyPress,
                   QEvent.Type.WindowDeactivate):
            self.timer.stop()
            self.widget = None
            QToolTip.hideText()
        return False

    def _show(self):
        w = self.widget
        if w is None:
            return
        under = self.app.widgetAt(QCursor.pos())
        if self._tip_owner(under) is not w:
            return
        import html
        body = html.escape(w.toolTip()).replace("\n\n", "</p><p style='white-space:normal'>").replace("\n", "<br>")
        text = f"<div style='max-width:520px'><p style='white-space:normal'>{body}</p></div>"
        QToolTip.showText(QCursor.pos(), text, w, w.rect(), 30000)


class BusyDialog(QDialog):
    """Large, always-on-top progress window shown while a worker runs."""

    def __init__(self, parent, title: str, cancellable: bool, on_cancel=None):
        super().__init__(parent)
        self.setWindowTitle(APP_NAME)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.CustomizeWindowHint
                            | Qt.WindowType.WindowTitleHint)
        self.setModal(False)
        self.setMinimumWidth(560)
        lay = QVBoxLayout(self)
        self.title = QLabel(title)
        f = QFont()
        f.setPointSize(22)
        f.setBold(True)
        self.title.setFont(f)
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.title)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setMinimumHeight(26)
        lay.addWidget(self.bar)
        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setMinimumHeight(48)
        lay.addWidget(self.detail)
        self.elapsed = QLabel("")
        self.elapsed.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.elapsed)
        self.btn = QPushButton("Cancel")
        self.btn.setEnabled(cancellable)
        self.btn.clicked.connect(lambda: on_cancel() if on_cancel else None)
        lay.addWidget(self.btn)
        self.t0 = time.time()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(500)

    def _tick(self):
        s = int(time.time() - self.t0)
        self.elapsed.setText(f"{s // 60:02d}:{s % 60:02d}")

    def set_detail(self, text: str):
        if text.strip():
            self.detail.setText(text.strip()[-200:])

from .. import __version__
from ..geometry import Geometry
from ..materials import MaterialLibrary
from ..model import Model
from ..pipeline import RUNS
from .i18n import tr, set_language, get_language
from .view3d import View3D
from .workers import Worker
from . import panels
from . import cfd_panels


class TooltipsDialog(QDialog):
    """Help > Tooltips: every explainer of the application in one searchable list."""

    def __init__(self, win):
        super().__init__(win)
        from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem, QTextEdit, QLineEdit, QSplitter, QHBoxLayout
        self.setWindowTitle(tr("Tooltips..."))
        self.resize(1000, 640)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(tr("Right-click any control for its explanation. This list has them all.")))
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("Search"))
        self.search.textChanged.connect(self._fill)
        lay.addWidget(self.search)
        split = QSplitter()
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([tr("Panel / control")])
        self.tree.currentItemChanged.connect(self._pick)
        split.addWidget(self.tree)
        self.text = QTextEdit()
        self.text.setReadOnly(True)
        split.addWidget(self.text)
        split.setSizes([380, 620])
        lay.addWidget(split)
        self.entries = win.collect_tooltips()
        self._fill()

    def _fill(self, *_):
        from PySide6.QtWidgets import QTreeWidgetItem
        q = self.search.text().strip().lower()
        self.tree.clear()
        groups: dict[str, "QTreeWidgetItem"] = {}
        for page, control, text in self.entries:
            if q and q not in control.lower() and q not in text.lower() and q not in page.lower():
                continue
            g = groups.get(page)
            if g is None:
                g = QTreeWidgetItem([page])
                groups[page] = g
                self.tree.addTopLevelItem(g)
            it = QTreeWidgetItem([control])
            it.setData(0, Qt.ItemDataRole.UserRole, text)
            g.addChild(it)
        self.tree.expandAll()

    def _pick(self, cur, _prev):
        if cur is None:
            return
        txt = cur.data(0, Qt.ItemDataRole.UserRole)
        self.text.setPlainText(txt if txt else "")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings("Skylance", APP_NAME)
        set_language(self.settings.value("language", "en"))
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.resize(1500, 950)
        self.geom: Geometry | None = None
        self.mesh = None
        self.model = Model()
        self.lib = MaterialLibrary()
        self.results = {}
        self.runs: list[dict] = []
        self.project_path: Path | None = None
        self.worker: Worker | None = None
        self.busy: BusyDialog | None = None
        self.active_picker = None
        # flow studies (cfd.study.CFDStudy) and what belongs to them, keyed by study name
        self.cfd_studies: list = []
        self.cfd_current = None
        self.cfd_meshes: dict = {}
        self.cfd_results: dict = {}
        self.cfd_plans: dict = {}
        self.study_mode = "fem"

        self.view = View3D(self)
        self.setCentralWidget(self.view)
        self.view.face_clicked.connect(self._face_clicked)
        try:
            from ..geometry import ensure_gmsh
            ensure_gmsh()                 # on the main thread, before any worker needs it
        except Exception as e:  # noqa: BLE001
            print(f"gmsh init: {e}")

        self.toolbox = QToolBox()
        self.panels = {
            "parts": panels.PartsPanel(self), "mesh": panels.MeshPanel(self), "interfaces": panels.InterfacesPanel(self),
            "constraints": panels.ConstraintsPanel(self), "masses": panels.MassesPanel(self),
            "fasteners": panels.FastenersPanel(self),
            "loads": panels.LoadCasesPanel(self), "solve": panels.SolvePanel(self), "results": panels.ResultsPanel(self),
        }
        pages = (("parts", "Parts", "Assign materials and target safety factors; rename or hide parts."),
                 ("mesh", "Mesh", "Element size and mesh generation."),
                 ("interfaces", "Interfaces", "Where parts touch: bonded, contact or ignored."),
                 ("constraints", "Constraints", "Faces held by the outside world."),
                 ("masses", "Point masses", "Non-structural masses felt in every load case."),
                 ("fasteners", "Fasteners", "Screws, rivets, pins, glue, welds between two faces, with allowables."),
                 ("loads", "Load cases", "Acceleration fields plus forces, masses and pressures per case."),
                 ("solve", "Solve", "Solver settings and run."),
                 ("results", "Results", "Contours, per-part and per-fastener checks, report."))
        for i, (key, title, hint) in enumerate(pages):
            self.toolbox.addItem(self.panels[key], tr(title))
            self.toolbox.setItemToolTip(i, tr(hint))
        # the flow study has its own set of pages
        self.cfd_toolbox = QToolBox()
        self.cfd_panels = {"flow_setup": cfd_panels.FlowSetupPanel(self), "flow_solve": cfd_panels.FlowSolvePanel(self),
                           "flow_results": cfd_panels.FlowResultsPanel(self)}
        cpages = (("flow_setup", "Flow set-up", "Body, free stream, domain and mesh of a flow study."),
                  ("flow_solve", "Flow solve", "Run SU2 with a live convergence monitor."),
                  ("flow_results", "Flow results", "Forces, checks, contours, cut planes, hand-over to a structural load case."))
        for i, (key, title, hint) in enumerate(cpages):
            self.cfd_toolbox.addItem(self.cfd_panels[key], tr(title))
            self.cfd_toolbox.setItemToolTip(i, tr(hint))
        # study switch above the pages, Fusion style: one project, two kinds of study
        side = QWidget()
        slay = QVBoxLayout(side)
        slay.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.addWidget(QLabel(tr("Study")))
        self.study_buttons = QButtonGroup(self)
        self.study_buttons.setExclusive(True)
        for key, title, hint in (("fem", "Structure (FEM)", "Stresses, deflections and safety factors of the assembly "
                                                             "under accelerations, forces, pressures and flow loads."),
                                 ("cfd", "Flow (CFD)", "Air flow around a body: forces, surface pressures, y+, cut planes. "
                                                       "The pressures become a load of the structural study.")):
            b = QPushButton(tr(title))
            b.setCheckable(True)
            b.setToolTip(tr(hint))
            b.setChecked(key == "fem")
            b.clicked.connect(lambda _, k=key: self.set_study_mode(k))
            self.study_buttons.addButton(b)
            bar.addWidget(b)
        bar.addStretch()
        slay.addLayout(bar)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.toolbox)
        self.stack.addWidget(self.cfd_toolbox)
        slay.addWidget(self.stack, 1)
        dock = QDockWidget("", self)
        dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        dock.setWidget(side)
        dock.setMinimumWidth(620)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)

        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setMaximumBlockCount(5000)
        ldock = QDockWidget(tr("Log"), self)
        ldock.setWidget(self.logbox)
        ldock.setMaximumHeight(180)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, ldock)

        self._menus()
        self.statusBar().showMessage(tr("Ready"))

    # ------------------------------------------------------------------ menus
    def _menus(self):
        m = self.menuBar().addMenu(tr("File"))
        a = QAction(tr("Open STEP..."), self)
        a.setShortcut(QKeySequence.StandardKey.Open)
        a.triggered.connect(self.open_step)
        m.addAction(a)
        a = QAction(tr("Open project..."), self)
        a.triggered.connect(self.open_project)
        m.addAction(a)
        a = QAction(tr("Save project"), self)
        a.setShortcut(QKeySequence.StandardKey.Save)
        a.triggered.connect(self.save_project)
        m.addAction(a)
        a = QAction(tr("Save project as..."), self)
        a.triggered.connect(lambda: self.save_project(True))
        m.addAction(a)
        m.addSeparator()
        a = QAction(tr("Quit"), self)
        a.triggered.connect(self.close)
        m.addAction(a)

        v = self.menuBar().addMenu(tr("View"))
        a = QAction(tr("Reset camera"), self)
        a.triggered.connect(self.view.reset_camera)
        v.addAction(a)
        a = QAction(tr("Show mesh edges"), self, checkable=True)
        a.toggled.connect(self.view.set_show_edges)
        v.addAction(a)
        a = QAction(tr("Transparent parts"), self, checkable=True)
        a.toggled.connect(lambda on: self.view.set_opacity(0.4 if on else 1.0))
        v.addAction(a)
        a = QAction(tr("Show all parts"), self)
        a.triggered.connect(self._show_all)
        v.addAction(a)
        a = QAction(tr("Show results in 3D view"), self, checkable=True)
        a.setChecked(True)
        a.toggled.connect(lambda on: self.panels["results"].show_cb.setChecked(on))
        v.addAction(a)
        self.act_ann = QAction(tr("Show constraints and loads"), self, checkable=True)
        self.act_ann.setChecked(True)
        self.act_ann.toggled.connect(self.set_annotations_visible)
        v.addAction(self.act_ann)
        lm = v.addMenu(tr("Language"))
        for code, name in (("en", "English"), ("de", "Deutsch")):
            a = QAction(name, self, checkable=True)
            a.setChecked(get_language() == code)
            a.triggered.connect(lambda _, c=code: self._set_language(c))
            lm.addAction(a)

        h = self.menuBar().addMenu(tr("Help"))
        a = QAction(tr("Analysis types..."), self)
        a.triggered.connect(self._show_levels)
        h.addAction(a)
        a = QAction(tr("Tooltips..."), self)
        a.triggered.connect(self.show_tooltips_dialog)
        h.addAction(a)
        a = QAction(tr("Flow guide..."), self)
        a.setShortcut(QKeySequence("F1"))
        a.triggered.connect(lambda: self.show_flow_guide())
        h.addAction(a)
        from .flow_guide import RUN_CHECK_KEY
        self.act_run_check = QAction(tr("Explain every flow run before it starts"), self, checkable=True)
        self.act_run_check.setChecked(self.settings.value(RUN_CHECK_KEY, True, type=bool))
        self.act_run_check.toggled.connect(lambda on: self.settings.setValue(RUN_CHECK_KEY, bool(on)))
        h.aboutToShow.connect(lambda: self.act_run_check.setChecked(self.settings.value(RUN_CHECK_KEY, True, type=bool)))
        h.addAction(self.act_run_check)
        a = QAction(tr("About"), self)
        a.triggered.connect(lambda: QMessageBox.information(
            self, APP_NAME, f"{APP_NAME} {__version__}\n\nStructure: gmsh + CalculiX 2.23 (linear static and frictional "
                            f"contact of assemblies under accelerations, forces, pressures and flow loads).\n"
                            f"Flow: gmsh + SU2 8.5.0 (steady RANS and inviscid, incompressible to transonic, surface pressures "
                            f"mapped onto the structure).\npyvista + PySide6. Internal tool, all components open source."))
        h.addAction(a)

    def collect_tooltips(self) -> list[tuple[str, str, str]]:
        """(page, control, text) for every tooltip in the side panels and menus."""
        out, seen = [], set()
        for box in (self.toolbox, self.cfd_toolbox):
            for i in range(box.count()):
                page, title = box.widget(i), box.itemText(i)
                if page.toolTip().strip():
                    out.append((title, title, page.toolTip().strip()))
                for w in page.findChildren(QWidget):
                    txt = w.toolTip().strip()
                    if not txt:
                        continue
                    key = (title, control_label(w), txt)
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(key)
        return out

    # ------------------------------------------------------------ studies
    def set_study_mode(self, mode: str):
        """Switch the side pages and the 3D view between the structural and the flow study."""
        self.study_mode = mode
        self.stack.setCurrentIndex(0 if mode == "fem" else 1)
        for b in self.study_buttons.buttons():
            b.setChecked((b.text() == tr("Structure (FEM)")) == (mode == "fem"))
        if mode == "cfd":
            self.view.show_cfd(True)
            self.view.set_annotations_visible(False)
            if self.cfd_current is None and not self.cfd_studies:
                self.cfd_panels["flow_setup"]._add()
        else:
            self.view.show_cfd(False)
            self.view.set_annotations_visible(getattr(self, "act_ann", None) is None or self.act_ann.isChecked())
            if self.results and self.panels["results"].show_cb.isChecked():
                self.panels["results"].show()

    def cfd_study_changed(self):
        """A study was added, removed, renamed or selected."""
        self.cfd_panels["flow_solve"].sync()
        self.cfd_panels["flow_results"].refresh()
        self.panels["loads"].refresh_cfd_list()
        self.sync_cfd_to_model()

    def cfd_workdir(self, study) -> Path:
        from cfd.study import safe_name
        if self.model.step_path:
            stem = Path(self.model.step_path).stem
        elif study is not None and study.body_step:
            stem = Path(study.body_step).stem
        else:
            stem = "untitled"
        return RUNS / stem / "cfd" / safe_name(study.name)

    def cfd_rate(self) -> float:
        from cfd.pipeline import DEFAULT_RATE
        try:
            return float(self.settings.value("cfd_rate", DEFAULT_RATE))
        except (TypeError, ValueError):
            return DEFAULT_RATE

    def sync_cfd_to_model(self):
        self.model.cfd_studies = [s.to_dict() for s in self.cfd_studies]

    def load_cfd_from_model(self):
        from cfd.study import CFDStudy
        self.cfd_studies = [CFDStudy.from_dict(d) for d in self.model.cfd_studies]
        self.cfd_current = self.cfd_studies[0] if self.cfd_studies else None
        self.cfd_meshes.clear()
        self.cfd_results.clear()
        self.cfd_plans.clear()
        # results of earlier runs come back from their folders
        from cfd.pipeline import load_results
        for s in self.cfd_studies:
            d = Path(s.result_dir) if s.result_dir else self.cfd_workdir(s)
            try:
                res = load_results(d)
            except Exception as e:  # noqa: BLE001
                self.log(f"flow study {s.name}: saved result unreadable ({e})")
                res = None
            if res is not None:
                res.workdir = str(d)
                self.cfd_results[s.name] = res
        self.cfd_panels["flow_setup"].refresh()
        self.cfd_study_changed()

    def show_flow_guide(self, key: str = "start"):
        from .flow_guide import open_guide
        return open_guide(self, key)

    def show_tooltips_dialog(self):
        dlg = TooltipsDialog(self)
        dlg.show()
        return dlg

    def _show_levels(self):
        from ..model import LEVEL_EXPLANATION
        box = QMessageBox(self)
        box.setWindowTitle(tr("Analysis types..."))
        box.setIcon(QMessageBox.Icon.Information)
        box.setText(tr("The analysis type is chosen per load case in the Load cases table."))
        box.setInformativeText(tr(LEVEL_EXPLANATION))
        box.exec()

    def _set_language(self, code):
        self.settings.setValue("language", code)
        QMessageBox.information(self, APP_NAME, "Language changes after restart.\nSprache wird nach Neustart geändert.")

    # ---------------------------------------------------------------- helpers
    def log(self, text: str):
        self.logbox.appendPlainText(str(text))
        try:
            print(text)          # mirrored into runs/cfem.log by _setup_logging
        except Exception:
            pass

    def status(self, text: str):
        self.statusBar().showMessage(text)

    def warn(self, text: str):
        QMessageBox.warning(self, tr("Error"), text)

    def current_pick_faces(self):
        p = self.active_picker
        return p.current.face_tags if (p and p.current) else []

    def _face_clicked(self, ftag, ptag):
        if self.active_picker is not None:
            self.active_picker.on_face(ftag, ptag)
        self.status(f"F{ftag} ({self.geom.faces[ftag].kind}) of {self.geom.part_by_tag[ptag].name}")

    def _show_all(self):
        self.view.hidden_parts.clear()
        self.view._apply_visibility()
        self.view.plotter.render()
        self.panels["parts"].refresh()

    @property
    def workdir(self) -> Path:
        stem = Path(self.model.step_path).stem if self.model.step_path else "untitled"
        return RUNS / stem

    def start_worker(self, fn, *args, on_done=None, on_log=None, on_progress=None, title: str = "Working...",
                     cancellable=False, **kwargs):
        if self.worker is not None and self.worker.isRunning():
            self.warn("A task is already running")
            return
        self.status(title)
        self._worker_busy = True          # cleared only after the completion slots have run
        self.worker = Worker(fn, *args, **kwargs)
        self.worker.log.connect(self.log)
        if on_log:
            self.worker.log.connect(on_log)
        if on_progress:
            self.worker.progress.connect(on_progress)
        # first of the completion slots: a message box opened by a later one must not find the busy window
        # still open (it closes inside the box's event loop and the box then stays unpainted)
        self.worker.done.connect(self._hide_busy)
        self.worker.failed.connect(self._hide_busy)
        if on_done:
            self.worker.done.connect(on_done)
        self.worker.failed.connect(self._worker_failed)
        self.worker.done.connect(self._close_busy)
        self.worker.failed.connect(self._close_busy)
        if "--batch" not in sys.argv:
            self.busy = BusyDialog(self, title, cancellable, on_cancel=self._cancel_worker)
            self.worker.log.connect(self.busy.set_detail)
            self.busy.show()
        self.worker.start()

    def run_blocking(self, label: str, fn, *args, **kwargs):
        """Run `fn` on the GUI thread behind the busy window. Needed for anything
        that renders with VTK (report plots): a second OpenGL context in a worker
        thread deadlocks against the interactive view."""
        busy = None
        if "--batch" not in sys.argv:
            busy = BusyDialog(self, label, False)
            busy.show()
        self.status(label)
        QApplication.processEvents()
        try:
            return fn(*args, **kwargs)
        finally:
            if busy is not None:
                busy.timer.stop()
                busy.close()

    def _cancel_worker(self):
        from .. import ccx_runner
        ccx_runner.cancel()
        try:
            from cfd import su2_runner
            su2_runner.cancel()
        except Exception:
            pass
        self.log("cancel requested")

    def _hide_busy(self, *_):
        if self.busy is not None:
            self.busy.timer.stop()
            self.busy.close()
            self.busy = None

    def _close_busy(self, *_):
        # connected after on_done, so by now the result has been handled
        self._worker_busy = False
        if self.busy is not None:
            self.busy.timer.stop()
            self.busy.close()
            self.busy = None

    @property
    def worker_idle(self) -> bool:
        return not getattr(self, "_worker_busy", False)

    def _worker_failed(self, msg):
        self.log(msg)
        self.status(tr("Error"))
        lines = [l.strip() for l in (msg or "").splitlines() if l.strip() and not l.strip().startswith(("File ", "Traceback"))]
        # the worker puts the exception text first, then the traceback: show that first line (the
        # diagnosis), and the last line when it adds something (a solver's own last words)
        text = lines[0] if lines else "failed"
        if len(lines) > 1 and lines[-1] != text and not lines[-1].startswith(("RuntimeError", "Exception")) \
                and len(text) < 400:
            text += "\n" + lines[-1]
        text = text[:900] + "\n\n" + tr("See the Log pane for details.")
        # not from inside this slot: the busy window is still open and closes while the box's own event
        # loop runs, which left the box unpainted (an empty white window, 2026-11-12)
        QTimer.singleShot(0, lambda: QMessageBox.critical(self, tr("Error"), text))

    def add_run(self, results: dict, label: str | None = None):
        n = len(self.runs) + 1
        label = label or f"run {n}  {dt.datetime.now().strftime('%H:%M:%S')}  ({', '.join(results)})"
        self.runs.append(dict(label=label, results=dict(results), time=dt.datetime.now()))
        self.results = dict(results)
        self.log(f"stored {label}")

    def load_saved_results(self):
        """Results solved earlier (app or batch runner) from the run folder, into a run."""
        if self.geom is None or self.mesh is None:
            self.warn(tr("Mesh first"))
            return
        from .workers import load_saved_job
        self.start_worker(load_saved_job, self.model, self.geom, self.mesh, self.lib,
                          on_done=self._saved_loaded, title=tr("Loading saved results..."))

    def _saved_loaded(self, results: dict):
        self.add_run(results, label=f"saved  {dt.datetime.now().strftime('%H:%M:%S')}  ({', '.join(results)})")
        self.panels["results"].refresh()
        self.toolbox.setCurrentWidget(self.panels["results"])
        self.status(tr("Done"))

    # ------------------------------------------------------------------ files
    def open_step(self, path: str | None = None):
        if not path:
            start = self.settings.value("last_dir", str(Path.home()))
            path, _ = QFileDialog.getOpenFileName(self, tr("Open STEP..."), start, "STEP (*.step *.stp *.STEP *.STP)")
        if not path:
            return
        self.settings.setValue("last_dir", str(Path(path).parent))
        self.load_geometry(path, keep_model=False)

    def load_geometry(self, path: str, keep_model: bool):
        self.status("Loading geometry...")
        QApplication.processEvents()
        try:
            self.geom = Geometry().load(path)
        except Exception as e:
            self.warn(f"Could not read STEP:\n{e}")
            return
        self.mesh = None
        self.results.clear()
        self.runs.clear()
        if not keep_model:
            keep_cfd = self.model.cfd_studies        # flow studies made before the STEP was opened stay
            self.model = Model(step_path=str(path))
            self.model.cfd_studies = keep_cfd
            # default: plain 1 g gravity, nothing else
            self.model.load_cases.append(__import__("cfem.model", fromlist=["LoadCase"]).LoadCase(
                "gravity_1g", [0, 0, -1], 0.0, True, [0, 0, -1], 1))
            # sensible first mesh size: ~1/80 of the model diagonal, between 1 and 20 mm;
            # min size 1/5 of that so curvature refinement on threads/fillets stays bounded
            self.model.mesh_size_max = float(min(max(self.geom.size / 80, 1e-3), 20e-3))
            self.model.mesh_size_min = self.model.mesh_size_max / 5
            self.model.curvature_nodes = 12
        self.model.step_path = str(path)
        self.log(self.geom.summary())
        self.view.clear_all()
        self.view.hidden_parts.clear()
        self.refresh_all()
        if keep_model:
            self.load_cfd_from_model()
        else:
            self.sync_cfd_to_model()
        # a quick coarse mesh so the parts are visible and pickable at once
        self.panels["mesh"].generate()

    def set_mesh(self, mesh):
        self.mesh = mesh
        self.results.clear()
        self.view.set_model(self.geom, mesh)
        self.log(f"mesh: {mesh.summary()}")
        from ..pipeline import apply_dropped
        if apply_dropped(self.model, mesh, log=self.log):
            self.panels["parts"].refresh()
            self.warn("Some parts could not be meshed and were unticked; see the Log pane.")
        self.refresh_annotations()

    def set_annotations_visible(self, on: bool):
        """One switch, two controls: the View menu action and the Results checkbox."""
        on = bool(on)
        for w in (self.act_ann, self.panels["results"].ann_cb):
            w.blockSignals(True)
            w.setChecked(on)
            w.blockSignals(False)
        self.view.set_annotations_visible(on)

    def refresh_annotations(self, case_name: str | None = None):
        """Redraw constraints, masses and the loads of one load case in the 3D view."""
        if self.geom is None or self.mesh is None:
            self.view.set_annotations(None)
            return
        lc = None
        if case_name:
            lc = next((l for l in self.model.load_cases if l.name == case_name), None)
        if lc is None:
            lc = getattr(self.panels["loads"], "current_case", None) or (self.model.load_cases[0] if self.model.load_cases else None)
        from . import annotations
        try:
            self.view.set_annotations(annotations.build(self.model, self.geom, self.mesh, lc))
        except Exception as e:  # drawing aids must never break the workflow
            self.log(f"annotations: {e}")

    def refresh_all(self):
        for key in ("parts", "interfaces", "constraints", "masses", "fasteners", "loads", "results"):
            self.panels[key].refresh()
        self.panels["mesh"].sync()
        self.panels["solve"].sync()
        self.cfd_panels["flow_setup"].refresh()
        self.cfd_panels["flow_solve"].sync()
        self.cfd_panels["flow_results"].refresh()

    def save_project(self, ask=False):
        if self.geom is None and not self.cfd_studies:
            self.warn(tr("No geometry loaded"))
            return
        if ask or self.project_path is None:
            if self.project_path:
                start = str(self.project_path)
            elif self.model.step_path:
                start = str(Path(self.model.step_path).with_suffix(".skycae.json"))
            elif self.cfd_current is not None and self.cfd_current.body_step:
                start = str(Path(self.cfd_current.body_step).with_suffix(".skycae.json"))
            else:
                start = str(Path.home() / "project.skycae.json")
            path, _ = QFileDialog.getSaveFileName(self, tr("Save project as..."), start,
                                                  "SKY-CAE project (*.skycae.json *.cfem.json)")
            if not path:
                return
            self.project_path = Path(path)
        self.panels["solve"].apply()
        self.panels["loads"].apply_down()
        self.cfd_panels["flow_setup"].apply()
        self.sync_cfd_to_model()
        self.model.save(self.project_path)
        self.status(tr("Project saved"))
        self.log(f"saved {self.project_path}")

    def open_project(self, path: str | None = None):
        if not path:
            start = self.settings.value("last_dir", str(Path.home()))
            path, _ = QFileDialog.getOpenFileName(self, tr("Open project..."), start,
                                                  "SKY-CAE project (*.skycae.json *.cfem.json)")
        if not path:
            return
        self.project_path = Path(path)
        self.settings.setValue("last_dir", str(self.project_path.parent))
        self.model = Model.load(path)
        # flow bodies saved next to a moved project are found by name too
        for d in self.model.cfd_studies:
            b = d.get("body_step", "")
            if b and not Path(b).exists() and (self.project_path.parent / Path(b).name).exists():
                d["body_step"] = str(self.project_path.parent / Path(b).name)
        if not self.model.step_path:
            # a flow-only project
            self.geom, self.mesh = None, None
            self.results.clear()
            self.runs.clear()
            self.view.clear_all()
            self.refresh_all()
            self.load_cfd_from_model()
            self.set_study_mode("cfd")
            if self.view.cfd_actors:                 # the scene was prepared before the flow view existed: frame it now
                self.view.plotter.reset_camera()
                self.view.plotter.render()
            self.log(f"opened {path}")
            return
        step = Path(self.model.step_path)
        if not step.exists():
            alt = self.project_path.parent / step.name
            if alt.exists():
                step = alt
            else:
                self.warn(f"STEP file not found: {step}")
                return
        self.load_geometry(str(step), keep_model=True)
        self.log(f"opened {path}")


def _setup_logging():
    """Frozen app has no console: mirror stdout/stderr and exceptions to runs/skycae.log."""
    import traceback
    from ..paths import runs_dir, is_frozen
    try:
        runs_dir().mkdir(parents=True, exist_ok=True)
        logfile = open(runs_dir() / "skycae.log", "a", encoding="utf-8", buffering=1)
    except Exception:
        return

    class Tee:
        def __init__(self, *streams):
            self.streams = [s for s in streams if s is not None]

        def write(self, s):
            for st in self.streams:
                try:
                    st.write(s)
                except Exception:
                    pass

        def flush(self):
            for st in self.streams:
                try:
                    st.flush()
                except Exception:
                    pass

    sys.stdout = Tee(None if is_frozen() else sys.__stdout__, logfile)
    sys.stderr = Tee(None if is_frozen() else sys.__stderr__, logfile)

    def hook(t, v, tb):
        logfile.write("".join(traceback.format_exception(t, v, tb)))
        logfile.flush()
    sys.excepthook = hook
    print(f"--- {APP_NAME} {__version__} start, frozen={is_frozen()}, argv={sys.argv[1:]}")


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    _setup_logging()
    app = QApplication.instance() or QApplication(sys.argv)
    # Windows dark mode paints message boxes white but keeps the light text: pin both
    app.setStyleSheet("QMessageBox { background-color: #ffffff; } QMessageBox QLabel { color: #202020; } "
                      "QMessageBox QPushButton { color: #202020; background-color: #f0f0f0; padding: 4px 14px; }")
    app._hover_tips = HoverTips(app)
    win = MainWindow()
    win.show()
    shot = None
    for i, a in enumerate(argv):
        if a == "--screenshot" and i + 1 < len(argv):
            shot = argv[i + 1]
    batch = "--batch" in argv
    files = [a for a in argv if a.lower().endswith((".step", ".stp"))]
    projects = [a for a in argv if a.lower().endswith(".json")]
    if projects:
        QTimer.singleShot(200, lambda: win.open_project(projects[0]))
    elif files:
        QTimer.singleShot(200, lambda: win.open_step(files[0]))
    if shot and not batch:
        def grab():
            win.grab().save(shot)
            app.quit()
        QTimer.singleShot(9000, grab)
    if batch and projects:
        # open -> (coarse mesh) -> mesh at project settings -> solve all -> report -> quit
        state = {"step": 0}
        exit_code = {"code": 1}

        def idle():
            # the thread may be finished before its queued done-signal ran: wait for the handler
            return win.worker_idle and (win.worker is None or not win.worker.isRunning())

        def tick():
            if not idle():
                return
            s = state["step"]
            if s == 0:
                state["step"] = 1
                win.panels["mesh"].generate()
            elif s == 1:
                state["step"] = 2
                win.panels["solve"].run(None)
            elif s == 2:
                if not win.results:
                    win.log("batch: no results, aborting")
                    app.quit()
                    return
                state["step"] = 3
                win.panels["results"].report()
            elif s == 3:
                state["step"] = 4
                if shot:
                    win.grab().save(shot)
                worst = max((r.worst_status for r in win.results.values()), default=0)
                win.log(f"batch: finished, worst status {worst}")
                exit_code["code"] = 0
                timer.stop()
                app.quit()

        timer = QTimer()
        timer.timeout.connect(tick)
        QTimer.singleShot(1500, lambda: timer.start(500))
        rc = app.exec()
        return exit_code["code"] if rc == 0 else rc
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
