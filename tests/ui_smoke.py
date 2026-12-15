"""Drive the GUI through a complete analysis without a mouse.
Produces runs/ui_smoke_setup.png, runs/ui_smoke_results.png and a report."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication, QLabel     # noqa: E402
from PySide6.QtCore import QEventLoop, QTimer, Qt      # noqa: E402

from cfem.ui.main import MainWindow, HoverTips         # noqa: E402

STEP = ROOT / "runs" / "bench_two_part" / "split_gap.step"
L, H = 0.200, 0.010


def wait(win, timeout=600):
    """Pump events until the current worker is finished and its slots ran."""
    t0 = time.time()
    app = QApplication.instance()
    while (win.worker is not None and win.worker.isRunning()) or not win.worker_idle:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        time.sleep(0.05)
        if time.time() - t0 > timeout:
            raise TimeoutError("worker did not finish")
    for _ in range(20):
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        time.sleep(0.02)


def rp_runs(win) -> int:
    return win.panels["results"].run.count()


def _actor_names(self):
    return list(self.view.plotter.renderer.actors.keys())


from cfem.ui.main import MainWindow as _MW          # noqa: E402
_MW.plotter_actor_names = _actor_names
import numpy as np                                   # noqa: E402


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app._hover_tips = HoverTips(app)
    win = MainWindow()
    win.show()
    app.processEvents()
    checks = []

    if not STEP.exists():                # self-contained: build the two-part beam ourselves
        sys.path.insert(0, str(ROOT / "benchmarks"))
        from two_part import make_split_beam
        STEP.parent.mkdir(parents=True, exist_ok=True)
        make_split_beam(STEP, 0.1)
    win.open_step(str(STEP))            # loads + coarse mesh
    wait(win)
    checks.append(("geometry loaded", win.geom is not None and len(win.geom.parts) == 2))
    checks.append(("mesh generated", win.mesh is not None))

    # mesh finer
    mp = win.panels["mesh"]
    mp.smax.setValue(3.0)
    mp.generate()
    wait(win)
    checks.append(("remeshed", win.mesh is not None and win.mesh.n_nodes > 5000))

    # interfaces
    ip = win.panels["interfaces"]
    ip.gap.setValue(0.3)
    ip.detect()
    wait(win)
    checks.append(("one interface", len(win.model.interfaces) == 1))
    win.toolbox.setCurrentWidget(ip)
    ip.table.selectRow(0)
    app.processEvents()

    # constraint via picking
    cp = win.panels["constraints"]
    win.toolbox.setCurrentWidget(cp)
    cp._add()
    root = win.geom.face_at([0, 0, 0], win.geom.parts[0].tag)
    cp.btn_pick.setChecked(True)
    win.view.face_clicked.emit(root.tag, win.geom.parts[0].tag)
    cp.btn_pick.setChecked(False)
    checks.append(("constraint has root face", win.model.constraints[0].face_tags == [root.tag]))
    checks.append(("constraint drawn in 3D", any(a is not None for a in win.view.ann_actors)
                   and any("con_" in str(k) for k in win.plotter_actor_names())))
    checks.append(("default case is 1 g gravity", abs(np.linalg.norm(win.model.load_cases[0].g_vector()) - 1.0) < 1e-9
                   and win.model.load_cases[0].g_vector()[2] < 0))
    # a resting support (compression-only) on the top face of the tip part: under the -y load the
    # beam moves away from it, so the support must open and carry nothing
    from cfem.ui.annotations import RESTING_COLOR
    cp._add()
    cp.kind.setCurrentIndex(cp.kind.findData("resting"))
    cp.friction.setValue(0.25)
    top2 = win.geom.face_at([0.15, H / 2, 0], win.geom.parts[1].tag)
    cp.btn_pick.setChecked(True)
    win.view.face_clicked.emit(top2.tag, win.geom.parts[1].tag)
    cp.btn_pick.setChecked(False)
    rest = win.model.constraints[1]
    checks.append(("resting constraint defined", rest.kind == "resting" and abs(rest.friction - 0.25) < 1e-9
                   and rest.face_tags == [top2.tag] and not cp.dofs[0].isEnabled() and cp.friction.isEnabled()))
    prims = win.view.ann_prims or {"faces": []}
    checks.append(("resting face drawn in its own colour", any(f["color"] == RESTING_COLOR and f["name"] == f"con_{rest.name}"
                                                               for f in prims["faces"])))
    win.grab().save(str(ROOT / "runs" / "ui_smoke_setup.png"))

    # point mass on the tip
    mp2 = win.panels["masses"]
    mp2._add()
    mp2.mass.setValue(0.5)
    tip = win.geom.face_at([L, 0, 0], win.geom.parts[1].tag)
    mp2.btn_pick.setChecked(True)
    win.view.face_clicked.emit(tip.tag, win.geom.parts[1].tag)
    mp2.btn_pick.setChecked(False)
    mp2._use_centre()
    pm = win.model.point_masses[0]
    checks.append(("point mass at tip", abs(pm.location[0] - L) < 1e-6 and pm.mass == 0.5))

    # load case: 50 g in -y, no 1 g down, plus a 100 N force on the tip through the loads UI
    lp = win.panels["loads"]
    lc = win.model.load_cases[0]
    lc.name, lc.g_direction, lc.g_amplitude, lc.add_1g_down = "lat50g", [0, -1, 0], 50.0, False
    lp.refresh()
    lp.table.selectRow(0)
    app.processEvents()
    lp._add_load()
    lp.l_kind.setCurrentIndex(0)
    lp.l_dir.spins[0].setValue(0.0)
    lp.l_dir.spins[1].setValue(-1.0)
    lp.l_dir.spins[2].setValue(0.0)
    lp.l_mag.setValue(100.0)
    lp.btn_pick.setChecked(True)
    win.view.face_clicked.emit(tip.tag, win.geom.parts[1].tag)
    lp.btn_pick.setChecked(False)
    ld = lc.loads[0]
    checks.append(("face load defined", ld.kind == "force" and ld.face_tags == [tip.tag]
                   and abs(ld.vector[1] + 100.0) < 1e-9 and abs(ld.vector[0]) < 1e-9))
    checks.append(("total g shown", "50.00 g" in lp.table.item(0, 7).text()))
    # a mass load with its own direction (+x) and a pressure acting as a traction along +x
    lp._add_load()
    lp.l_kind.setCurrentIndex(1)
    lp.l_mass.setValue(1.0)
    lp.l_dir_auto.setChecked(False)
    lp.l_dir.spins[0].setValue(1.0)
    lp.l_dir.spins[1].setValue(0.0)
    lp.l_dir.spins[2].setValue(0.0)
    lp.btn_pick.setChecked(True)
    win.view.face_clicked.emit(tip.tag, win.geom.parts[1].tag)
    lp.btn_pick.setChecked(False)
    lp._add_load()
    lp.l_kind.setCurrentIndex(2)
    lp.l_press.setValue(0.1)            # MPa
    lp.l_dir_auto.setChecked(False)
    lp.l_dir.spins[0].setValue(1.0)
    lp.l_dir.spins[1].setValue(0.0)
    lp.l_dir.spins[2].setValue(0.0)
    lp.btn_pick.setChecked(True)
    win.view.face_clicked.emit(tip.tag, win.geom.parts[1].tag)
    lp.btn_pick.setChecked(False)
    checks.append(("directed loads defined", lc.loads[1].direction == [1.0, 0.0, 0.0] and lc.loads[2].is_directional_pressure))

    # glue fastener on the interface faces through the fasteners UI
    fp = win.panels["fasteners"]
    fp._add()
    fp.preset.setCurrentIndex(fp.preset.findData("Epoxy 2K (structural)"))
    itf = win.model.interfaces[0]
    fp.btn_a.setChecked(True)
    win.view.face_clicked.emit(itf.face_a, win.geom.faces[itf.face_a].part_tag)
    fp.btn_b.setChecked(True)
    win.view.face_clicked.emit(itf.face_b, win.geom.faces[itf.face_b].part_tag)
    fp.btn_b.setChecked(False)
    fs = win.model.fasteners[0]
    checks.append(("glue fastener defined", fs.kind == "glue" and fs.face_a == itf.face_a and fs.face_b == itf.face_b
                   and fs.allow_shear_stress == 15e6))

    # save project
    win.project_path = ROOT / "runs" / "ui_smoke.cfem.json"
    win.save_project()
    checks.append(("project saved", win.project_path.exists()))

    # solve
    sp = win.panels["solve"]
    sp.run(None)
    wait(win)
    checks.append(("results present", "lat50g" in win.results))
    res = win.results.get("lat50g")
    if res:
        checks.append(("deflection plausible", 6e-3 > res.max_disp > 1e-3))
        checks.append(("glue evaluated", len(res.fasteners) == 1 and res.fasteners[0].shear > 100))
    # the writer must have turned the directed mass into m*|a| along +x (1 kg * 50 g = 490.3 N)
    # and the traction into pressure * area along +x (0.1 MPa * 200 mm2 = 20 N); loads are nodal
    # forces on the tip face now, so the totals per direction are checked: x = 490.33 + 20,
    # y = -(0.5 kg point mass * 50 g) - 100 N face force = -345.17 N
    inp = (win.workdir / "lat50g.inp").read_text()
    cloads = inp.split("*CLOAD")[1].split("*NODE FILE")[0]
    tot = [0.0, 0.0, 0.0]
    for line in cloads.strip().splitlines():
        nid, dof, v = line.split(",")
        tot[int(dof) - 1] += float(v)
    print(f"    nodal load totals: {[round(t, 2) for t in tot]} N")
    checks.append(("directed mass and traction in inp", abs(tot[0] - 510.33) < 0.05 and abs(tot[1] + 345.17) < 0.05))
    # the resting support made the case nonlinear with a contact pair; it lifted off, so its ground carries nothing
    r1 = res.reactions.get("FIX1") if res else None
    print(f"    resting support reaction: {r1}")
    checks.append(("resting support in inp", "*CONTACT PAIR" in inp and "C3D15" in inp and "INC=" in inp))
    checks.append(("resting support lifted off", r1 is not None and np.linalg.norm(r1) < 5.0))
    app.processEvents()
    time.sleep(0.5)
    app.processEvents()
    names = win.plotter_actor_names()
    checks.append(("overlays in results view", any("ann_acc" in n for n in names) and any("ann_con_" in n for n in names)
                   and any("ann_ld_" in n for n in names) and any("ann_pm_" in n for n in names)))
    win.grab().save(str(ROOT / "runs" / "ui_smoke_results.png"))

    # iterate: change the tip mass, solve again -> second run in history; toggle results off/on
    mp2.mass.setValue(1.0)
    sp.run(None)
    wait(win)
    checks.append(("two runs in history", len(win.runs) == 2 and rp_runs(win) == 2))
    rp = win.panels["results"]
    rp.show_cb.setChecked(False)
    app.processEvents()
    checks.append(("results hidden", win.view.result_actor is None))
    rp.show_cb.setChecked(True)
    app.processEvents()
    checks.append(("results shown", win.view.result_actor is not None))
    rp.run.setCurrentIndex(1)       # older run
    app.processEvents()
    checks.append(("older run selectable", abs(win.results["lat50g"].max_disp - res.max_disp) < 1e-12))
    rp.run.setCurrentIndex(0)
    app.processEvents()
    # saved results: read back the .frd of the run folder into a new run
    n_runs = len(win.runs)
    win.load_saved_results()
    wait(win)
    saved = win.runs[-1] if len(win.runs) > n_runs else None
    checks.append(("saved results loaded", saved is not None and "lat50g" in saved["results"]
                   and abs(saved["results"]["lat50g"].max_disp - win.runs[-2]["results"]["lat50g"].max_disp) < 1e-12))
    rp.run.setCurrentIndex(0)
    app.processEvents()
    # overlays switch in Results, kept in step with the View menu
    rp.ann_cb.setChecked(False)
    app.processEvents()
    checks.append(("overlays hidden from Results", all(not a.GetVisibility() for a in win.view.ann_actors)
                   and not win.act_ann.isChecked()))
    win.act_ann.setChecked(True)
    app.processEvents()
    checks.append(("overlays back via View menu", all(a.GetVisibility() for a in win.view.ann_actors)
                   and rp.ann_cb.isChecked()))
    # right-click explainer popup and the Help list of all tooltips
    from PySide6.QtTest import QTest
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QCursor
    win.toolbox.setCurrentWidget(mp)           # the button must be on the visible page
    app.processEvents()
    QTest.qWait(200)
    QCursor.setPos(mp.btn.mapToGlobal(QPoint(10, 8)))
    QTest.mouseClick(mp.btn, Qt.MouseButton.RightButton, pos=QPoint(10, 8))
    app.processEvents()
    pop = app._hover_tips.popup
    popup_open = app._hover_tips.popup_open()
    popup_text = pop.findChildren(QLabel)[1].text() if popup_open else ""
    QTest.keyClick(win, Qt.Key.Key_Escape)
    app.processEvents()
    closed = not app._hover_tips.popup_open()
    print(f"    popup open={popup_open} text={popup_text[:30]!r} closed_after_esc={closed} "
          f"under_cursor={type(app.widgetAt(QCursor.pos())).__name__}")
    checks.append(("right-click popup", popup_open and "Quadratic" in popup_text and closed))
    dlg = win.show_tooltips_dialog()
    app.processEvents()
    n_all = dlg.tree.topLevelItemCount()
    dlg.search.setText("friction")
    app.processEvents()
    n_hit = sum(dlg.tree.topLevelItem(i).childCount() for i in range(dlg.tree.topLevelItemCount()))
    checks.append(("tooltips dialog", len(dlg.entries) > 40 and n_all >= 8 and n_hit >= 1))
    dlg.close()

    # report
    rp.report()
    wait(win)
    html = win.workdir / "report" / "report.html"
    pdf = html.with_suffix(".pdf")
    checks.append(("report html", html.exists()))
    checks.append(("report pdf", pdf.exists() and pdf.stat().st_size > 10000))

    # reopen project
    win.open_project(str(win.project_path))
    wait(win)
    checks.append(("project reopened", len(win.model.constraints) == 2 and len(win.model.point_masses) == 1
                   and win.model.constraints[1].kind == "resting" and abs(win.model.constraints[1].friction - 0.25) < 1e-9))

    ok = all(c[1] for c in checks)
    for name, good in checks:
        print(f"  {'pass' if good else 'FAIL'}  {name}")
    print("UI SMOKE", "PASSED" if ok else "FAILED")
    QTimer.singleShot(100, app.quit)
    app.exec()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
