"""Drive the flow study through the GUI without a mouse: add a study on the 100 mm
cube, preview, mesh, run a short SU2 job, show contours and cut planes, hand the
pressures over as a structural load case, write the report, save and reopen the
project. python tests/cfd_ui_smoke.py [--iters N]"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication     # noqa: E402
from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402

from cfem.ui.main import MainWindow, HoverTips  # noqa: E402
from cfd.validation import shapes               # noqa: E402

ITERS = int(sys.argv[sys.argv.index("--iters") + 1]) if "--iters" in sys.argv else 120


def wait(win, timeout=1800):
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


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app._hover_tips = HoverTips(app)
    win = MainWindow()
    win.show()
    app.processEvents()
    checks = []
    work = ROOT / "runs" / "validation" / "cube"
    step = shapes.cube(work / "cube.step", 100.0)

    win.set_study_mode("cfd")
    app.processEvents()
    checks.append(("cfd mode shows flow pages", win.stack.currentIndex() == 1 and len(win.cfd_studies) == 1))
    fs = win.cfd_panels["flow_setup"]
    s = win.cfd_current
    # a new study starts with the reference settings: SST, resolved wall (prism layers), edge refinement 1/2
    checks.append(("new study starts with resolved wall and edge refinement 1/2",
                   s.numerics.turbulence == "SST" and not s.numerics.wall_functions and s.numerics.resolved_wall
                   and s.edge_refine == 2 and s.fidelity == "medium" and not fs.wf.isChecked() and fs.edge.value() == 2))
    s.body_step = str(step)
    fs.sync()
    fs.wf.setChecked(True)          # the short cube run of this test stays the plain wall-function one (120 iterations)
    checks.append(("wall functions switched on through the widget", s.numerics.wall_functions))
    # 1.1.9: the line under the Mach field and the notices say how the study is calculated
    fs.speed.setValue(210.0)
    comp = "compressible flow" in fs.regime_lbl.text() and "incompressible" not in fs.regime_lbl.text() and "COMPRESSIBLE" in fs.notice.text()
    fs.speed.setValue(20.0)
    checks.append(("compressible flow announced in the set-up from Mach 0.3 on", comp and "incompressible flow" in fs.regime_lbl.text()
                   and "wall functions" in fs.notice.text().lower()))
    fs.wf.setChecked(False)
    fs.yplus.setValue(1.0)
    fs.growth.setValue(1.2)
    layer = fs.yplus.isEnabled() and abs(s.numerics.yplus - 1.0) < 1e-9 and abs(s.numerics.bl_growth - 1.2) < 1e-9
    fs.yplus.setValue(2.0)
    fs.growth.setValue(1.3)
    fs.wf.setChecked(True)
    checks.append(("target y+ and layer growth set through the widgets (resolved wall only)", layer and not fs.yplus.isEnabled()
                   and s.numerics.yplus == 2.0 and s.numerics.bl_growth == 1.3))
    g = win.show_flow_guide("wallfn")
    app.processEvents()
    checks.append(("flow guide opens with the notices of the study", "Wall functions" in g.text.toPlainText()
                   and "Your study" in g.text.toPlainText()))
    g.close()
    fs.name.setText("cube ui")
    fs._renamed()
    fs.speed.setValue(20.0)
    fs.fidelity.setCurrentText("coarse")
    fs.iters.setValue(ITERS)
    checks.append(("study edited through widgets", s.name == "cube ui" and s.fidelity == "coarse"
                   and s.numerics.iterations == ITERS and abs(s.conditions.speed - 20) < 1e-9))
    # edge refinement: the cube's 12 sharp edges are found, drawn in red over the body coloured by cell size
    fs.edge.setValue(2)
    fs.preview()
    wait(win)
    plan = win.cfd_plans.get(s.name)
    checks.append(("edge refinement set and previewed", s.edge_refine == 2 and plan is not None
                   and plan.edge_curves == 12 and abs(plan.edge_length - 1.2) < 0.01
                   and len(win.view.cfd_actors) == 3 and "sharp edges" in fs.info.text()))
    win.grab().save(str(ROOT / "runs" / "cfd_ui_smoke_preview_edges.png"))
    fs.edge.setValue(1)
    checks.append(("edge refinement off again", s.edge_refine == 1 and fs.edge.text() == "off"))
    # painted faces: "Paint faces" previews, a click paints a face, finishing previews the mesh with it
    fs.paint_factor.setValue(3)
    fs.btn_paint.setChecked(True)
    wait(win)
    painting = fs._paint is not None and win.view.cfd_pick_mode and len(win.view._cfd_pick) == 1
    face = None
    if painting:
        point = next(iter(fs._paint["prev"]["face_points"].values()))
        face = win.view.cfd_face_at(point)
        win.view.cfd_face_clicked.emit(face)
    checks.append(("face painted by a click", painting and face is not None and len(s.refine_faces) == 1
                   and s.refine_faces[0]["factor"] == 3 and fs.paint_lbl.text().startswith("1 ")))
    fs.btn_paint.setChecked(False)
    wait(win)
    plan = win.cfd_plans.get(s.name)
    checks.append(("painted face found again by the mesher", fs._paint is None and not win.view.cfd_pick_mode
                   and plan is not None and list(plan.painted.values()) == [3] and plan.painted_lost == 0
                   and "painted" in fs.info.text()))
    win.grab().save(str(ROOT / "runs" / "cfd_ui_smoke_preview_painted.png"))
    fs._clear_paint()
    checks.append(("paint cleared", s.refine_faces == [] and fs.paint_lbl.text() == "no faces painted"))
    fs.preview()
    wait(win)
    checks.append(("preview drawn", s.name in win.cfd_plans and len(win.view.cfd_actors) == 2
                   and "cells" in fs.info.text()))
    win.grab().save(str(ROOT / "runs" / "cfd_ui_smoke_preview.png"))
    fs.generate()
    wait(win)
    fm = win.cfd_meshes.get(s.name)
    checks.append(("fluid mesh generated", fm is not None and fm.n_cells > 100000))
    sp = win.cfd_panels["flow_solve"]
    win.cfd_toolbox.setCurrentWidget(sp)
    checks.append(("estimate shown", "min" in sp.estimate.text()))
    from cfem.ui import flow_guide
    rc = flow_guide.RunCheckDialog(win, s, fm.ref_length)
    checks.append(("window before the run names the flow model", "incompressible flow" in rc.findChildren(type(rc.body))[0].text()
                   and "wall functions" in rc.body.text().lower()))
    rc.deleteLater()
    sp.ask_before_run = False         # the window is modal: not in a test without a mouse
    sp.run()
    wait(win)
    res = win.cfd_results.get(s.name)
    # a short run: Cd is still swinging around 1 at the end (1.35 seen at iteration 119), so wide bounds
    checks.append(("flow solved", res is not None and 0.5 < res.cd < 1.7 and res.cp_max > 0.9))
    checks.append(("live monitor updated", "iteration" in sp.status.text().lower() or "drag" in sp.status.text().lower()))
    rp = win.cfd_panels["flow_results"]
    checks.append(("results page selected", win.cfd_toolbox.currentWidget() is rp and rp.study.count() == 1))
    rp.scalar.setCurrentIndex(1)
    app.processEvents()
    checks.append(("contour on body", any("cfd_body" in str(k) for k in win.view.plotter.renderer.actors.keys())
                   and rp.checks.count() >= 3))
    win.grab().save(str(ROOT / "runs" / "cfd_ui_smoke_results.png"))
    rp.cut_planes()
    wait(win)
    checks.append(("cut planes drawn", any("cfd_cut1" in str(k) for k in win.view.plotter.renderer.actors.keys())))
    win.grab().save(str(ROOT / "runs" / "cfd_ui_smoke_cuts.png"))
    rp.streamlines()
    wait(win)
    checks.append(("streamlines drawn", any("cfd_stream" in str(k) for k in win.view.plotter.renderer.actors.keys())))
    rp.vortex_cores()
    wait(win)
    checks.append(("vortex cores drawn", any("cfd_vortex" in str(k) for k in win.view.plotter.renderer.actors.keys())))
    rp.swirl()
    wait(win)
    checks.append(("swirl drawn", any("cfd_swirl" in str(k) for k in win.view.plotter.renderer.actors.keys())))
    win.grab().save(str(ROOT / "runs" / "cfd_ui_smoke_swirl.png"))
    rp.show()
    app.processEvents()
    # hand-over to the structural study
    from PySide6.QtWidgets import QMessageBox
    QMessageBox.information = lambda *a, **k: None
    rp.add_load_case()
    lcs = win.model.load_cases
    checks.append(("aero load case added", any(lc.loads and lc.loads[0].kind == "cfd" and lc.loads[0].cfd_study == s.name
                                               for lc in lcs)))
    # the structural loads page knows the study
    lp = win.panels["loads"]
    win.set_study_mode("fem")
    app.processEvents()
    checks.append(("fem mode restores structural pages", win.stack.currentIndex() == 0 and not win.view.cfd_shown))
    lp.refresh()
    lp.table.selectRow(len(lcs) - 1)
    app.processEvents()
    checks.append(("flow study in load combo", lp.l_cfd.findData(s.name) >= 0 and lp.l_kind.currentData() == "cfd"
                   and not lp.btn_pick.isEnabled()))
    # report
    win.set_study_mode("cfd")
    rp.report()
    wait(win)
    html = Path(res.workdir) / "report" / "report.html"
    checks.append(("flow report html", html.exists() and html.stat().st_size > 2000))
    checks.append(("flow report pictures", (html.parent / "cp_windward.png").exists()
                   and (html.parent / "convergence.png").exists()))
    checks.append(("flow report pdf", html.with_suffix(".pdf").exists()))
    # save and reopen as a flow-only project
    win.project_path = ROOT / "runs" / "cfd_ui_smoke.skycae.json"
    win.save_project()
    checks.append(("project saved with the study", win.project_path.exists()
                   and '"cfd_studies"' in win.project_path.read_text(encoding="utf-8")))
    win.open_project(str(win.project_path))
    wait(win)
    checks.append(("project reopened with results", len(win.cfd_studies) == 1 and win.cfd_studies[0].name == s.name
                   and s.name in win.cfd_results and win.study_mode == "cfd"))
    # a structural STEP opened afterwards keeps the flow study, and the structural view stays visible
    win.open_step(str(step))
    wait(win)
    win.set_study_mode("fem")
    app.processEvents()
    checks.append(("flow study kept with the structural geometry", len(win.cfd_studies) == 1 and win.geom is not None
                   and win.mesh is not None and all(a.GetVisibility() for a in win.view.actors.values())
                   and not win.view.cfd_shown))
    win.set_study_mode("cfd")
    app.processEvents()
    checks.append(("flow scene back in flow mode", win.view.cfd_shown and len(win.view.cfd_actors) >= 1))
    # tooltips of the flow pages are in the Help list
    dlg = win.show_tooltips_dialog()
    app.processEvents()
    pages = {dlg.tree.topLevelItem(i).text(0) for i in range(dlg.tree.topLevelItemCount())}
    checks.append(("flow tooltips listed", "Flow set-up" in pages and "Flow results" in pages))
    tips = [c for p, c, t in dlg.entries if p == "Flow set-up"]
    checks.append(("new controls carry their names in the tooltip list", "Target y+" in tips and "Layer growth" in tips and "Speed" in tips))
    dlg.close()

    ok = all(c[1] for c in checks)
    for name, good in checks:
        print(f"  {'pass' if good else 'FAIL'}  {name}")
    print("CFD UI SMOKE", "PASSED" if ok else "FAILED")
    QTimer.singleShot(100, app.quit)
    app.exec()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
