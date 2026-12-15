"""Open saved flow results through the GUI without a mouse: an untitled project, flow mode, then
"Load saved results" on a results folder of the solve sweep (one run per flow model inside) and on
one run folder; draw the contour, the cut planes and the swirl of a loaded run.
python tests/cfd_load_saved_smoke.py [results folder]"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication     # noqa: E402
from PySide6.QtCore import QEventLoop          # noqa: E402

from cfem.ui.main import MainWindow, HoverTips  # noqa: E402

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else \
    ROOT / "MK5" / "results_2026-11-13_row05_MK05_100ms_aoa6"


def wait(win, timeout=900):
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
    win.warn = lambda text: win.log("WARN " + str(text))          # no modal boxes in the test
    win.show()
    app.processEvents()
    checks = []
    win.set_study_mode("cfd")
    app.processEvents()
    fr = win.cfd_panels["flow_results"]
    win.cfd_toolbox.setCurrentWidget(fr)
    checks.append(("untitled project starts with one empty study and no results", len(win.cfd_studies) == 1 and not win.cfd_results))

    runs = sorted(p.parent for p in FOLDER.glob("*/summary.json"))
    fr.load_saved(folder=FOLDER)
    app.processEvents()
    names = [s.name for s in win.cfd_studies]
    checks.append((f"results folder gives {len(runs)} studies, the empty one is gone", len(runs) > 0 and len(names) == len(runs)
                   and set(names) == set(win.cfd_results) and fr.study.count() == len(runs)))
    cur = fr.current()
    st = fr._study_of(cur.study) if cur else None
    checks.append(("a result is shown with its own study", cur is not None and st is not None and Path(cur.workdir).parent == FOLDER
                   and st.conditions.flow_axis == "-Z" and len(win.view.cfd_actors) >= 1 and fr.table.rowCount() > 10))
    win.grab().save(str(ROOT / "runs" / "cfd_load_saved_contour.png"))

    fr.load_saved(folder=FOLDER)                                  # the same folder again: no duplicates
    app.processEvents()
    checks.append(("loading the same folder again adds nothing", len(win.cfd_studies) == len(runs) and len(win.cfd_results) == len(runs)))

    one = runs[0]
    fr.load_saved(folder=one)                                     # a single run folder
    app.processEvents()
    checks.append(("single run folder selects that run", fr.current() is not None and Path(fr.current().workdir) == one
                   and len(win.cfd_studies) == len(runs)))

    if "--normal" in sys.argv:                                    # exact slices through the mesh instead of resampled planes
        fr.detail.setCurrentIndex(fr.detail.findData("normal"))
    fr.cut_planes()
    wait(win)
    checks.append(("cut planes drawn from the saved volume", fr._mode == "planes" and len(win.view.cfd_actors) >= 3))
    win.grab().save(str(ROOT / "runs" / "cfd_load_saved_planes.png"))

    # the two long planes follow their sliders: vertical plane sideways, horizontal plane up / down
    from cfd import flowviz

    def plane_coord(name, axis):
        m = next((it["mesh"] for it in win.view.cfd_items if it["name"] == name), None)
        return None if m is None or m.n_points == 0 else float(m.points[:, axis].mean())

    fv = fr._volumes.get(fr.current().workdir)
    k_side, k_up = int(abs(fv.side).argmax()), int(abs(fv.up).argmax())
    y0, x0 = plane_coord("cfd_cut1", k_side), plane_coord("cfd_cut2", k_up)
    moved = []
    for step in (20, -20):
        fr.long_sliders[1].setValue(step)
        app.processEvents()
        want = fv.centre()[k_side] + fv.side[k_side] * step / flowviz.LONG_STEPS * flowviz.long_reach(fv, 1)
        moved.append(abs(plane_coord("cfd_cut1", k_side) - want) < 1e-4)
    win.grab().save(str(ROOT / "runs" / "cfd_load_saved_planes_side.png"))
    checks.append(("vertical plane follows its slider to both sides (half model: mirrored side too)", all(moved)
                   and abs(y0 - fv.centre()[k_side]) < 1e-3 and "mm" in fr.long_labels[1].text() and fr.long_labels[1].text() != "0 mm"))
    fr.long_sliders[1].setValue(0)
    fr.long_sliders[2].setValue(16)
    app.processEvents()
    want = fv.centre()[k_up] + fv.up[k_up] * 16 / flowviz.LONG_STEPS * flowviz.long_reach(fv, 2)
    checks.append(("horizontal plane follows its slider, vertical plane is back on the axis",
                   abs(plane_coord("cfd_cut2", k_up) - want) < 1e-4 and abs(plane_coord("cfd_cut1", k_side) - y0) < 1e-6
                   and abs(x0 - fv.centre()[k_up]) < 1e-3))
    win.grab().save(str(ROOT / "runs" / "cfd_load_saved_planes_up.png"))
    fr.station.setValue(80)
    app.processEvents()
    checks.append(("station slider still moves the cross plane, the long plane stays where it was",
                   abs(plane_coord("cfd_cut2", k_up) - want) < 1e-4 and len(win.view.cfd_actors) >= 3))
    fr.long_sliders[2].setValue(0)
    fr.swirl()
    wait(win)
    checks.append(("swirl drawn", fr._mode == "swirl" and len(win.view.cfd_actors) >= 2))
    win.grab().save(str(ROOT / "runs" / "cfd_load_saved_swirl.png"))

    empty = ROOT / "runs"
    n = len(win.cfd_studies)
    fr.load_saved(folder=empty / "no_such_results_here")
    app.processEvents()
    checks.append(("folder without results changes nothing", len(win.cfd_studies) == n))

    ok = True
    for name, good in checks:
        print(("PASS  " if good else "FAIL  ") + name)
        ok = ok and good
    print("studies:", [s.name for s in win.cfd_studies])
    win.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
