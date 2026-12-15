"""Open the project with all solves of the sweep through the GUI and use the visualisation tools on every solve:
contour on the body and the result table for all, cut planes (reads the volume result) for all, and streamlines,
vortex cores and swirl for a few.  python tests/cfd_sweep_project_smoke.py [project] [--quick]"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication     # noqa: E402
from PySide6.QtCore import QEventLoop          # noqa: E402

from cfem.ui.main import MainWindow, HoverTips  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
PROJECT = Path(args[0]) if args else ROOT / "Solve Sweep 2026-11-13.skycae.json"
QUICK = "--quick" in sys.argv


def wait(win, timeout=1200):
    t0 = time.time()
    app = QApplication.instance()
    while (win.worker is not None and win.worker.isRunning()) or not win.worker_idle:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        time.sleep(0.05)
        if time.time() - t0 > timeout:
            raise TimeoutError("worker did not finish")
    for _ in range(10):
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 50)
        time.sleep(0.02)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app._hover_tips = HoverTips(app)
    win = MainWindow()
    warns = []
    win.warn = lambda text: (warns.append(str(text)), win.log("WARN " + str(text)))
    win.resize(1700, 1100)
    win.show()
    app.processEvents()
    t0 = time.time()
    win.open_project(str(PROJECT))
    app.processEvents()
    fr = win.cfd_panels["flow_results"]
    win.cfd_toolbox.setCurrentWidget(fr)
    names = [s.name for s in win.cfd_studies]
    print(f"project opened in {time.time() - t0:.1f} s: {len(names)} studies, {len(win.cfd_results)} with results, mode {win.study_mode}")
    bad = []
    if len(win.cfd_results) != len(names) or fr.study.count() != len(names):
        bad.append("not every study has its result")
    full = names if not QUICK else names[:3]
    extra = {"row07_MK05-defl_100ms_aoa0_resolved", "row03_MK06-mono_100ms_aoa0_inviscid", "row05_MK05_100ms_aoa6_resolved",
             "row13_MK06-Long_100ms_aoa1_inviscid"}
    for name in names:
        t1 = time.time()
        fr.study.setCurrentIndex(fr.study.findData(name))
        app.processEvents()
        fr.show()
        app.processEvents()
        res = fr.current()
        rows = {fr.table.item(r, 0).text(): fr.table.item(r, 1).text() for r in range(fr.table.rowCount())}
        ok = res is not None and res.study == name and len(win.view.cfd_actors) >= 1 and len(rows) > 12
        cp = rows.get("Centre of pressure behind the nose", rows.get("Centre of pressure", "-"))
        line = f"{name:<46} contour {'ok' if ok else 'FAIL'}"
        if name in full:
            n_w = len(warns)
            fr.cut_planes()
            wait(win)
            okp = fr._mode == "planes" and len(win.view.cfd_actors) >= 3 and len(warns) == n_w
            fr.long_sliders[1].setValue(10)
            fr.station.setValue(85)
            app.processEvents()
            okp = okp and len(win.view.cfd_actors) >= 3
            fr.long_sliders[1].setValue(0)
            line += f", cut planes {'ok' if okp else 'FAIL'}"
            ok = ok and okp
            if name in extra:
                for label, fn in (("streamlines", fr.streamlines), ("vortex cores", fr.vortex_cores), ("swirl", fr.swirl)):
                    n_w = len(warns)
                    fn()
                    wait(win)
                    good = len(win.view.cfd_actors) >= 2 and (label == "vortex cores" or len(warns) == n_w)
                    line += f", {label} {'ok' if good else ('nothing to show' if label == 'vortex cores' else 'FAIL')}"
                    ok = ok and (good or label == "vortex cores")
                win.grab().save(str(ROOT / "runs" / f"sweep_project_{name}.png"))
            fr.show()
        print(line + f" ({time.time() - t1:.0f} s)  CP: {cp}")
        if not ok:
            bad.append(name)
    print("FAILED: " + ", ".join(bad) if bad else f"ALL {len(names)} SOLVES OPEN AND SHOW")
    win.close()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
