"""Checks without a solver run: the compressible setting in the SU2 configuration (1.1.9), the notices of
cfd.guide.advice and the guide pages in their window. python tests/cfd_guide_test.py"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from cfd import guide, su2_config       # noqa: E402
from cfd.study import CFDStudy          # noqa: E402


class FakeMesh:
    markers = {"body": [1], "inlet": [1], "outlet": [1], "farfield": [1], "symmetry": []}
    frontal_area = 1.963e-3
    half = False
    ref_length = 0.653
    layered = True


def cfg(study: CFDStudy, **kw) -> dict:
    with tempfile.TemporaryDirectory() as d:
        text = su2_config.write(study, FakeMesh(), Path(d), **kw).read_text()
    out = {}
    for line in text.splitlines():
        if "=" in line and not line.startswith("%"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def study(speed, turb="none", wf=False, aoa=0.0, **num) -> CFDStudy:
    s = CFDStudy.new("t")
    s.conditions.speed, s.conditions.aoa = speed, aoa
    s.numerics.turbulence, s.numerics.wall_functions = turb, wf
    for k, v in num.items():
        setattr(s.numerics, k, v)
    return s


def main() -> int:
    checks = []
    ok = lambda name, good: checks.append((name, bool(good)))
    # ---------------------------------------------------------------- SU2 configuration
    c = cfg(study(100.0))
    ok("100 m/s inviscid stays incompressible (FDS)", c["SOLVER"] == "INC_EULER" and c["CONV_NUM_METHOD_FLOW"] == "FDS")
    c = cfg(study(100.0, "SST"))
    ok("100 m/s resolved stays incompressible (JST)", c["SOLVER"] == "INC_RANS" and c["CONV_NUM_METHOD_FLOW"] == "JST")
    c = cfg(study(210.0))
    ok("210 m/s inviscid: compressible, Roe second order with the limiter",
       c["SOLVER"] == "EULER" and c["CONV_NUM_METHOD_FLOW"] == "ROE" and c["MUSCL_FLOW"] == "YES"
       and c["SLOPE_LIMITER_FLOW"] == "VENKATAKRISHNAN" and float(c["VENKAT_LIMITER_COEFF"]) == 0.05
       and "JST_SENSOR_COEFF" not in c and abs(float(c["MACH_NUMBER"]) - 210 / 340.294) < 1e-3)
    c = cfg(study(210.0, "SST"))
    ok("210 m/s resolved: compressible RANS, Roe", c["SOLVER"] == "RANS" and c["CONV_NUM_METHOD_FLOW"] == "ROE"
       and c["KIND_TURB_MODEL"] == "SST" and "MARKER_WALL_FUNCTIONS" not in c)
    s = study(210.0, "SST")
    c = cfg(s, iterations=300, extra=dict(su2_config.FIRST_ORDER[su2_config.incompressible(s)]))
    ok("first-order start of a compressible resolved run is Roe without MUSCL (not the incompressible FDS)",
       c["CONV_NUM_METHOD_FLOW"] == "ROE" and c["MUSCL_FLOW"] == "NO")
    s = study(100.0, "SST")
    c = cfg(s, iterations=300, extra=dict(su2_config.FIRST_ORDER[su2_config.incompressible(s)]))
    ok("first-order start below Mach 0.3 unchanged (FDS)", c["CONV_NUM_METHOD_FLOW"] == "FDS" and c["MUSCL_FLOW"] == "NO")
    c = cfg(study(210.0, su2_options={"CONV_NUM_METHOD_FLOW": "JST"}))
    ok("su2_options of the study still override", c["CONV_NUM_METHOD_FLOW"] == "JST")
    # ---------------------------------------------------------------- notices
    def has(s, level, word, length=0.653):
        return any(a.level == level and word.lower() in a.text.lower() for a in guide.advice(s, length))
    ok("100 m/s: incompressible, with the hint that 0.3 is near", has(study(100.0), "info", "incompressible")
       and has(study(100.0), "info", "switches to compressible"))
    ok("50 m/s: incompressible without the hint", has(study(50.0), "info", "incompressible")
       and not has(study(50.0), "info", "switches"))
    ok("210 m/s: compressible", has(study(210.0), "info", "COMPRESSIBLE flow") and "compressible flow at Mach 0.62" in guide.flow_model(study(210.0)))
    ok("210 m/s: local speed of sound note", has(study(210.0), "note", "speed of sound"))
    ok("260 m/s: transonic warning", has(study(260.0), "warning", "transonic"))
    ok("500 m/s: supersonic warning", has(study(500.0), "warning", "supersonic"))
    ok("inviscid: drag not usable", has(study(100.0), "info", "drag is not usable"))
    ok("inviscid at 20 deg: separation warning", has(study(100.0, aoa=20.0), "warning", "separates")
       and not has(study(100.0, aoa=6.0), "warning", "separates"))
    ok("wall functions: warning", has(study(100.0, "SST", True), "warning", "wall functions"))
    ok("resolved: info, no warning", has(study(100.0, "SST"), "info", "resolved")
       and not any(a.level == "warning" for a in guide.advice(study(100.0, "SST"), 0.653)))
    ok("resolved, target y+ 8: warning", has(study(100.0, "SST", yplus=8.0), "warning", "y+"))
    ok("resolved compressible: not checked yet", has(study(210.0, "SST"), "note", "not been checked"))
    ok("small model: laminar note", has(study(5.0, "SST"), "note", "laminar", 0.05))
    ok("1 deg: small-angle note", has(study(100.0, aoa=1.0), "note", "scatters"))
    ok("every notice points to a guide page", all(a.topic in guide.TOPIC_KEYS and a.level in guide.LEVELS
                                                  for sp in (50.0, 210.0, 260.0, 500.0) for t in ("none", "SST")
                                                  for wf in (False, True) for a in guide.advice(study(sp, t, wf, aoa=20.0), 0.653)))
    # ---------------------------------------------------------------- local Mach number
    import numpy as np
    from cfd.results import local_mach
    m = local_mach(np.array([0.0, -1.19, 1.0966]), 0.617)
    ok("local Mach: free stream at Cp 0, sonic at the critical Cp, zero at the stagnation point",
       abs(m[0] - 0.617) < 1e-3 and abs(m[1] - 1.0) < 0.01 and m[2] < 0.05)
    # ---------------------------------------------------------------- guide window
    from PySide6.QtWidgets import QApplication, QMainWindow
    from PySide6.QtCore import QSettings
    app = QApplication.instance() or QApplication(sys.argv)

    class Ctx(QMainWindow):
        cfd_meshes, cfd_plans = {}, {}
        cfd_current = study(210.0)
        settings = QSettings("Skylance", "SKY-CAE-test")
    ctx = Ctx()
    from cfem.ui import flow_guide
    dlg = flow_guide.open_guide(ctx, "yplus")
    text = dlg.text.toPlainText()
    ok("guide window opens on the asked page with the study box", dlg.pages.currentRow() == guide.TOPIC_KEYS.index("yplus")
       and "y+ and the boundary layer" in text and "Your study 't'" in text and "COMPRESSIBLE" in text)
    ok("all guide pages render", all(len(guide.topic(k)[1]) > 400 for k in guide.TOPIC_KEYS) and dlg.pages.count() == len(guide.TOPICS))
    for row in range(dlg.pages.count()):
        dlg.pages.setCurrentRow(row)
        app.processEvents()
        if "--pictures" in sys.argv:
            dlg.show()
            app.processEvents()
            dlg.grab().save(str(ROOT / "runs" / f"flow_guide_{guide.TOPIC_KEYS[row]}.png"))
    rc = flow_guide.RunCheckDialog(ctx, study(210.0, "SST", True))
    ok("run window names the flow model and the notices", "compressible flow at Mach 0.62" in rc.findChildren(type(rc.body))[0].text()
       and "wall functions" in rc.body.text().lower() and rc.again.isChecked())
    if "--pictures" in sys.argv:
        rc.show()
        app.processEvents()
        rc.grab().save(str(ROOT / "runs" / "flow_run_window.png"))
    lbl = flow_guide.link_row(ctx, [("speed", "Speed and compressibility")])
    ok("link row carries the topic key", "href='speed'" in lbl.text())
    good = all(g for _, g in checks)
    for name, g in checks:
        print(f"  {'pass' if g else 'FAIL'}  {name}")
    print("CFD GUIDE TEST", "PASSED" if good else "FAILED")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
