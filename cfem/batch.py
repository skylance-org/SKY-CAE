"""Headless batch run: mesh (cached next to the STEP), solve every load case,
post-process, write the report. No Qt, no 3D window; meant for large models
and for scripting.

usage: python -m cfem.batch project.cfem.json [--case NAME] [--threads N] [--timeout SECONDS] [--no-plots]
exit code 0 on success.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import report
from .geometry import Geometry
from .materials import MaterialLibrary
from .model import Model
from .paths import runs_dir
from .pipeline import load_or_generate_mesh, run_load_case, apply_dropped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--case", default=None, help="run only this load case")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=None, help="per load case, seconds")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    log = lambda s: print(f"[{time.time()-t0:7.1f} s] {s}", flush=True)   # noqa: E731
    model = Model.load(args.project)
    if args.threads is not None:
        model.threads = args.threads
    lib = MaterialLibrary()
    geom = Geometry().load(model.step_path)
    log(geom.summary().splitlines()[0])
    mesh = load_or_generate_mesh(model, geom, log=log)
    dropped = apply_dropped(model, mesh, log=log)
    if dropped:
        log(f"parts left out by the mesher and unticked: {dropped}")
    log(f"mesh ready: {mesh.summary()}")
    work = runs_dir() / Path(model.step_path).stem
    cases = [l for l in model.load_cases if args.case is None or l.name == args.case]
    results = []
    for lc in cases:
        log(f"=== {lc.name} ===")
        res, run = run_load_case(model, geom, mesh, lc, work, lib, log=log, timeout=args.timeout)
        log(f"solved in {run.seconds:.0f} s; max displacement {res.max_disp*1e3:.3f} mm; reactions {res.reactions}")
        results.append(res)
    out = report.build(model, geom, mesh, results, work / "report", lib, title=Path(model.step_path).stem,
                       images=not args.no_plots, log=log)
    try:
        pdf = report.to_pdf(out)
        log(f"pdf: {pdf}")
    except Exception as e:  # noqa: BLE001
        log(f"pdf skipped: {e}")
    log(f"report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
