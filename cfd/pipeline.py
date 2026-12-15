"""End-to-end flow study: body STEP -> fluid mesh -> SU2 -> results."""
from __future__ import annotations

import json
import time
from pathlib import Path

from cfem.paths import runs_dir
from . import domain, su2_config, su2_runner, results
from .domain import FluidMesh
from .results import CFDResults
from .study import CFDStudy, safe_name

RUNS = runs_dir()

# cell-iterations per second per rank, refined after every run (QSettings in the UI)
DEFAULT_RATE = 5.5e4          # measured: 59k on the cube, 8 MPI ranks, incompressible SST
FIRST_ORDER_ITERS = 300       # resolved wall: first-order start before the second-order restart
STUDY_FILE = "study.json"     # the study's settings, saved next to its result


def _keep(src: Path, dst: Path) -> None:
    import shutil
    try:
        if src.exists():
            shutil.copyfile(src, dst)
    except OSError:
        pass


def study_dir(study: CFDStudy, project_stem: str | None = None) -> Path:
    stem = project_stem or (Path(study.body_step).stem if study.body_step else "untitled")
    return RUNS / stem / "cfd" / safe_name(study.name)


def load_or_generate_mesh(study: CFDStudy, workdir: Path, log=print, force: bool = False) -> tuple[FluidMesh, dict]:
    """The cached fluid mesh of the study when body and settings still match, else a
    new one. Returns (mesh, preview dict or {})."""
    p = domain.mesh_path(study, workdir)
    if p.exists() and not force:
        try:
            fm = FluidMesh.load(p)
            if fm.matches(study):
                log(f"fluid mesh from cache: {fm.summary()}")
                return fm, {}
            log("cached fluid mesh is stale (body or settings changed): meshing again")
        except Exception as e:  # noqa: BLE001
            log(f"cached fluid mesh unreadable ({e}): meshing again")
    fm, plan, preview = domain.build(study, workdir, log=log)
    fm.save(p)
    return fm, preview


def preview(study: CFDStudy, workdir: Path, log=print) -> tuple[domain.DomainPlan, dict]:
    _, plan, prev = domain.build(study, workdir, log=log, preview_only=True)
    return plan, prev


def estimate_seconds(n_cells: int, iterations: int, ranks: int, rate: float = DEFAULT_RATE) -> float:
    return n_cells * iterations / max(rate * ranks, 1.0)


def run_study(study: CFDStudy, fm: FluidMesh, workdir: Path, log=print, on_progress=None,
              ranks: int = 0, timeout: float | None = None, restart: bool = False) -> tuple[CFDResults, su2_runner.RunResult]:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    limit = domain.cell_limit()
    if fm.work_cells > limit:
        raise RuntimeError(
            f"{fm.n_cells:,} cells need about {domain.memory_gb(fm.work_cells):.0f} GB of memory; this machine can take "
            f"about {limit:,} cells ({domain.memory_gb(limit):.0f} GB). SU2 would crash. Mesh again with larger wall "
            f"cells, the coarse preset, a half model, or a simpler body (one filled solid of the outer skin).")
    n = study.numerics
    if fm.gap_cells and n.turbulence == "SST" and n.wall_functions:
        raise RuntimeError(
            f"the fluid mesh has {fm.gap_cells:,} cells inside thin gaps of the body (hollow shell, parts inside): "
            f"SST with wall functions produces NaN there at the first iteration. Export a filled outer skin from "
            f"the CAD, or for a first look switch the turbulence model to SA (runs with wall functions; the forces "
            f"then include the flow in the gaps).")
    su2 = workdir / "fluid.su2"
    if not su2.exists() or su2.stat().st_mtime < domain.mesh_path(study, workdir).stat().st_mtime:
        log(f"writing {su2.name} ({fm.summary()}) ...")
        fm.write_su2(su2, study.conditions.frame())
    ranks = ranks or study.threads
    from . import guide
    log("how this study is calculated: " + guide.flow_model(study))
    for line in guide.advice_lines(study, fm.ref_length):
        log("  " + line)
    # resolved wall: the unlimited second-order start on a fresh uniform field blows up within 20 iterations on
    # the prism layers (plate, SST and SA, every CFL, 2026-11-10); a first-order stage first, then a restart
    # with second order, and the Venkatakrishnan-Wang limiter if that still diverges
    # first_order_iters: 0 = the default for the case, < 0 = no first-order stage
    fo_iters = n.first_order_iters or (FIRST_ORDER_ITERS if (n.resolved_wall and fm.layered and not restart) else 0)
    fo_iters = max(fo_iters, 0)
    run1 = None
    if fo_iters > 0 and not restart:
        stamp = dict(turbulence=n.turbulence, mesh=int(su2.stat().st_mtime), iterations=fo_iters)
        stamp_file = workdir / "stage1.json"
        reuse = (stamp_file.exists() and (workdir / "restart_stage1.dat").exists()
                 and json.loads(stamp_file.read_text()) == stamp)
        if reuse:
            # a stage-2 attempt that failed leaves the first-order start behind: no need to repeat it
            log(f"stage 1: reusing the first-order start of an earlier attempt ({fo_iters} iterations)")
            _keep(workdir / "restart_stage1.dat", workdir / "restart_flow.dat")
            h1 = su2_runner.read_history(workdir / "history_stage1.csv")
        else:
            # first-order upwind start (FDS, or Roe in the compressible solver): robust from a uniform field
            cfg = su2_config.write(study, fm, workdir, su2.name, iterations=fo_iters,
                                   extra=dict(su2_config.FIRST_ORDER[su2_config.incompressible(study)]))
            log(f"stage 1: {fo_iters} first-order iterations to start the boundary layer ...")
            run1 = su2_runner.run(cfg, ranks=ranks, log=log, on_progress=on_progress, timeout=timeout)
            if not run1.finished:
                tail = "\n".join(run1.log_tail.splitlines()[-25:])
                raise RuntimeError(f"SU2 failed for {study.name} in the first-order stage: "
                                   f"{'; '.join(run1.errors[-3:]) or 'no error line'}\n{tail}")
            _keep(workdir / "history.csv", workdir / "history_stage1.csv")
            _keep(workdir / "restart_flow.dat", workdir / "restart_stage1.dat")
            stamp_file.write_text(json.dumps(stamp))
            h1 = run1.history
        r1 = h1.residual
        residual_start = float(r1[: min(10, len(r1))].max()) if r1 is not None and len(r1) else None
        restart = True
        # stage 2 is JST below Mach 0.3 (su2_config); should it diverge, the limited FDS upwind scheme is the fallback
        # (the limiter stays active: frozen after 150 iterations the rocket run blew up 60 iterations later). From
        # Mach 0.3 on stage 2 is the limited Roe scheme and the fallback the same with the stricter limiter
        extras: list[dict] = [{}, dict(su2_config.FALLBACK[su2_config.incompressible(study)])]
    else:
        residual_start = None
        extras = [{}]
    run = None
    for k, extra in enumerate(extras):
        if k > 0:
            log("stage 2 diverged from the first-order start: retrying with the limited upwind scheme ...")
            _keep(workdir / "restart_stage1.dat", workdir / "restart_flow.dat")
        cfg = su2_config.write(study, fm, workdir, su2.name, restart=restart, extra=extra or None)
        log(f"wrote {cfg.name}: {study.summary(fm.ref_length)}" + (f" (stage 2, {extra})" if fo_iters else ""))
        run = su2_runner.run(cfg, ranks=ranks, log=log, on_progress=on_progress, timeout=timeout)
        if run.finished or k == len(extras) - 1 or su2_runner.cancelled():
            break
        if run.verdict.get("status") != "diverged" and not any("diverged" in e.lower() for e in run.errors):
            break
    if not run.finished:
        tail = "\n".join(run.log_tail.splitlines()[-25:])
        err = "; ".join(run.errors[-3:]) if run.errors else "no error line"
        raise RuntimeError(f"SU2 failed for {study.name}: {err}\n{tail}")
    if fo_iters > 0:
        run.seconds += run1.seconds if run1 is not None else 0.0
        log(f"stage 2 done: {run.history.n} second-order iterations after {fo_iters} first-order ones")
    res = results.evaluate(study, fm, workdir, run.surface, run.history, run.seconds, run.ranks, log=log,
                           residual_start=residual_start)
    log(res.summary())
    for ck in res.checks:
        log(f"  [{'ok' if ck.ok else 'CHECK'}] {ck.name}: {ck.text}")
    save_study(study, workdir)
    log(f"flow study {study.name} done in {(time.time() - t0) / 60:.1f} min")
    return res, run


def load_results(workdir: Path) -> CFDResults | None:
    p = Path(workdir) / results.SUMMARY_FILE
    return CFDResults.load(p) if p.exists() else None


def save_study(study: CFDStudy, workdir: Path) -> None:
    """The study's settings next to its result, so that the run folder can be opened later without the project."""
    try:
        d = study.to_dict()
        d["result_dir"] = str(workdir)
        (Path(workdir) / STUDY_FILE).write_text(json.dumps(d, indent=1), encoding="utf-8")
    except OSError:
        pass


def load_saved_study(workdir: Path) -> CFDStudy | None:
    p = Path(workdir) / STUDY_FILE
    if not p.exists():
        return None
    return CFDStudy.from_dict(json.loads(p.read_text(encoding="utf-8")))


def result_folders(folder: Path) -> list[Path]:
    """Run folders with a saved result: `folder` itself, or the folders directly inside it (a results folder with one
    run per flow model: inviscid, resolved, wallfunction)."""
    folder = Path(folder)
    if (folder / results.SUMMARY_FILE).exists():
        return [folder]
    return sorted(p.parent for p in folder.glob("*/" + results.SUMMARY_FILE))
