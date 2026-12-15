"""Background workers. gmsh is a singleton, so only one worker runs at a time."""
from __future__ import annotations

import json
import traceback
from pathlib import Path

from PySide6.QtCore import QThread, Signal


class Worker(QThread):
    log = Signal(str)
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(object)          # dicts a job sends as "@@PROGRESS {json}" through its log

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs

    def _emit(self, s):
        if isinstance(s, str) and s.startswith("@@PROGRESS "):
            try:
                self.progress.emit(json.loads(s[11:]))
            except Exception:
                pass
            return
        self.log.emit(str(s))

    def run(self):
        try:
            result = self.fn(*self.args, log=self._emit, **self.kwargs)
            self.done.emit(result)
        except Exception as e:      # noqa: BLE001
            self.failed.emit(f"{e}\n{traceback.format_exc()}")


def mesh_job(model, geom, log=print):
    """Mesh through the project's cache next to the STEP: instant when the saved mesh
    still matches the file and the settings, otherwise generated and saved."""
    from ..pipeline import load_or_generate_mesh
    return load_or_generate_mesh(model, geom, log=log)


def load_saved_job(model, geom, mesh, lib, log=print):
    """Results of load cases solved earlier (by the app or by cfem.batch), read back
    from the run folder's .frd/.dat files for the current mesh."""
    from pathlib import Path
    import numpy as np
    from .. import frd_reader, postprocess
    from ..ccx_runner import read_reactions
    from ..ccx_writer import InpWriter
    from ..paths import runs_dir
    work = runs_dir() / Path(model.step_path).stem
    out = {}
    for lc in model.load_cases:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in lc.name) or "case"
        frd = work / f"{safe}.frd"
        if not frd.exists() or frd.stat().st_size == 0:
            log(f"{lc.name}: no saved result ({frd.name})")
            continue
        log(f"{lc.name}: reading {frd.name} ({frd.stat().st_size/1e6:.0f} MB) ...")
        res_frd = frd_reader.read(frd)
        # CalculiX writes only the nodes of the elements in the deck: compare the active parts'
        # nodes (unticked parts, such as bodies replaced by masses, are not in the result)
        active = [mesh.part_nodes(p.part_tag) for p in model.active_parts() if p.part_tag in mesh.part_elements]
        need = np.unique(np.concatenate(active)) if active else mesh.node_ids
        idx = np.searchsorted(res_frd.node_ids, need)
        n = len(res_frd.node_ids)
        ok = n > 0 and bool(np.all(idx < n)) and np.array_equal(res_frd.node_ids[np.minimum(idx, n - 1)], need)
        if not ok:
            log(f"{lc.name}: saved result was computed on a different mesh; mesh again with the settings of that run")
            continue
        res = postprocess.evaluate(model, mesh, res_frd, lib, load_case=lc.name)
        writer = InpWriter(model, mesh, lib)
        writer._fasteners(lambda s: None)
        res.fasteners = postprocess.evaluate_fasteners(model, mesh, res_frd, res, writer.fastener_info, geom)
        res.reactions = read_reactions(work / f"{safe}.dat")
        out[lc.name] = res
        log(f"{lc.name}: loaded, max displacement {res.max_disp*1e3:.3f} mm")
    if not out:
        raise RuntimeError("no saved results found for this project's load cases")
    return out


def detect_job(geom, settings, log=print):
    from ..interfaces import detect
    return detect(geom, settings, log=log)


def solve_job(model, geom, mesh, load_cases, workdir: Path, lib, log=print):
    from ..pipeline import run_load_case
    from .. import ccx_runner
    ccx_runner.reset_cancel()          # one job = all its load cases; a cancel between cases holds
    out = {}
    for lc in load_cases:
        if ccx_runner.cancelled():
            raise RuntimeError("cancelled by user")
        log(f"=== {lc.name} ===")
        res, run = run_load_case(model, geom, mesh, lc, workdir, lib, log=log)
        out[lc.name] = res
    return out


# ------------------------------------------------------------------- flow
def cfd_preview_job(study, workdir: Path, log=print):
    """Surface mesh of the body and the domain box, for a look before the volume mesh."""
    from cfd.pipeline import preview
    return preview(study, workdir, log=log)


def cfd_mesh_job(study, workdir: Path, log=print, force: bool = False):
    from cfd.pipeline import load_or_generate_mesh
    return load_or_generate_mesh(study, workdir, log=log, force=force)


def cfd_run_job(study, fm, workdir: Path, ranks: int = 0, log=print):
    from cfd import su2_runner
    from cfd.pipeline import run_study
    su2_runner.reset_cancel()

    def prog(v):
        log("@@PROGRESS " + json.dumps(v))

    res, run = run_study(study, fm, workdir, log=log, on_progress=prog, ranks=ranks)
    return res, run.history


def cfd_view_job(kind: str, study, workdir: Path, cache: dict, opts: dict, log=print):
    """One 3D flow view (planes | streamlines | vortex | swirl) from the volume result.
    `cache` keeps the loaded volume per run folder between calls (it lives on the panel).
    Returns (body polydata mirrored for display, list of scene items)."""
    from cfd import flowviz
    key = str(workdir)
    fv = cache.get(key)
    if fv is None:
        fv = flowviz.load_volume(study, Path(workdir), log=log)
        cache.clear()                                    # one volume in memory at a time
        cache[key] = fv
    fine = bool(opts.get("fine", True))
    scalar = opts.get("scalar", "speed")
    if kind == "planes":
        items = flowviz.planes(fv, scalar, float(opts.get("station", 60)), fine, log)
    elif kind == "planes_all":
        # the two long planes plus a cross plane for every slider station
        items = (flowviz.long_planes(fv, scalar, fine, log), flowviz.cross_planes_all(fv, scalar, fine, log=log))
    elif kind == "streamlines":
        items = flowviz.streamlines(fv, int(opts.get("density", 1)), fine, log)
    elif kind == "vortex":
        items = flowviz.vortex_cores(fv, opts.get("strength", "medium"), fine, log)
    elif kind == "swirl":
        items = flowviz.swirl(fv, float(opts.get("station", 60)), fine, int(opts.get("n_arrow", 36)),
                              float(opts.get("arrow_scale", 1.0)), log)
    elif kind == "swirl_all":
        items = flowviz.swirl_all(fv, fine, int(opts.get("n_arrow", 36)), log=log)
    else:
        raise ValueError(f"unknown flow view {kind}")
    return fv.mirror(fv.body), items


def cfd_slice_job(study, workdir: Path, log=print):
    """Velocity on a cut plane through the moment reference, normal to the side axis,
    read from SU2's volume output (large files: seconds to a minute)."""
    import numpy as np
    import pyvista as pv
    vol = Path(workdir) / "flow.vtu"
    if not vol.exists():
        raise FileNotFoundError(f"no volume result ({vol.name}) in {workdir}")
    log(f"reading {vol.name} ({vol.stat().st_size / 1e6:.0f} MB) ...")
    grid = pv.read(str(vol))
    R = study.conditions.frame()
    grid.points = np.asarray(grid.points) @ R
    vel = None
    for name in ("Velocity", "Momentum"):
        if name in grid.point_data:
            vel = np.asarray(grid.point_data[name])
            if name == "Momentum" and "Density" in grid.point_data:
                vel = vel / np.asarray(grid.point_data["Density"])[:, None]
            break
    if vel is None:
        raise RuntimeError("no velocity field in the volume output")
    speed = np.linalg.norm(vel, axis=1)
    if study.conditions.mach_number() < 0.3:
        # the incompressible solver writes non-dimensional fields (velocity over the free-stream speed)
        speed = speed * study.conditions.velocity()
    grid.point_data["speed"] = speed
    if "Pressure_Coefficient" in grid.point_data:
        grid.point_data["cp"] = np.asarray(grid.point_data["Pressure_Coefficient"])
    side = R.T @ np.array([0.0, 1.0, 0.0])
    origin = np.asarray(study.moment_ref, float)
    cut = grid.slice(normal=side, origin=origin)
    up = R.T @ np.array([0.0, 0.0, 1.0])
    cut2 = grid.slice(normal=up, origin=origin)
    log(f"cut planes: {cut.n_cells:,} and {cut2.n_cells:,} cells")
    return cut, cut2
