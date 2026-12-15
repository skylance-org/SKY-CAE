"""End-to-end: geometry -> mesh -> inp -> ccx -> results."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import ccx_runner, frd_reader, postprocess
from .ccx_writer import InpWriter, grounded_parts
from .geometry import Geometry
from .materials import MaterialLibrary
from .mesh import Mesh, MeshSettings, load_or_generate
from .model import Model, LoadCase

from .paths import runs_dir

RUNS = runs_dir()


def mesh_settings(model: Model) -> MeshSettings:
    return MeshSettings(
        size_max=model.mesh_size_max,
        size_min=model.mesh_size_min,
        curvature_nodes=model.curvature_nodes,
        part_sizes={p.part_tag: p.mesh_size for p in model.parts if p.mesh_size},
        part_min_sizes={p.part_tag: p.mesh_size_min for p in model.parts if p.mesh_size_min},
        threads=model.threads,
    )


def mesh_path(model: Model) -> Path:
    """Where a project's mesh is kept: next to its STEP file, <step>.mesh.npz."""
    return Path(model.step_path).with_suffix(".mesh.npz")


def load_or_generate_mesh(model: Model, geom: Geometry, log=print) -> Mesh:
    """The saved mesh of the project when it still matches the STEP file and the
    project's mesh settings, else a fresh mesh that is saved for next time."""
    return load_or_generate(geom, mesh_settings(model), mesh_path(model), log)


def apply_dropped(model: Model, mesh: Mesh, log=print) -> list[str]:
    """Untick parts the mesher had to leave out, so the writer and the checks ignore them."""
    names = []
    for t in getattr(mesh, "dropped", []):
        ps = model.part(t)
        if ps and ps.include:
            ps.include = False
            names.append(ps.name or f"P{t}")
    if names:
        log(f"unticked unmeshable parts: {', '.join(names)}")
    return names


def free_bodies(model: Model, mesh: Mesh, writer_or_geom: InpWriter | Geometry) -> list[str]:
    """Names of the active parts that no chain of interfaces (bonded or contact),
    fasteners or constraints connects to a constrained part. CalculiX cannot
    solve such a part: nothing holds it, so the stiffness matrix is singular.
    `writer_or_geom` supplies the face -> part lookup; a face without mesh
    surface counts as absent, as the writer skips it too."""
    if isinstance(writer_or_geom, InpWriter):
        face_part = writer_or_geom.mesh_face_part
    else:
        faces = writer_or_geom.faces

        def face_part(ftag: int) -> int:
            f = faces.get(ftag)
            if f is None or len(mesh.face_surfaces.get(ftag, ())) == 0:
                return -1
            return f.part_tag

    links = [(face_part(i.face_a), face_part(i.face_b)) for i in model.interfaces if i.kind != "ignore"]
    links += [(face_part(f.face_a), face_part(f.face_b)) for f in model.fasteners]
    grounded = grounded_parts(model, face_part, links)
    return [p.name or f"P{p.part_tag}" for p in model.active_parts() if p.part_tag not in grounded]


def cfd_study_dir(model: Model, study_name: str) -> Path:
    """Where a flow study's results live: the folder it was last run in, else the
    project's run folder."""
    from cfd.study import CFDStudy
    from cfd.pipeline import study_dir
    d = model.cfd_study(study_name)
    if d is None:
        raise RuntimeError(f"flow study '{study_name}' is not in this project")
    if d.get("result_dir") and Path(d["result_dir"]).exists():
        return Path(d["result_dir"])
    stem = Path(model.step_path).stem if model.step_path else None
    return study_dir(CFDStudy.from_dict(d), stem)


def attach_cfd_loads(model: Model, geom: Geometry, mesh: Mesh, lc: LoadCase, writer: InpWriter, log=print) -> None:
    """Map the surface pressures of every flow study a load of this case refers to onto
    the structural mesh and hand them to the writer."""
    for ld in lc.loads:
        if not ld.is_cfd or ld.cfd_study in writer.cfd_pressures:
            continue
        from cfd.mapping import map_pressures
        d = cfd_study_dir(model, ld.cfd_study)
        log(f"load '{ld.name}': mapping pressures of flow study '{ld.cfd_study}' x {ld.cfd_scale:g} ...")
        mapped = map_pressures(model, mesh, geom, d, scale=ld.cfd_scale, log=log)
        writer.cfd_pressures[ld.cfd_study] = mapped.pressures
        if not mapped.pressures:
            raise RuntimeError(f"load '{ld.name}': no exterior face of the structural mesh lies within "
                               f"{mapped.tolerance * 1e3:.1f} mm of the flow body. The flow body must sit on the "
                               f"assembly's outer skin in the same coordinates.")


def run_load_case(model: Model, geom: Geometry, mesh: Mesh, lc: LoadCase,
                  workdir: Path, lib: MaterialLibrary | None = None, log=print,
                  timeout: float | None = None) -> tuple[postprocess.Results, ccx_runner.RunResult]:
    lib = lib or MaterialLibrary()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in lc.name) or "case"
    inp = workdir / f"{safe}.inp"
    writer = InpWriter(model, mesh, lib)
    attach_cfd_loads(model, geom, mesh, lc, writer, log)
    free = free_bodies(model, mesh, writer)
    if free:
        raise RuntimeError(
            f"Cannot solve {lc.name}: {len(free)} free {'body' if len(free) == 1 else 'bodies'}: "
            f"{', '.join(free)}. Nothing connects these parts to a constrained part, so the "
            f"stiffness matrix is singular and CalculiX would stop. Untick them in Parts, join them "
            f"to a neighbour with a fastener or an interface, raise the free gap "
            f"(now {model.free_gap * 1e3:.2f} mm) and detect interfaces again, or constrain them.")
    writer.write(lc, inp)
    log(f"wrote {inp.name}")
    for wmsg in writer.warnings:
        log(f"warning: {wmsg}")
    run = ccx_runner.run(inp, threads=model.threads, log=log, timeout=timeout)
    if not run.finished:
        tail = "\n".join(run.log.splitlines()[-30:])
        raise RuntimeError(f"CalculiX failed for {lc.name}:\n{tail}")
    frd = frd_reader.read(run.frd)
    res = postprocess.evaluate(model, mesh, frd, lib, load_case=lc.name)
    res.fasteners = postprocess.evaluate_fasteners(model, mesh, frd, res, writer.fastener_info, geom)
    if not getattr(writer, "_n_stabilized", 0) and res.disconnected:
        # the 3 % rule is meant for parts held only by the soft stabilising springs. Without them a
        # part that lost its ties has a rigid-body mode: the solver either stops or returns an
        # absurd displacement (1e8 mm seen). A few per cent of the size is then a real result (the
        # DH06 nose cone moves 2.6 mm, 3 % of its size, on its flexible forward tube).
        keep = []
        for pr in res.parts:
            if (pr.name or f"P{pr.part_tag}") not in res.disconnected:
                continue
            rows = mesh.index_of(mesh.part_nodes(pr.part_tag))
            size = float(np.linalg.norm(mesh.coords[rows].max(0) - mesh.coords[rows].min(0)))
            if pr.max_disp > 0.5 * size:
                keep.append(pr.name or f"P{pr.part_tag}")
        res.disconnected = keep
    if res.disconnected:
        log(f"warning: {len(res.disconnected)} part(s) moved like free bodies, their ties found no partner in the "
            f"mesh: {', '.join(res.disconnected)}. Raise the free gap or add a fastener; their results are not valid.")
    res.reactions = run.reactions
    res.solve_seconds = run.seconds
    res.warnings = run.warnings
    return res, run
