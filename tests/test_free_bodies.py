"""Pre-solve connectivity check (cfem.pipeline.free_bodies). No GUI.

Two stacked blocks (benchmarks/two_part.py make_stack), the lower one fixed at
its base. With the detected interface set to ignore and no fastener the upper
block touches nothing: the check must name it and run_load_case must refuse to
solve before writing the .inp. A fastener, or a bonded / contact interface,
grounds it again, and the solve then runs.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from cfem.ccx_writer import InpWriter                                     # noqa: E402
from cfem.geometry import Geometry                                        # noqa: E402
from cfem.interfaces import detect, DetectSettings                        # noqa: E402
from cfem.materials import MaterialLibrary                                # noqa: E402
from cfem.mesh import MeshSettings, generate                              # noqa: E402
from cfem.model import Model, PartSetup, Constraint, LoadCase, Fastener   # noqa: E402
from cfem.pipeline import free_bodies, run_load_case                      # noqa: E402
from two_part import make_stack                                           # noqa: E402

WORK = ROOT / "runs" / "test_free_bodies"
MAT = "Aluminium 6061-T6"


def quiet(*a):
    pass


def build(step: Path, geom: Geometry, itf, bottom_tag: int) -> Model:
    model = Model(step_path=str(step), free_gap=0.3e-3, mesh_size_max=4e-3)
    for p in geom.parts:
        model.parts.append(PartSetup(p.tag, MAT, p.name, 1.0))
    model.constraints.append(Constraint("base", [bottom_tag]))
    model.interfaces = [itf]
    return model


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    lib = MaterialLibrary()
    step = WORK / "stack.step"
    make_stack(step)
    geom = Geometry().load(step)
    itfs = detect(geom, DetectSettings(free_gap=0.3e-3), log=quiet)
    assert len(itfs) == 1, f"expected one interface, got {len(itfs)}"
    itf = itfs[0]
    lower, upper = sorted(geom.parts, key=lambda p: p.centroid[2])
    # fastener faces: a on the lower block, b on the upper one (as in benchmark 7)
    fa = itf.face_a if geom.faces[itf.face_a].part_tag == lower.tag else itf.face_b
    fb = itf.face_b if fa == itf.face_a else itf.face_a
    mesh = generate(geom, MeshSettings(size_max=4e-3, size_min=1e-3), log=quiet)
    bottom = geom.face_at([0.02, 0.02, 0.0], lower.tag)
    lc = LoadCase("down", [0, 0, -1], 1.0, False)
    inp = WORK / "down.inp"
    inp.unlink(missing_ok=True)
    checks = []

    # 1. interface ignored, no fastener: the upper block is a free body
    itf.kind = "ignore"
    model = build(step, geom, itf, bottom.tag)
    writer = InpWriter(model, mesh, lib)
    checks.append(("ignored interface: upper block named (writer lookup)",
                   free_bodies(model, mesh, writer) == [upper.name]))
    checks.append(("ignored interface: upper block named (geometry lookup)",
                   free_bodies(model, mesh, geom) == [upper.name]))
    try:
        run_load_case(model, geom, mesh, lc, WORK, lib, log=quiet)
        msg = ""
    except RuntimeError as e:
        msg = str(e)
    print(f"  message: {msg}")
    checks.append(("run_load_case refuses and names the block",
                   upper.name in msg and "fastener" in msg and "free gap" in msg))
    checks.append(("no .inp written before the check", not inp.exists()))

    # 2. an unticked part is not reported; without any constraint both blocks are free
    model.part(upper.tag).include = False
    checks.append(("unticked part not reported", free_bodies(model, mesh, geom) == []))
    model.part(upper.tag).include = True
    model.constraints = []
    checks.append(("no constraint: both blocks named",
                   set(free_bodies(model, mesh, geom)) == {lower.name, upper.name}))

    # 3. a bonded or contact interface grounds the upper block
    for kind in ("bonded", "contact"):
        itf.kind = kind
        model = build(step, geom, itf, bottom.tag)
        checks.append((f"{kind} interface grounds it", free_bodies(model, mesh, geom) == []))

    # 4. a fastener across the ignored interface grounds it, and the solve runs
    itf.kind = "ignore"
    model = build(step, geom, itf, bottom.tag)
    model.fasteners.append(Fastener("s", "bolt", "M4 8.8", fa, fb, count=4, diameter=4e-3, E=210e9,
                                    allow_tension=5268, allow_shear=3160))
    checks.append(("fastener grounds it (writer lookup)",
                   free_bodies(model, mesh, InpWriter(model, mesh, lib)) == []))
    checks.append(("fastener grounds it (geometry lookup)", free_bodies(model, mesh, geom) == []))
    res, run = run_load_case(model, geom, mesh, lc, WORK, lib, log=quiet)
    checks.append(("solve runs with the fastener", run.finished and res.max_disp > 0 and inp.exists()))

    ok = all(c[1] for c in checks)
    for name, good in checks:
        print(f"  {'pass' if good else 'FAIL'}  {name}")
    print("FREE BODIES", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
