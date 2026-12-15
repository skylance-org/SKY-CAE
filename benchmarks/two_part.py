"""Benchmark 3: the same cantilever split into two solids, joined by boundary
recognition + *TIE. Variants: (a) exact touching, (b) 0.1 mm gap,
(c) 0.1 mm interference. All must reproduce the one-piece beam.

Benchmark 4: two stacked blocks with frictional contact under 10 g down plus
2 g lateral. Checks that Level 2 runs, converges, and the reaction equals the
total weight.
"""
from __future__ import annotations

import sys
from pathlib import Path

import gmsh
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cfem.geometry import Geometry, ensure_gmsh                     # noqa: E402
from cfem.interfaces import detect, DetectSettings                   # noqa: E402
from cfem.materials import MaterialLibrary                           # noqa: E402
from cfem.mesh import MeshSettings, generate                         # noqa: E402
from cfem.model import Model, PartSetup, Constraint, LoadCase        # noqa: E402
from cfem.pipeline import run_load_case                              # noqa: E402
from cfem.units import G0                                            # noqa: E402

L, B, H = 0.200, 0.020, 0.010
NG = 50.0
MAT = "Steel S235JR"
WORK = ROOT / "runs" / "bench_two_part"


def make_split_beam(path: Path, offset_mm: float) -> None:
    """Two boxes along x; second starts at 100 + offset mm (negative = overlap)."""
    ensure_gmsh()
    gmsh.clear()
    gmsh.model.add("split")
    half = L * 1e3 / 2
    gmsh.model.occ.addBox(0, -H / 2 * 1e3, -B / 2 * 1e3, half, H * 1e3, B * 1e3)
    gmsh.model.occ.addBox(half + offset_mm, -H / 2 * 1e3, -B / 2 * 1e3, half - offset_mm, H * 1e3, B * 1e3)
    gmsh.model.occ.synchronize()
    gmsh.write(str(path))


def make_stack(path: Path) -> None:
    ensure_gmsh()
    gmsh.clear()
    gmsh.model.add("stack")
    gmsh.model.occ.addBox(0, 0, 0, 40, 40, 20)      # lower
    gmsh.model.occ.addBox(5, 5, 20, 30, 30, 20)     # upper, resting on lower
    gmsh.model.occ.synchronize()
    gmsh.write(str(path))


def theory(mat):
    a = NG * G0
    I = B * H**3 / 12
    q = mat.rho * a * B * H
    return q * L**4 / (8 * mat.E * I)


def split_case(tag: str, offset_mm: float, lib) -> bool:
    step = WORK / f"split_{tag}.step"
    make_split_beam(step, offset_mm)
    geom = Geometry().load(step)
    print(geom.summary())
    itfs = detect(geom, DetectSettings(free_gap=0.3e-3))
    for i in itfs:
        print(f"  interface {i.name}: gap {i.gap*1e3:+.3f} mm overlap {i.overlap:.2f}")
    if len(itfs) != 1:
        print("  expected exactly one interface ->", "FAIL")
        return False
    mesh = generate(geom, MeshSettings(size_max=2.5e-3, size_min=0.5e-3))
    model = Model(step_path=str(step), free_gap=0.3e-3, mesh_size_max=2.5e-3)
    for p in geom.parts:
        model.parts.append(PartSetup(p.tag, MAT, p.name, 1.0))
    root = geom.face_at([0, 0, 0], geom.parts[0].tag)
    model.constraints.append(Constraint("root", [root.tag]))
    model.interfaces = itfs
    lc = LoadCase("lateral", g_direction=[0, -1, 0], g_amplitude=NG, add_1g_down=False)
    res, run = run_load_case(model, geom, mesh, lc, WORK, lib)
    tip = np.abs(mesh.coords[:, 0] - L) < 1e-6
    d_fem = -res.disp[tip, 1].mean()
    d_th = theory(lib[MAT])
    ry = res.reactions["FIX0"][1]
    total = lib[MAT].rho * NG * G0 * B * H * (L - offset_mm * 1e-3)
    ed = (d_fem - d_th) / d_th * 100
    er = (ry - total) / total * 100
    print(f"  [{tag}] tip {d_fem*1e3:.4f} mm vs theory {d_th*1e3:.4f} mm  err {ed:+.2f} %   reaction err {er:+.2f} %  ({run.seconds:.1f} s)")
    ok = abs(ed) < 3 and abs(er) < 1
    print("  ->", "pass" if ok else "FAIL")
    return ok


def stack_case(lib) -> bool:
    step = WORK / "stack.step"
    make_stack(step)
    geom = Geometry().load(step)
    print(geom.summary())
    itfs = detect(geom, DetectSettings(free_gap=0.3e-3))
    for i in itfs:
        print(f"  interface {i.name}: gap {i.gap*1e3:+.3f} mm overlap {i.overlap:.2f}")
        i.kind = "contact"
        i.friction = 0.3
    if len(itfs) != 1:
        print("  expected exactly one interface ->", "FAIL")
        return False
    mesh = generate(geom, MeshSettings(size_max=4e-3, size_min=1e-3))
    model = Model(step_path=str(step), free_gap=0.3e-3, mesh_size_max=4e-3)
    for p in geom.parts:
        model.parts.append(PartSetup(p.tag, "Aluminium 6061-T6", p.name, 1.0))
    bottom = geom.face_at([0.020, 0.020, 0.0], geom.parts[0].tag)
    model.constraints.append(Constraint("base", [bottom.tag]))
    model.interfaces = itfs
    lc = LoadCase("down10_lat2", g_direction=[1, 0, 0], g_amplitude=2.0, add_1g_down=True,
                  down_direction=[0, 0, -1], level=2)
    # 10 g down: scale the down vector through amplitude trick -> use explicit vector instead
    lc = LoadCase("down10_lat2", g_direction=[2, 0, -10], g_amplitude=float(np.sqrt(104)),
                  add_1g_down=False, level=2)
    res, run = run_load_case(model, geom, mesh, lc, WORK, lib)
    mat = lib["Aluminium 6061-T6"]
    m_total = mat.rho * (0.04 * 0.04 * 0.02 + 0.03 * 0.03 * 0.02)
    rz = res.reactions["FIX0"][2]
    rx = res.reactions["FIX0"][0]
    ez = (rz - m_total * 10 * G0) / (m_total * 10 * G0) * 100
    ex = (rx + m_total * 2 * G0) / (m_total * 2 * G0) * 100
    upper_nodes = mesh.index_of(mesh.part_nodes(geom.parts[1].tag))
    slide = res.disp[upper_nodes, 0].max()
    print(f"  reaction Rz {rz:.2f} N (err {ez:+.2f} %), Rx {rx:.2f} N (err {ex:+.2f} %), upper block x-shift {slide*1e6:.1f} um, {run.seconds:.1f} s")
    # reactions are reported net of the gravity lumped onto the fixed nodes (ccx convention), hence 5 %
    ok = abs(ez) < 5 and abs(ex) < 5 and slide < 50e-6
    print("  ->", "pass" if ok else "FAIL")
    return ok


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    lib = MaterialLibrary()
    ok = True
    ok &= split_case("touch", 0.0, lib)
    ok &= split_case("gap", 0.1, lib)
    ok &= split_case("press", -0.1, lib)
    ok &= stack_case(lib)
    print("\nBENCHMARK", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
