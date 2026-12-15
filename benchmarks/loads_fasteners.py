"""Benchmarks 5-8: general loads and fasteners.

5  face force 100 N at the cantilever tip        delta = F L^3 / (3 E I)
6  pressure p on the cantilever top face         delta = (p b) L^4 / (8 E I)
7  screw holding a block (interface ignored)     axial = m a_up (tension), shear = m a_lat
8  glue holding the same block                   sigma_n = m a_up / A, tau = m a_lat / A
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from cfem.geometry import Geometry                                        # noqa: E402
from cfem.interfaces import detect, DetectSettings                        # noqa: E402
from cfem.materials import MaterialLibrary                                # noqa: E402
from cfem.mesh import MeshSettings, generate                              # noqa: E402
from cfem.model import Model, PartSetup, Constraint, LoadCase, Load, Fastener   # noqa: E402
from cfem.pipeline import run_load_case                                   # noqa: E402
from cfem.units import G0                                                 # noqa: E402
from cantilever import make_step, L, B, H                                 # noqa: E402
from two_part import make_stack                                           # noqa: E402

WORK = ROOT / "runs" / "bench_loads"
MAT = "Steel S235JR"


def beam_cases(lib) -> bool:
    step = WORK / "beam.step"
    make_step(step)
    geom = Geometry().load(step)
    part = geom.parts[0]
    root = geom.face_at([0, 0, 0], part.tag)
    tip = geom.face_at([L, 0, 0], part.tag)
    top = geom.face_at([L / 2, H / 2, 0], part.tag)
    mesh = generate(geom, MeshSettings(size_max=2.5e-3, size_min=0.5e-3), log=lambda *a: None)
    mat = lib[MAT]
    I = B * H**3 / 12
    model = Model(step_path=str(step), mesh_size_max=2.5e-3)
    model.parts.append(PartSetup(part.tag, MAT, part.name, 1.0))
    model.constraints.append(Constraint("root", [root.tag]))
    ok = True
    # 5: tip force
    F = 100.0
    lc = LoadCase("tipforce", [0, 0, 1], 0.0, False)
    lc.loads.append(Load("tip", "force", [tip.tag], [0, -F, 0]))
    res, run = run_load_case(model, geom, mesh, lc, WORK, lib, log=lambda *a: None)
    rows = np.abs(mesh.coords[:, 0] - L) < 1e-6
    d = -res.disp[rows, 1].mean()
    d_th = F * L**3 / (3 * mat.E * I)
    e = (d - d_th) / d_th * 100
    print(f"[5 tip force]  {d*1e3:.4f} mm vs {d_th*1e3:.4f} mm  err {e:+.2f} %")
    ok &= abs(e) < 3
    # 6: pressure on top face
    p = 2e4
    lc = LoadCase("pressure", [0, 0, 1], 0.0, False)
    lc.loads.append(Load("top", "pressure", [top.tag], pressure=p))
    res, run = run_load_case(model, geom, mesh, lc, WORK, lib, log=lambda *a: None)
    d = -res.disp[rows, 1].mean()
    d_th = (p * B) * L**4 / (8 * mat.E * I)
    e = (d - d_th) / d_th * 100
    print(f"[6 pressure]   {d*1e3:.4f} mm vs {d_th*1e3:.4f} mm  err {e:+.2f} %")
    ok &= abs(e) < 3
    # 5b: mass load 1 kg at 50 g lateral equals the point-mass benchmark
    lc = LoadCase("massload", [0, -1, 0], 50.0, False)
    lc.loads.append(Load("m", "mass", [tip.tag], mass=1.0))
    res, run = run_load_case(model, geom, mesh, lc, WORK, lib, log=lambda *a: None)
    d = -res.disp[rows, 1].mean()
    q = mat.rho * 50 * G0 * B * H
    d_th = q * L**4 / (8 * mat.E * I) + 50 * G0 * L**3 / (3 * mat.E * I)
    e = (d - d_th) / d_th * 100
    print(f"[5b mass load] {d*1e3:.4f} mm vs {d_th*1e3:.4f} mm  err {e:+.2f} %")
    ok &= abs(e) < 3
    return ok


def fastener_cases(lib) -> bool:
    step = WORK / "stack.step"
    make_stack(step)
    geom = Geometry().load(step)
    itfs = detect(geom, DetectSettings(free_gap=0.3e-3), log=lambda *a: None)
    assert len(itfs) == 1
    itf = itfs[0]
    lower, upper = geom.parts[0], geom.parts[1]
    fa = itf.face_a if geom.faces[itf.face_a].part_tag == lower.tag else itf.face_b
    fb = itf.face_b if fa == itf.face_a else itf.face_a
    mesh = generate(geom, MeshSettings(size_max=4e-3, size_min=1e-3), log=lambda *a: None)
    mat = lib["Aluminium 6061-T6"]
    m_up = mat.rho * 0.03 * 0.03 * 0.02
    bottom = geom.face_at([0.02, 0.02, 0.0], lower.tag)
    a_up, a_lat = 10 * G0, 3 * G0
    ok = True
    for kind in ("screw", "glue"):
        model = Model(step_path=str(step), free_gap=0.3e-3, mesh_size_max=4e-3)
        for p in geom.parts:
            model.parts.append(PartSetup(p.tag, "Aluminium 6061-T6", p.name, 1.0))
        model.constraints.append(Constraint("base", [bottom.tag]))
        itf.kind = "ignore"
        model.interfaces = [itf]
        if kind == "screw":
            model.fasteners.append(Fastener("s", "bolt", "M4 8.8", fa, fb, count=4, diameter=4e-3, E=210e9,
                                            allow_tension=5268, allow_shear=3160))
        else:
            model.fasteners.append(Fastener("g", "glue", "Epoxy", fa, fb, allow_tension_stress=25e6,
                                            allow_shear_stress=15e6))
        lc = LoadCase("pull", [0, 0, 1], 10.0, False)        # 10 g upwards: block pulls on the joint
        lc.g_direction = [a_lat / a_up, 0, 1]
        lc.g_amplitude = float(np.hypot(a_lat, a_up) / G0)
        res, run = run_load_case(model, geom, mesh, lc, WORK, lib, log=lambda *a: None)
        fr = res.fasteners[0]
        if kind == "screw":
            ax_th, sh_th = m_up * a_up / 4, m_up * a_lat / 4
            ea = (fr.axial - ax_th) / ax_th * 100
            es = (fr.shear - sh_th) / sh_th * 100
            print(f"[7 screw x4]   axial {fr.axial:.3f} N vs {ax_th:.3f} N ({ea:+.1f} %)   shear {fr.shear:.3f} N vs {sh_th:.3f} N ({es:+.1f} %)  SF {fr.sf:.0f}  {run.seconds:.1f} s")
            ok &= abs(ea) < 5 and abs(es) < 5
        else:
            A = 0.03 * 0.03
            sn_th, st_th = m_up * a_up / A, m_up * a_lat / A
            ea = (fr.sigma_n - sn_th) / sn_th * 100
            es = (fr.tau - st_th) / st_th * 100
            print(f"[8 glue]       sigma_n {fr.sigma_n/1e3:.2f} kPa vs {sn_th/1e3:.2f} kPa ({ea:+.1f} %)   tau {fr.tau/1e3:.2f} kPa vs {st_th/1e3:.2f} kPa ({es:+.1f} %)  SF {fr.sf:.0f}")
            ok &= abs(ea) < 10 and abs(es) < 10
    return ok


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    lib = MaterialLibrary()
    ok = beam_cases(lib)
    ok &= fastener_cases(lib)
    print("\nBENCHMARK", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
