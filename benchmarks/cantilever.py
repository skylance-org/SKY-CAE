"""Benchmark 1 and 2: steel cantilever beam under lateral acceleration.

Beam: L x b x h = 200 x 20 x 10 mm, fixed at x = 0, loaded by n g in -y
(h = 10 mm is the thickness in the load direction).

Case A  self weight only       : delta = q L^4 / (8 E I),  sigma_root = q L^2 / (2 W)
Case B  + 1 kg point mass tip  : delta += F L^3 / (3 E I),  sigma_root += F L / W
with q = rho g A, I = b h^3 / 12, W = b h^2 / 6, F = m a.

The STEP is written by gmsh and re-imported, so the real import path is tested.
"""
from __future__ import annotations

import sys
from pathlib import Path

import gmsh
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cfem.geometry import Geometry, ensure_gmsh          # noqa: E402
from cfem.materials import MaterialLibrary                # noqa: E402
from cfem.mesh import MeshSettings, generate              # noqa: E402
from cfem.model import Model, PartSetup, Constraint, LoadCase, PointMass   # noqa: E402
from cfem.pipeline import run_load_case                   # noqa: E402
from cfem.units import G0                                 # noqa: E402

L, B, H = 0.200, 0.020, 0.010
NG = 50.0
TIP_MASS = 1.0
MAT = "Steel S235JR"
WORK = ROOT / "runs" / "bench_cantilever"


def make_step(path: Path) -> None:
    ensure_gmsh()
    gmsh.clear()
    gmsh.model.add("beam")
    gmsh.model.occ.addBox(0, -H / 2 * 1e3, -B / 2 * 1e3, L * 1e3, H * 1e3, B * 1e3)
    gmsh.model.occ.synchronize()
    gmsh.model.setEntityName(3, 1, "CantileverBeam")
    gmsh.write(str(path))


def analytic(mat, with_mass: bool):
    a = NG * G0
    A = B * H
    I = B * H**3 / 12
    W = B * H**2 / 6
    q = mat.rho * a * A
    d = q * L**4 / (8 * mat.E * I)
    M = q * L**2 / 2
    if with_mass:
        F = TIP_MASS * a
        d += F * L**3 / (3 * mat.E * I)
        M += F * L
    return d, M / W


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    step = WORK / "cantilever.step"
    make_step(step)
    geom = Geometry().load(step)
    print(geom.summary())
    part = geom.parts[0]
    # faces: pick by centroid
    root = geom.face_at([0.0, 0.0, 0.0], part.tag)
    tip = geom.face_at([L, 0.0, 0.0], part.tag)
    print(f"root face F{root.tag}  tip face F{tip.tag}")

    lib = MaterialLibrary()
    mat = lib[MAT]
    mesh = generate(geom, MeshSettings(size_max=2.5e-3, size_min=0.5e-3, curvature_nodes=12))

    model = Model(step_path=str(step))
    model.parts.append(PartSetup(part_tag=part.tag, material=MAT, name=part.name, target_sf=1.0))
    model.constraints.append(Constraint("root", [root.tag], [True, True, True]))
    model.mesh_size_max = 2.5e-3
    lcA = LoadCase("A_selfweight", g_direction=[0, -1, 0], g_amplitude=NG, add_1g_down=False)
    lcB = LoadCase("B_tipmass", g_direction=[0, -1, 0], g_amplitude=NG, add_1g_down=False)

    ok = True
    # ---- case A
    resA, runA = run_load_case(model, geom, mesh, lcA, WORK, lib)
    ok &= report("A self weight", geom, mesh, resA, runA, mat, analytic(mat, False), mat.rho * NG * G0 * B * H * L)

    # ---- case B
    model.point_masses.append(PointMass("tip", TIP_MASS, [L, 0.0, 0.0], [tip.tag]))
    resB, runB = run_load_case(model, geom, mesh, lcB, WORK, lib)
    ok &= report("B tip mass", geom, mesh, resB, runB, mat, analytic(mat, True),
                 mat.rho * NG * G0 * B * H * L + TIP_MASS * NG * G0)
    print("\nBENCHMARK", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def report(title, geom, mesh, res, run, mat, ana, total_load):
    d_ana, s_ana = ana
    # tip deflection: nodes on the tip face, average y displacement
    tip_nodes = [n for n in mesh.node_ids[np.abs(mesh.coords[:, 0] - L) < 1e-6]]
    rows = mesh.index_of(tip_nodes)
    d_fem = -res.disp[rows, 1].mean()
    # bending stress: sxx on the top surface (y=+H/2) at x = 0.1 L, compare to M(x)/W
    x0 = 0.1 * L
    sel = (np.abs(mesh.coords[:, 1] - H / 2) < 1e-6) & (np.abs(mesh.coords[:, 0] - x0) < 2.5e-3)
    s_fem = res.stress[sel, 0].mean()
    # analytic moment at x0 : self weight part scales with (L-x0)^2 / L^2, point load with (L-x0)/L
    # reconstruct from the two contributions
    A = B * H
    I = B * H**3 / 12
    W = B * H**2 / 6
    q = mat.rho * NG * G0 * A
    M0 = q * (L - x0) ** 2 / 2
    if "B" in title:
        M0 += TIP_MASS * NG * G0 * (L - x0)
    s_ana_x0 = M0 / W
    ry = res.reactions.get("FIX0", [np.nan] * 3)[1]
    ed = (d_fem - d_ana) / d_ana * 100
    es = (s_fem - s_ana_x0) / s_ana_x0 * 100
    er = (ry - total_load) / total_load * 100
    print(f"\n[{title}]  solve {run.seconds:.1f} s, {mesh.summary()}")
    print(f"  tip deflection   FEM {d_fem*1e3:8.4f} mm   theory {d_ana*1e3:8.4f} mm   err {ed:+.2f} %")
    print(f"  sigma_xx @0.1L   FEM {s_fem/1e6:8.2f} MPa  theory {s_ana_x0/1e6:8.2f} MPa  err {es:+.2f} %")
    print(f"  reaction Fy      FEM {ry:10.2f} N    applied {total_load:10.2f} N    err {er:+.3f} %")
    print(f"  root max vM {res.parts[0].max_vm/1e6:.1f} MPa (theory at root {s_ana/1e6:.1f} MPa, FEM has corner concentration)")
    passed = abs(ed) < 3 and abs(es) < 5 and abs(er) < 0.5
    print("  ->", "pass" if passed else "FAIL")
    return passed


if __name__ == "__main__":
    sys.exit(main())
