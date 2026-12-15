"""Benchmark 9: a block on a resting support (compression-only constraint).

Aluminium block 40 x 40 x 20 mm standing on its bottom face, which is a resting
support: the writer puts a rigid ground under it and joins the two by frictional
contact. 1 g down plus a 100 N vertical force on the top face.

  centred     : force through the centre, frictionless ground. The contact pressure
                must be uniform, p = (F + W) / A, and the ground reaction must equal
                F + W. (With friction the pressure is not uniform: the ground restrains
                the Poisson expansion, so the pressure dips below the mean in the
                middle and peaks at the edges; the integral is still exact.)
  off-centre  : force at x = 35 mm of 0..40 mm, outside the middle third, friction
                0.3, so the far edge lifts. The lifted side must show a gap and zero
                contact pressure, the ground reaction must still equal F + W, and the
                reaction's line of action must pass through the load (moment balance).

The gap is the z displacement of the face nodes (the ground is rigid at z = 0):
CalculiX writes zeros in the CONTACT block for slave nodes without an active contact
element, so COPEN cannot show an opening. Both cases are written as type 1 and must
be upgraded to type 2 by the writer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import gmsh
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cfem.frd_reader import read as read_frd                         # noqa: E402
from cfem.geometry import Geometry, ensure_gmsh                       # noqa: E402
from cfem.materials import MaterialLibrary                            # noqa: E402
from cfem.mesh import MeshSettings, generate                          # noqa: E402
from cfem.model import Model, PartSetup, Constraint, LoadCase, Load   # noqa: E402
from cfem.pipeline import run_load_case                               # noqa: E402
from cfem.units import G0                                             # noqa: E402

BX, BY, BZ = 0.040, 0.040, 0.020
F = 100.0
MAT = "Aluminium 6061-T6"
WORK = ROOT / "runs" / "bench_resting"


def make_block(path: Path) -> None:
    ensure_gmsh()
    gmsh.clear()
    gmsh.model.add("block")
    gmsh.model.occ.addBox(0, 0, 0, BX * 1e3, BY * 1e3, BZ * 1e3)
    gmsh.model.occ.synchronize()
    gmsh.model.setEntityName(3, 1, "Block")
    gmsh.write(str(path))


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    quiet = lambda *a: None                                           # noqa: E731
    lib = MaterialLibrary()
    step = WORK / "block.step"
    make_block(step)
    geom = Geometry().load(step)
    part = geom.parts[0]
    bottom = geom.face_at([BX / 2, BY / 2, 0.0], part.tag)
    top = geom.face_at([BX / 2, BY / 2, BZ], part.tag)
    mesh = generate(geom, MeshSettings(size_max=3e-3, size_min=1e-3), log=quiet)
    print(f"block {mesh.summary()}, bottom F{bottom.tag}, top F{top.tag}")
    mat = lib[MAT]
    W = mat.rho * BX * BY * BZ * G0
    A = BX * BY
    p_th = (F + W) / A

    model = Model(step_path=str(step), mesh_size_max=3e-3)
    model.parts.append(PartSetup(part.tag, MAT, part.name, 1.0))
    model.constraints.append(Constraint("table", [bottom.tag], kind="resting", friction=0.3))

    face_nodes = mesh.face_nodes[bottom.tag]
    xy = mesh.coords[mesh.index_of(face_nodes)][:, :2]
    ok = True
    for tag, x_load, mu in (("centred", BX / 2, 0.0), ("offcentre", 0.035, 0.3)):
        model.constraints[0].friction = mu
        lc = LoadCase(tag, g_direction=[0, 0, -1], g_amplitude=1.0, add_1g_down=False)   # type 1 on purpose
        lc.loads.append(Load("push", "force", [top.tag], [0.0, 0.0, -F], location=[x_load, BY / 2, BZ]))
        res, run = run_load_case(model, geom, mesh, lc, WORK, lib, log=quiet)
        inp = (WORK / f"{tag}.inp").read_text()
        frd = read_frd(run.frd)
        con = frd.contact
        if con is None:
            print(f"  no CONTACT block in the frd; blocks: {list(frd.blocks)} -> FAIL")
            return 1
        rows = np.searchsorted(frd.node_ids, face_nodes)
        cpress = con[rows, 3]
        gap = res.disp[mesh.index_of(face_nodes), 2]           # + = lifted off the ground, - = penetration
        R = np.asarray(res.reactions["FIX0"])
        er = (R[2] - (F + W)) / (F + W) * 100
        # moment balance: the ground reaction (nodal RF on the ground nodes) must act through the load
        rf = frd.blocks["FORC"]
        ground = (frd.node_ids > mesh.max_node_id) & np.isfinite(rf[:, 2]) & (np.abs(rf[:, 2]) > 0)
        x_react = float((frd.coords[ground, 0] * rf[ground, 2]).sum() / rf[ground, 2].sum())
        x_th = (F * x_load + W * BX / 2) / (F + W)
        print(f"\n[{tag}]  mu = {mu}, {run.seconds:.1f} s, max disp {res.max_disp*1e6:.3f} um, warnings: {len(res.warnings)}")
        print(f"  ground reaction  ({R[0]:.3f}, {R[1]:.3f}, {R[2]:.3f}) N   applied F + W = {F + W:.3f} N   err {er:+.3f} %")
        print(f"  reaction acts at x = {x_react*1e3:.2f} mm   load at {x_th*1e3:.2f} mm")
        print(f"  contact pressure  min {np.nanmin(cpress)/1e3:.2f}  mean {np.nanmean(cpress)/1e3:.2f}  "
              f"max {np.nanmax(cpress)/1e3:.2f} kPa   theory (F + W) / A = {p_th/1e3:.2f} kPa")
        good = abs(er) < 1.0 and abs(x_react - x_th) < 0.01 * BX and "*CONTACT PAIR" in inp and "INC=" in inp
        good &= not np.isnan(cpress).any()
        if tag == "centred":
            dev = np.abs(cpress - p_th) / p_th
            em = (np.nanmean(cpress) - p_th) / p_th * 100
            print(f"  mean pressure err {em:+.2f} %, largest nodal deviation {dev.max()*100:.2f} %, "
                  f"penetration {-gap.min()*1e9:.2f} .. {-gap.max()*1e9:.2f} nm")
            good &= abs(em) < 10 and dev.max() < 0.10 and bool((gap < 0).all())
        else:
            far = xy[:, 0] < 0.25 * BX                 # the quarter of the face away from the load
            near = xy[:, 0] > 0.9 * BX
            print(f"  far side (x < 10 mm): lifted by {gap[far].min()*1e6:.3f} .. {gap[far].max()*1e6:.3f} um, "
                  f"pressure max {np.nanmax(cpress[far])/1e3:.4f} kPa;  near edge (x > 36 mm): pressure "
                  f"{np.nanmean(cpress[near])/1e3:.1f} kPa, penetration {-gap[near].mean()*1e9:.2f} nm")
            good &= bool((gap[far] > 0).all()) and np.nanmax(cpress[far]) < 0.01 * p_th and np.nanmean(cpress[near]) > p_th
        print("  ->", "pass" if good else "FAIL")
        ok &= good
    print("\nBENCHMARK", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
