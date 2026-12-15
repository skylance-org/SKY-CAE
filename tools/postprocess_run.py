"""Headless post-processing of a solved load case (no Qt): rebuild the mesh from
the .inp, read the .frd, evaluate parts and fasteners, write the HTML report.

usage: python tools/postprocess_run.py project.cfem.json [--case NAME] [--no-plots]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfem import frd_reader, postprocess, report   # noqa: E402
from cfem.ccx_runner import read_reactions          # noqa: E402
from cfem.ccx_writer import InpWriter               # noqa: E402
from cfem.geometry import Geometry                  # noqa: E402
from cfem.inp_mesh import mesh_from_inp             # noqa: E402
from cfem.materials import MaterialLibrary          # noqa: E402
from cfem.model import Model                        # noqa: E402
from cfem.paths import runs_dir                     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--case", default=None)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    model = Model.load(args.project)
    lib = MaterialLibrary()
    lc = next((l for l in model.load_cases if l.name == args.case), model.load_cases[0])
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in lc.name) or "case"
    work = runs_dir() / Path(model.step_path).stem
    inp, frd = work / f"{safe}.inp", work / f"{safe}.frd"
    print("mesh from", inp.name, "...")
    mesh = mesh_from_inp(inp)
    print(f"  {mesh.summary()}")
    geom = Geometry().load(model.step_path)
    print("reading", frd.name, "...")
    res_frd = frd_reader.read(frd)
    res = postprocess.evaluate(model, mesh, res_frd, lib, load_case=lc.name)
    writer = InpWriter(model, mesh, lib)
    writer._fasteners(lambda s: None)          # only to collect the connector bookkeeping
    res.fasteners = postprocess.evaluate_fasteners(model, mesh, res_frd, res, writer.fastener_info, geom)
    res.reactions = read_reactions(work / f"{safe}.dat")
    print(f"max displacement {res.max_disp*1e3:.3f} mm; reactions {res.reactions}")
    for p in sorted(res.parts, key=lambda p: p.sf)[:12]:
        print(f"  {p.name[:34]:<34} vM {p.max_vm/1e6:7.2f} MPa  s1 {p.max_s1/1e6:7.2f}  disp {p.max_disp*1e3:6.3f} mm  "
              f"SF {min(p.sf, 999):6.2f}  cross {min(p.sf_cross or 999, 999):6.2f}  {p.status_text}")
    for f in res.fasteners:
        print(f"  fastener {f.name}: axial {f.axial:.1f} N shear {f.shear:.1f} N SF {min(f.sf, 999):.1f} {f.status_text}")
    out = report.build(model, geom, mesh, [res], work / "report", lib, title=Path(model.step_path).stem,
                       images=not args.no_plots, log=print)
    print("report:", out)


if __name__ == "__main__":
    main()
