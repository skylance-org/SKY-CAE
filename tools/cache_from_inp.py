"""Make the mesh of a written CalculiX input the project's cached mesh, so the app
and the batch runner load exactly the mesh a saved result belongs to.

usage: python tools/cache_from_inp.py project.cfem.json [--case NAME]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfem.inp_mesh import mesh_from_inp               # noqa: E402
from cfem.model import Model                          # noqa: E402
from cfem.paths import runs_dir                       # noqa: E402
from cfem.pipeline import mesh_settings, mesh_path    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("project")
ap.add_argument("--case", default=None)
args = ap.parse_args()
model = Model.load(args.project)
lc = next((l for l in model.load_cases if l.name == args.case), model.load_cases[0])
safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in lc.name) or "case"
inp = runs_dir() / Path(model.step_path).stem / f"{safe}.inp"
mesh = mesh_from_inp(inp)
mesh.settings = mesh_settings(model)
out = mesh.save(mesh_path(model), model.step_path)
print(f"{mesh.summary()} -> {out} ({out.stat().st_size/1e6:.0f} MB)")
