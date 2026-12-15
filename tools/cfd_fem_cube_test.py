"""Flow -> structure chain on the cube: the pressures of the 'cube_coarse' flow study
(tools/cfd_cube_run.py first) mapped onto a steel cube fixed on its downstream face,
solved with CalculiX; the reaction must equal the flow's pressure force.
python tools/cfd_fem_cube_test.py"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfem.geometry import Geometry                      # noqa: E402
from cfem.materials import MaterialLibrary              # noqa: E402
from cfem.mesh import MeshSettings, generate            # noqa: E402
from cfem.model import Model, PartSetup, Constraint, LoadCase, Load  # noqa: E402
from cfem import pipeline                               # noqa: E402

root = Path(__file__).resolve().parents[1]
work = root / "runs" / "validation" / "cube"
step = work / "cube.step"
flow_dir = work / "cube_coarse"
geom = Geometry().load(step)
lib = MaterialLibrary()
mat = next(n for n in lib.names() if "steel" in n.lower())
print("material:", mat)
mesh = generate(geom, MeshSettings(size_max=12e-3, size_min=3e-3, curvature_nodes=8), log=print)
part = geom.parts[0]
# downstream face: the planar face with the largest x centroid
back = max(part.faces, key=lambda f: f.centroid[0])
model = Model(step_path=str(step))
model.parts = [PartSetup(part.tag, mat, part.name)]
model.constraints = [Constraint("back", [back.tag])]
model.cfd_studies = [dict(name="cube_coarse", body_step=str(step), result_dir=str(flow_dir))]
lc = LoadCase("aero", [0, 0, -1], 0.0, False, [0, 0, -1], 1)
lc.loads = [Load("aero", kind="cfd", cfd_study="cube_coarse", cfd_scale=1.0)]
model.load_cases = [lc]
res, run = pipeline.run_load_case(model, geom, mesh, lc, work / "fem_cube", lib, log=print)
print("reactions:", res.reactions)
print("max displacement [um]:", res.max_disp * 1e6, " max vM [kPa]:", res.vm.max() / 1e3)
import json
summ = json.loads((flow_dir / "summary.json").read_text())
print("flow pressure force:", np.round(summ["force_pressure"], 3), "N")
