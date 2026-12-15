r"""Write the MK06 flow project (halved skin, 100 m/s, flow along -Z) for the headless runner:

    python tools\mk06_setup.py
    python -m cfd.batch MK06\MK06_flow.skycae.json --ranks 8
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfem.model import Model          # noqa: E402
from cfd.study import CFDStudy        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
project = ROOT / "MK06" / "MK06_flow.skycae.json"

st = CFDStudy(name="MK06_100ms", body_step=str(ROOT / "MK06" / "DH06-00133-V3_Habiert.step"), fidelity="medium")
st.conditions.speed = 100.0
st.conditions.altitude = 100.0
st.conditions.aoa = 0.0
st.conditions.sideslip = 0.0
st.conditions.flow_axis = "-Z"        # the body is 683 mm long along Z, nose towards -Z
st.conditions.up_axis = "+Y"
st.numerics.turbulence = "SA"         # SST + wall functions NaN in the thin gaps of this hollow skin; SA runs
st.numerics.wall_functions = True
st.notes = ("Halved skin DH06-00133-V3_Habiert.step, 100 m/s at 100 m altitude. The cut face lies on y = 0 but "
            "25 mm of body sticks out beyond it, so it is meshed as a full body (no symmetry plane). The skin is a "
            "hollow 4.5 mm shell open at the base with thin gaps inside (about 100,000 cells of air in the gaps): "
            "treat the forces as a first look only; export a filled outer skin and switch back to SST.")

model = Model.load(project) if project.exists() else Model()
model.cfd_studies = [d for d in model.cfd_studies if d.get("name") != st.name] + [st.to_dict()]
model.save(project)
print("wrote", project)
print(st.summary(0.683))
