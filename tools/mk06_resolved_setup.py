r"""Add the resolved-wall MK06 half-model study to the flow project (2026-11-10):

    python tools\mk06_resolved_setup.py [SST|SA]
    python -m cfd.batch MK06\MK06_flow.skycae.json MK06_100ms_half_resolved --ranks 8

Same body, conditions and domain as MK06_100ms_half, but prism layers on the body
(no wall function, first node at y+ 2) so the skin friction is part of the result."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfem.model import Model          # noqa: E402
from cfd.study import CFDStudy        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
project = ROOT / "MK06" / "MK06_flow.skycae.json"
turb = next((a for a in sys.argv[1:] if a in ("SST", "SA")), "SST")

model = Model.load(project)
base = next(d for d in model.cfd_studies if d["name"] == "MK06_100ms_half")
st = CFDStudy.from_dict(base)
st.name = "MK06_100ms_half_resolved"
st.numerics.turbulence = turb
st.numerics.wall_functions = False
st.numerics.cfl = 0.0
st.result_dir = str(ROOT / "runs" / "DH06-00133-V3_Habiert" / "cfd" / st.name)
st.notes = (f"Resolved wall (2026-11-10): the MK06_100ms_half body and conditions with 26 prism layers on the skin "
            f"(first layer 7 um = y+ 2, growth 1.3, 21.7 mm thick), {turb} without wall functions, so the skin "
            f"friction comes out of the solver instead of the flat-plate build-up. Surface cells 3.4 mm. The run "
            f"starts with 300 first-order iterations and restarts second order (unlimited MUSCL diverges from a "
            f"uniform start on these cells).")
model.cfd_studies = [d for d in model.cfd_studies if d.get("name") != st.name] + [st.to_dict()]
model.save(project)
print("wrote", project, "study", st.name, turb)
print(st.summary(0.683))
