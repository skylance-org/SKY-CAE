"""Define how the four DH03-30019-V1 brackets of the DH06 assembly are held, in a project
whose screws the simplifier removed, so they stop being free bodies.

Each bracket hangs on one ISO 1207 M1.6 x 12 screw through the hole of its fork into the
hole in the lip of its DH06-30006-V1 block; the fork straddles that lip. Modelled as
  - a bolt fastener fork hole -> lip hole (M1.6 A2-70: 571 N tension / 343 N shear) and
  - a bonded interface from the fork's slot bottom to the lip's outer face across their
    2 mm clearance (position tolerance 2.6 mm), which restrains rotation about the screw
    the way the fork does; without it the bracket would hang on a 1 mm ring of springs.
The faces are found by shape (kind, area, position relative to the bracket's radial axis),
so the script works after any re-detection or re-export that renumbers the faces.
The two ST2.2 screws beside each bracket fasten the block to the body, which is already
a detected interface and is left alone.

usage: python tools/bracket_joints.py project.cfem.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cfem.geometry import Geometry, Part, Face           # noqa: E402
from cfem.model import Model, Fastener, Interface         # noqa: E402

BRACKET, BLOCK = "DH03-30019", "DH06-30006"
# (kind, area mm2, |radial position| of the face centre mm, radial extent mm) of the joint faces
FORK_HOLE = ("Cylinder", 53.4, 33.2, 8.5)
SLOT_BOTTOM = ("Plane", 147.6, 29.0, 0.0)
LIP_HOLE = ("Cylinder", 26.4, 26.4, 1.2)
LIP_FACE = ("Plane", 28.8, 27.0, 0.0)


def find_face(part: Part, axis: int, spec, tol_area=0.25, tol_pos=0.3) -> Face:
    kind, area, pos, ext = spec
    best, best_d = None, np.inf
    for f in part.faces:
        if f.kind != kind:
            continue
        a = f.area * 1e6
        p = abs(f.centroid[axis]) * 1e3
        e = (f.bbox[1][axis] - f.bbox[0][axis]) * 1e3
        if abs(a - area) > tol_area * area or abs(p - pos) > tol_pos or abs(e - ext) > 0.5:
            continue
        d = abs(a - area) / area + abs(p - pos)
        if d < best_d:
            best, best_d = f, d
    if best is None:
        raise SystemExit(f"{part.name}: no {kind} face of about {area} mm2 at |{'xy'[axis]}| = {pos} mm")
    return best


def main(prj_path: Path) -> int:
    model = Model.load(prj_path)
    geom = Geometry().load(model.step_path)
    brackets = [p for p in geom.parts if p.name.startswith(BRACKET)]
    blocks = [p for p in geom.parts if p.name.startswith(BLOCK)]
    if not brackets:
        raise SystemExit(f"no {BRACKET} part in {Path(model.step_path).name}")
    model.fasteners = [f for f in model.fasteners if not f.name.startswith(f"M1.6 {BRACKET}")]
    model.interfaces = [i for i in model.interfaces if "fork seat" not in i.name]
    for br in brackets:
        ext = br.bbox[1] - br.bbox[0]
        axis = 0 if ext[0] > ext[1] else 1                     # the bracket's radial direction
        blk = min(blocks, key=lambda b: np.linalg.norm(b.centroid - br.centroid))
        hole = find_face(br, axis, FORK_HOLE)
        slot = find_face(br, axis, SLOT_BOTTOM)
        lip = find_face(blk, axis, LIP_HOLE)
        lipface = find_face(blk, axis, LIP_FACE)
        model.part(br.tag).include = True
        model.fasteners.append(Fastener(f"M1.6 {br.name} - {blk.name}", kind="bolt", preset="", face_a=hole.tag,
                                        face_b=lip.tag, count=1, diameter=1.6e-3, E=193e9,
                                        allow_tension=571.0, allow_shear=343.0,
                                        notes="ISO 1207 M1.6x12 A2-70: stress area 1.27 mm2 x 450 MPa proof; the one "
                                              "screw through the bracket fork into the lip of the block"))
        gap = abs(abs(slot.centroid[axis]) - abs(lipface.centroid[axis]))
        model.interfaces.append(Interface(slot.tag, lipface.tag, "bonded", gap=float(gap), overlap=1.0,
                                          name=f"{br.name} fork seat on {blk.name} lip ({gap*1e3:.1f} mm tie)"))
        print(f"{br.name} (P{br.tag}, radial {'xy'[axis]}): M1.6 fork hole F{hole.tag} -> {blk.name} lip hole F{lip.tag}; "
              f"seat tie slot bottom F{slot.tag} -> lip face F{lipface.tag}, gap {gap*1e3:.1f} mm")
    old = [s for s in model.notes.split(". ") if s and not s.startswith("Brackets ")]
    model.notes = (f"Brackets {BRACKET} x{len(brackets)}: ticked; each held by its M1.6 screw (bolt fastener, fork hole "
                   f"to block lip hole) plus a bonded tie from the fork slot bottom to the lip outer face across the "
                   f"2 mm clearance, which restrains rotation about the screw (tools/bracket_joints.py). "
                   + ". ".join(s.rstrip(".") for s in old) + ("." if old else ""))
    model.save(prj_path)
    print(f"project: {len(model.fasteners)} fasteners, {len(model.interfaces)} interfaces, "
          f"{sum(1 for p in model.parts if not p.include)} unticked parts -> {prj_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
