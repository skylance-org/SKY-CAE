"""Replace dummy bodies (bodies that stand only for a mass: a parachute pack, a payload, an
electronics block) by distributed masses on the walls they touch.

usage: python tools/dummies_to_masses.py project.cfem.json NAME=GRAMS [NAME=GRAMS ...]

Each named part is unticked; a point mass of GRAMS at the body's centre of gravity is attached
to the faces of the other parts its interfaces touch, limited to the body's bounding box plus
2 mm, so the weight reaches the wall where the body sits. A soft dummy body bonded into a tube
adds dozens of ties with small geometric offsets; with the tube's own forces running through
them the solution lost up to 12 % of the support moment on DH06.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cfem.geometry import Geometry          # noqa: E402
from cfem.model import Model, PointMass     # noqa: E402


def main():
    path = sys.argv[1]
    m = Model.load(path)
    g = Geometry().load(m.step_path)
    for arg in sys.argv[2:]:
        name, grams = arg.rsplit("=", 1)
        ps = next((p for p in m.parts if p.name == name), None)
        if ps is None:
            print(f"no part named '{name}'")
            continue
        part = g.part_by_tag[ps.part_tag]
        own = {f.tag for f in part.faces}
        partner = []
        for i in m.interfaces:
            if i.kind == "ignore":
                continue
            if i.face_a in own and i.face_b not in own:
                partner.append(i.face_b)
            elif i.face_b in own and i.face_a not in own:
                partner.append(i.face_a)
        partner = list(dict.fromkeys(f for f in partner if m.part(g.faces[f].part_tag) and m.part(g.faces[f].part_tag).include))
        if not partner:
            # held only by bodies that are masses now (a loose disc between two packs): take the
            # faces of the active parts that enclose it, from a detection with a wide gap
            from cfem.interfaces import detect, DetectSettings
            for i in detect(g, DetectSettings(free_gap=2e-3), log=lambda *a: None):
                for mine, other in ((i.face_a, i.face_b), (i.face_b, i.face_a)):
                    po = m.part(g.faces[other].part_tag)
                    if mine in own and other not in own and po and po.include:
                        partner.append(other)
            partner = list(dict.fromkeys(partner))
        lo, hi = part.bbox[0] - 2e-3, part.bbox[1] + 2e-3
        m.point_masses = [pm for pm in m.point_masses if pm.name != f"{name} ({grams} g, body replaced)"]
        m.point_masses.append(PointMass(f"{name} ({grams} g, body replaced)", float(grams) * 1e-3,
                                        part.centroid.tolist(), partner, None, [lo.tolist(), hi.tolist()]))
        ps.include = False
        owners = sorted({ps2.name for f in partner for ps2 in m.parts if ps2.part_tag == g.faces[f].part_tag})
        print(f"{name}: unticked, {grams} g at z {part.centroid[2]*1e3:.1f} mm on {len(partner)} faces of {owners}")
    m.save(path)
    print("saved", path)


if __name__ == "__main__":
    main()
