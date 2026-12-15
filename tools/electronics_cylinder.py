"""Replace an electronics stack inside a tubular body by a carrier cylinder.

The real stack (boards, spacers, cells) is awkward to mesh and, once the simplifier has
dropped the spacers that pressed it against the tube, it floats free inside the body. The
shortcut: one solid cylinder along the tube axis with a radial clearance to the bore
(default 1 mm, i.e. 2 mm in diameter) except at rings that are as large as the bore, so
only the ring surfaces touch the shell. The electronics mass becomes a point mass on the
cylinder; the cylinder itself gets a stiff, practically massless material.

usage:
  python tools/electronics_cylinder.py simplified.stp [out.stp] [--replace REGEX] [--tube NAME]
      [--mass 125] [--z0 Z] [--z1 Z] [--rings z1,z2,...] [--ring-height 10] [--clearance 1.0]
      [--name NAME] [--material NAME] [--no-project]

  --replace      regex over part names; matching solids are removed (default: the DH05-70139 boards)
  --tube         the body the cylinder sits in (default DH05-70137-V7); its bore radius is measured
  --z0 / --z1    cylinder bottom / top in mm (default: the z range of the replaced parts)
  --rings        ring centre heights in mm. Default: the levels of the unnamed spacer bodies that the
                 simplifier's report lists inside the cylinder range; one ring at each end if none
  --ring-height  ring height in mm (default 10); rings are clipped to the cylinder range
  --clearance    radial gap between cylinder and bore in mm (default 1.0 = 2 mm in diameter)

Writes out.stp with every part name preserved, out.report.json (the simplifier's report without
the spacers that the rings now stand for) and, unless --no-project, out.cfem.json through
tools/project_from_report.py --detect, with the cylinder's material set and the point mass added.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import gmsh
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from cfem.geometry import Geometry, Part                      # noqa: E402
from cfem.materials import MaterialLibrary                    # noqa: E402
from cfem.model import Model, PointMass                       # noqa: E402
from simplify_step import BREP_SUB_RE                         # noqa: E402

DUMMY = "Dummy carrier (stiff, massless)"


def coaxial_radius(ftag: int, cx: float, cy: float) -> tuple[float, float]:
    """Mean and spread of the distance to the axis (cx, cy) over samples of the face (model units)."""
    b = gmsh.model.getParametrizationBounds(2, ftag)
    rs = []
    for u in np.linspace(b[0][0], b[1][0], 5)[1:-1]:
        for v in np.linspace(b[0][1], b[1][1], 5)[1:-1]:
            x, y, _ = gmsh.model.getValue(2, ftag, [u, v])
            rs.append(np.hypot(x - cx, y - cy))
    return float(np.mean(rs)), float(np.std(rs))


def bore_radius(tube: Part, cx: float, cy: float, s: float) -> tuple[float, float, dict[float, float]]:
    """Bore and outer radius (mm) of a tube: its coaxial cylindrical faces grouped by radius; the
    outer surface is the largest radius, the bore the largest area below it."""
    groups: dict[float, float] = defaultdict(float)
    for f in tube.faces:
        if f.kind != "Cylinder":
            continue
        r, sd = coaxial_radius(f.tag, cx, cy)
        if sd < 0.05:
            groups[round(r, 2)] += f.area / s**2
    if not groups:
        raise SystemExit(f"{tube.name} has no cylindrical face around the z axis; is it the tube?")
    outer = max(groups)
    inner = {r: a for r, a in groups.items() if r < outer - 0.5}
    if not inner:
        raise SystemExit(f"{tube.name}: no bore found inside the outer radius {outer:.2f} mm")
    return max(inner, key=inner.get), outer, dict(groups)


def spacer_levels(report: dict, z0: float, z1: float, cx: float, cy: float, r_max: float,
                  cluster: float = 1.0) -> tuple[list[float], list[dict]]:
    """z levels (mm) of the unnamed bodies the simplifier dropped inside the cylinder envelope,
    clustered within `cluster` mm, and those bodies."""
    inside = []
    for r in report.get("dropped", []):
        c = r["centroid_mm"]
        if r["cls"] == "unnamed" and z0 - cluster <= c[2] <= z1 + cluster and np.hypot(c[0] - cx, c[1] - cy) < r_max:
            inside.append(r)
    zs = sorted(r["centroid_mm"][2] for r in inside)
    levels: list[list[float]] = []
    for z in zs:
        if levels and z - levels[-1][-1] <= cluster:
            levels[-1].append(z)
        else:
            levels.append([z])
    return [float(np.mean(l)) for l in levels], inside


def mock_disc(geom: Geometry, part: Part, cx: float, cy: float, rods: list[Part], hole_gap: float) -> tuple[int, dict]:
    """Replace a disc-like part (a plate that will not mesh) by a plain disc with the
    same outer contact surfaces: radius = its largest coaxial cylindrical face, same
    z range, every larger coaxial face kept as a lug beyond the chord where it starts,
    and a hole (rod radius + hole_gap) for every rod of `rods` that passes through it.
    Pockets and chamfers are dropped. Returns the OCC volume tag and a summary."""
    s = geom.scale
    lo, hi = part.bbox / s
    z0, z1 = float(lo[2]), float(hi[2])
    occ = gmsh.model.occ
    groups: dict[float, float] = defaultdict(float)
    radius_of: dict[int, float] = {}
    for f in part.faces:
        if f.kind != "Cylinder":
            continue
        r, sd = coaxial_radius(f.tag, cx, cy)
        if sd < 0.05:
            groups[round(r, 2)] += f.area / s**2
            radius_of[f.tag] = round(r, 2)
    if not groups:
        raise SystemExit(f"{part.name}: no cylindrical face around the axis, cannot mock it as a disc")
    r_disc = max(groups, key=groups.get)
    pieces = [(3, occ.addCylinder(cx, cy, z0, 0, 0, z1 - z0, r_disc))]
    lugs = []
    for r_lug, area in sorted(groups.items()):
        if r_lug <= r_disc + 0.1 or area < 5:
            continue
        faces = [f for f in part.faces if radius_of.get(f.tag) == r_lug]
        c = np.mean([f.centroid / s for f in faces], axis=0)[:2] - [cx, cy]
        d = c / np.linalg.norm(c)
        corners = []
        for f in faces:
            flo, fhi = f.bbox / s
            corners += [[x - cx, y - cy] for x in (flo[0], fhi[0]) for y in (flo[1], fhi[1])]
        chord = float(min(np.dot(p, d) for p in corners))
        R = r_lug + 1.0
        box = occ.addBox(chord, -R, z0, R - chord, 2 * R, z1 - z0)
        ang = float(np.arctan2(d[1], d[0]))
        if abs(ang) > 1e-9:
            occ.rotate([(3, box)], 0, 0, 0, 0, 0, 1, ang)
        occ.translate([(3, box)], cx, cy, 0)
        cyl = occ.addCylinder(cx, cy, z0, 0, 0, z1 - z0, r_lug)
        lug, _ = occ.intersect([(3, cyl)], [(3, box)], removeObject=True, removeTool=True)
        pieces += lug
        lugs.append(dict(r=r_lug, chord=round(chord, 2), direction=[round(float(x), 3) for x in d]))
    solid = pieces[:1]
    if len(pieces) > 1:
        solid, _ = occ.fuse(pieces[:1], pieces[1:], removeObject=True, removeTool=True)
    holes = []
    for rod in rods:
        rc = rod.centroid / s
        rlo, rhi = rod.bbox / s
        if rlo[2] > z0 or rhi[2] < z1 or np.hypot(rc[0] - cx, rc[1] - cy) > r_disc:
            continue
        r_rod = float(rhi[0] - rlo[0]) / 2
        holes.append((3, occ.addCylinder(rc[0], rc[1], z0 - 1, 0, 0, z1 - z0 + 2, r_rod + hole_gap)))
    if holes:
        solid, _ = occ.cut(solid, holes, removeObject=True, removeTool=True)
    if len(solid) != 1 or solid[0][0] != 3:
        raise SystemExit(f"{part.name}: the mock disc did not come out as one solid ({solid})")
    return solid[0][1], dict(r=r_disc, z=(round(z0, 2), round(z1, 2)), lugs=lugs, holes=len(holes))


def inject_names(out: Path, solids: list[tuple[str, float, np.ndarray]]) -> int:
    """gmsh writes STEP solids without names. Re-import the file, match every solid in file
    order to the model's solids by volume and centroid, and write the names into the
    MANIFOLD_SOLID_BREP entities in that order (where cfem.step_names reads them back)."""
    gmsh.model.add("verify")
    gmsh.model.setCurrent("verify")
    gmsh.model.occ.importShapes(str(out), highestDimOnly=True)
    gmsh.model.occ.synchronize()
    order = []
    unused = list(range(len(solids)))
    for d, t in gmsh.model.getEntities(3):
        v = gmsh.model.occ.getMass(3, t)
        c = np.array(gmsh.model.occ.getCenterOfMass(3, t))
        score = {i: abs(solids[i][1] - v) / max(v, 1.0) + np.linalg.norm(solids[i][2] - c) for i in unused}
        best = min(score, key=score.get)
        if score[best] > 1e-3 + 0.01:
            raise SystemExit(f"solid {t} in {out.name} (V={v:.1f} mm3 at {np.round(c, 2)}) matches no model solid")
        order.append(solids[best][0])
        unused.remove(best)
    if unused:
        raise SystemExit(f"{len(unused)} solids missing in the written file: {[solids[i][0] for i in unused]}")
    it = iter(order)

    def sub(m):
        return f"{m.group(1)}'{next(it).replace(chr(39), chr(39) * 2)}'"
    txt, n = re.subn(BREP_SUB_RE, sub, out.read_text(encoding="utf-8", errors="replace"))
    if n != len(order):
        raise SystemExit(f"{n} solid entities in {out.name} but {len(order)} solids in the model")
    out.write_text(txt, encoding="utf-8")
    return n


def components(geom: Geometry, model: Model) -> list[set[int]]:
    """Groups of parts linked by non-ignored interfaces (fasteners too)."""
    adj = defaultdict(set)
    links = [(geom.faces[i.face_a].part_tag, geom.faces[i.face_b].part_tag) for i in model.interfaces if i.kind != "ignore"]
    links += [(geom.faces[f.face_a].part_tag, geom.faces[f.face_b].part_tag) for f in model.fasteners]
    for a, b in links:
        adj[a].add(b)
        adj[b].add(a)
    seen, out = set(), []
    for p in geom.parts:
        if p.tag in seen:
            continue
        comp, stack = set(), [p.tag]
        while stack:
            t = stack.pop()
            if t in comp:
                continue
            comp.add(t)
            stack.extend(adj[t] - comp)
        seen |= comp
        out.append(comp)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--replace", default=r"^DH05-70139")
    ap.add_argument("--tube", default="DH05-70137-V7")
    ap.add_argument("--mass", type=float, default=125.0, help="electronics mass in g")
    ap.add_argument("--z0", type=float, default=None)
    ap.add_argument("--z1", type=float, default=None)
    ap.add_argument("--rings", default="")
    ap.add_argument("--ring-height", type=float, default=10.0)
    ap.add_argument("--clearance", type=float, default=1.0)
    ap.add_argument("--name", default="Electronics cylinder")
    ap.add_argument("--material", default=DUMMY)
    ap.add_argument("--disc", default="", help="regex over part names: plates that will not mesh, replaced by plain "
                                                "discs with the same rim, lugs and rod holes (see mock_disc)")
    ap.add_argument("--rods", default="", help="regex over part names: rods that pass through the --disc plates")
    ap.add_argument("--hole-gap", type=float, default=0.2, help="radial clearance of the rod holes in mm")
    ap.add_argument("--no-project", action="store_true")
    ap.add_argument("--project-only", action="store_true",
                    help="keep out.stp and out.report.json from an earlier run and only rebuild out.cfem.json, "
                         "reusing its interfaces (e.g. after a change in how point masses are attached)")
    a = ap.parse_args()
    src = Path(a.src)
    out = Path(a.out) if a.out else src.with_name(src.stem + "_cyl" + src.suffix)
    if out.resolve() == src.resolve():
        raise SystemExit("output must differ from the input")
    if a.project_only:
        rep_out = out.with_suffix(".report.json")
        ec = json.loads(rep_out.read_text(encoding="utf-8")).get("electronics_cylinder") if rep_out.exists() else None
        if ec is None or not out.exists():
            raise SystemExit(f"--project-only needs {out.name} and {rep_out.name} from an earlier run")
        a.tube, a.mass = ec["tube"], ec["mass_g"]
        return make_project(out, a, ec["replaced"], [tuple(r) for r in ec["rings_mm"]], ec["bore_mm"], ec["body_radius_mm"],
                            detect=False)
    report_in = src.with_suffix(".report.json")
    report = json.loads(report_in.read_text(encoding="utf-8")) if report_in.exists() else {}

    t0 = time.time()
    geom = Geometry().load(src)
    s = geom.scale                                  # m per model unit (mm)
    print(f"loaded {src.name}: {len(geom.parts)} parts in {time.time()-t0:.0f} s")

    # ---------------------------------------------------------------- what and where
    tube = next((p for p in geom.parts if p.name == a.tube), None)
    if tube is None:
        raise SystemExit(f"no part named {a.tube!r}; parts: {', '.join(p.name for p in geom.parts)}")
    replaced = [p for p in geom.parts if re.search(a.replace, p.name)]
    if not replaced:
        raise SystemExit(f"no part name matches {a.replace!r}")
    cx, cy = (tube.bbox[0][:2] + tube.bbox[1][:2]) / 2 / s
    bore, outer, groups = bore_radius(tube, cx, cy, s)
    print(f"tube {tube.name}: axis x={cx:.2f} y={cy:.2f} mm, outer r {outer:.2f} mm, bore r {bore:.2f} mm "
          f"(coaxial faces: " + ", ".join(f"r {r:.2f} {ar:.0f} mm2" for r, ar in sorted(groups.items())) + ")")
    lo = np.min([p.bbox[0] for p in replaced], axis=0) / s
    hi = np.max([p.bbox[1] for p in replaced], axis=0) / s
    z0 = a.z0 if a.z0 is not None else float(lo[2])
    z1 = a.z1 if a.z1 is not None else float(hi[2])
    corners = np.abs(np.array([lo[:2] - [cx, cy], hi[:2] - [cx, cy]]))
    print(f"replacing {len(replaced)} parts ({', '.join(p.name for p in replaced)}): "
          f"bbox z {lo[2]:.2f}..{hi[2]:.2f} mm, radius up to {np.hypot(corners[:, 0].max(), corners[:, 1].max()):.1f} mm")
    if z1 - z0 < 1:
        raise SystemExit(f"cylinder range z {z0}..{z1} is empty")
    r_body = bore - a.clearance
    if a.rings:
        levels = [float(z) for z in a.rings.split(",")]
        spacers = []
    else:
        levels, spacers = spacer_levels(report, z0, z1, cx, cy, bore + 1.0)
        if not levels:
            levels = [z0 + a.ring_height / 2, z1 - a.ring_height / 2]
            print("no spacer bodies in the report inside the cylinder range: one ring at each end")
    rings = []
    for zc in levels:
        rlo, rhi = max(zc - a.ring_height / 2, z0), min(zc + a.ring_height / 2, z1)
        if rhi - rlo > 0.1:
            rings.append((rlo, rhi))
    print(f"cylinder {a.name}: r {r_body:.2f} mm (d {2*r_body:.2f}), z {z0:.2f}..{z1:.2f} mm; "
          f"{len(rings)} rings r {bore:.2f} mm (d {2*bore:.2f}) at z " + ", ".join(f"{lo_:.1f}..{hi_:.1f}" for lo_, hi_ in rings))

    # ---------------------------------------------------------------- build it in OCC
    occ = gmsh.model.occ
    body = occ.addCylinder(cx, cy, z0, 0, 0, z1 - z0, r_body)
    tools = [(3, occ.addCylinder(cx, cy, rlo, 0, 0, rhi - rlo, bore)) for rlo, rhi in rings]
    if tools:
        fused, _ = occ.fuse([(3, body)], tools, removeObject=True, removeTool=True)
    else:
        fused = [(3, body)]
    if len(fused) != 1 or fused[0][0] != 3:
        raise SystemExit(f"fuse gave {fused}, expected one solid")
    cyl_tag = fused[0][1]
    discs: list[tuple[Part, int, dict]] = []
    if a.disc:
        plates = [p for p in geom.parts if re.search(a.disc, p.name)]
        rods = [p for p in geom.parts if a.rods and re.search(a.rods, p.name)]
        if not plates:
            raise SystemExit(f"no part name matches --disc {a.disc!r}")
        for p in plates:
            tag, info = mock_disc(geom, p, cx, cy, rods, a.hole_gap)
            discs.append((p, tag, info))
            print(f"mock disc for {p.name}: r {info['r']:.2f} mm, z {info['z'][0]}..{info['z'][1]}, "
                  f"lugs {info['lugs']}, {info['holes']} rod holes")
    occ.remove([(3, p.tag) for p in replaced] + [(3, p.tag) for p, _, _ in discs], recursive=True)
    occ.synchronize()
    v_cyl = occ.getMass(3, cyl_tag)
    c_cyl = np.array(occ.getCenterOfMass(3, cyl_tag))
    print(f"  volume {v_cyl/1e3:.1f} cm3, centroid {np.round(c_cyl, 2)} mm")
    for p, tag, info in discs:
        print(f"  {p.name} mock disc: volume {occ.getMass(3, tag)/1e3:.2f} cm3 (was {p.volume*1e9/1e3:.2f} cm3)")

    names = {p.tag: p.name for p in geom.parts}
    names[cyl_tag] = a.name
    for p, tag, info in discs:
        names[tag] = f"{p.name} mock disc"
    solids = []
    for d, t in gmsh.model.getEntities(3):
        solids.append((names.get(t, ""), occ.getMass(3, t), np.array(occ.getCenterOfMass(3, t))))
    t1 = time.time()
    gmsh.write(str(out))
    n = inject_names(out, solids)
    print(f"wrote {out.name}: {len(solids)} solids, {n} names, {out.stat().st_size/1e6:.1f} MB in {time.time()-t1:.0f} s")

    # ---------------------------------------------------------------- report for the project tool
    if report:
        gone = {r["name"] for r in spacers}
        cands = report.get("point_mass_candidates", [])
        kept_c = [c for c in cands if not (c["cls"] == "unnamed" and c["name"] in gone)]
        est = sum(c["volume_cm3"] * 1.5 for c in cands if c not in kept_c)
        report["point_mass_candidates"] = kept_c
        gone_parts = {p.name for p in replaced} | {p.name for p, _, _ in discs}
        report["kept"] = [r for r in report.get("kept", []) if r["name"] not in gone_parts]
        report["kept"].append(dict(tag=cyl_tag, name=a.name, path=a.name, cls="structural", volume_mm3=round(v_cyl, 3),
                                   centroid_mm=[round(float(x), 2) for x in c_cyl],
                                   extent_mm=[round(2 * bore, 2), round(2 * bore, 2), round(z1 - z0, 2)], sub_assembly=""))
        for p, tag, info in discs:
            report["kept"].append(dict(tag=tag, name=f"{p.name} mock disc", path=f"{p.name} mock disc", cls="structural",
                                       volume_mm3=round(occ.getMass(3, tag), 3),
                                       centroid_mm=[round(float(x), 2) for x in occ.getCenterOfMass(3, tag)],
                                       extent_mm=[round(2 * info["r"], 2), round(2 * info["r"], 2),
                                                  round(info["z"][1] - info["z"][0], 2)], sub_assembly=""))
        report["electronics_cylinder"] = dict(source=str(src), replaced=[p.name for p in replaced], tube=a.tube,
                                              bore_mm=bore, body_radius_mm=r_body, z_mm=[z0, z1], rings_mm=rings,
                                              mass_g=a.mass, spacers_removed=len(spacers),
                                              mock_discs={p.name: info for p, _, info in discs})
        out.with_suffix(".report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"report: {len(cands) - len(kept_c)} spacer candidates removed (they estimated {est:.0f} g; "
              f"the cylinder carries {a.mass:g} g), {len(kept_c)} candidates left")
    if a.no_project:
        return 0
    return make_project(out, a, [p.name for p in replaced], rings, bore, r_body, detect=True)


def make_project(out: Path, a, replaced: list[str], rings, bore: float, r_body: float, detect: bool) -> int:
    """out.cfem.json through tools/project_from_report.py (with --detect, or reusing the
    interfaces of an existing project), then the cylinder's material and point mass."""
    cmd = [sys.executable, str(ROOT / "tools" / "project_from_report.py"), str(out)] + (["--detect"] if detect else [])
    prj_path = out.with_suffix(".cfem.json")
    if not detect and not prj_path.exists():
        print(f"WARNING: {prj_path.name} does not exist, so there are no interfaces to reuse; run without --project-only")
    print("running", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    model = Model.load(prj_path)
    geom2 = Geometry().load(out)
    cyl = next((p for p in geom2.parts if p.name == a.name), None)
    if cyl is None:
        raise SystemExit(f"{a.name} not found after re-import")
    ps = model.part(cyl.tag)
    if a.material not in MaterialLibrary():
        print(f"WARNING: material {a.material!r} is not in the library; the part keeps {ps.material!r}")
    else:
        ps.material = a.material
    ps.include = True
    model.point_masses.insert(0, PointMass(f"Electronics {a.mass:g} g on {a.name}", round(a.mass / 1e3, 6),
                                           [float(x) for x in cyl.centroid], [f.tag for f in cyl.faces]))
    model.notes = (f"{a.name}: the electronics stack ({', '.join(replaced)}) replaced by a cylinder "
                   f"d {2*r_body:.1f} mm with {len(rings)} rings d {2*bore:.1f} mm touching the bore of {a.tube}; "
                   f"its {a.mass:g} g are a point mass on the cylinder. " + model.notes)
    model.save(prj_path)
    tube2 = next(p for p in geom2.parts if p.name == a.tube)
    links, touching = [], set()
    for i in model.interfaces:
        pa, pb = geom2.faces[i.face_a].part_tag, geom2.faces[i.face_b].part_tag
        if cyl.tag in (pa, pb):
            other = pb if pa == cyl.tag else pa
            touching.add(geom2.part_by_tag[other].name)
            if other == tube2.tag:
                links.append(i)
    print(f"\n{a.name} (P{cyl.tag}, {ps.material}): {len(links)} interfaces with {a.tube}"
          + (f", gaps {min(i.gap for i in links)*1e3:+.3f}..{max(i.gap for i in links)*1e3:+.3f} mm" if links else "")
          + f"; touches {', '.join(sorted(touching)) or 'nothing'}")
    print(f"point mass: {model.point_masses[0].name}, {a.mass:g} g at {np.round(np.array(cyl.centroid)*1e3, 1)} mm, {len(cyl.faces)} faces")
    for comp in components(geom2, model):
        if len(comp) < len(geom2.parts) / 2:
            print(f"  island of {len(comp)}: " + ", ".join(sorted(geom2.part_by_tag[t].name for t in comp)))
    print(f"project: {prj_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
