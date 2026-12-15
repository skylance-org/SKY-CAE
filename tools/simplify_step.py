"""Simplify a STEP assembly for FEM: drop fasteners, cables, electronics, vendor
models, motors and tiny bodies, keep the structural parts, and write a lighter
STEP with the part names preserved. A report lists everything removed, with
centroid and volume, so the removed items can be added back as point masses.

usage:
  python tools/simplify_step.py in.stp [out.stp] [--min-volume 50] [--keep REGEX] [--drop REGEX]
                                [--keep-motor] [--keep-electronics] [--dry-run]

  --min-volume  bodies below this volume in mm3 are dropped (default 50)
  --keep        regex over the assembly path; matching bodies are kept whatever their class
  --drop        regex over the assembly path; matching bodies are dropped
  --dry-run     classify and report only, write nothing

Standalone: uses gmsh only, does not import the C-FEM package.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import gmsh
import numpy as np

RULES = [
    # (class, regex over the full assembly path, case-insensitive). Order matters: first match wins.
    ("fastener", r"ISO ?\d|DIN ?\d|ruthex|RX-M\d|insert|screw|schraube|\bnut\b|mutter|washer|scheibe|GE-M\d|FRANTOS|"
                 r"\bM\d(?:[.,]\d)? ?x ?\d|bolt|rivet|niet|\bpin\b|stift|1153622\d{3}"),
    ("pyrotechnic", r"weco|anz[uü]nder|igniter|z[uü]nder|treibsatz|pyro|\bNEM\b|Klima_|(^|/|_)7002(:|$|_)"),
    ("cable", r"kabelbaum|kabel|cable|harness|leitung|wire|strap|zip|Klauke|flachsteck"),
    ("motor", r"raketen|TSP_|motor|propeller|rotor"),
    ("connector", r"connector|stecker|buchse|header|stiftleiste|Molex|JST|XT30|XT60|XB-PM|mpe_|087-1-\d|094-1-\d|"
                  r"65039-|Mini-PV|Dubox|Wuerth|W[uü]rth|USB|HDMI"),
    ("electronics", r"PCB|CM5|CAM-|camera|kamera|Arducam|innomaker|microSD|H743|Matek|IGN_|Amazon|FS-IL|HS-\d|servo|"
                    r"ESC|LED|antenn|GPS|receiver|ELRS|Flywoo|TBS|battery|akku|lipo|LemonRC|sensor|lens|objektiv|"
                    r"board|module|modul|switch|schalter|Waveshare|Hitec|Conrad"),
    ("foam", r"schaum|foam|moosgummi|dichtung|gasket|tape|klebeband"),
    # purchased parts named "Vendor_code" (underscore after a vendor prefix) or bare vendor codes
    ("vendor", r"(^|/)[A-Za-z][A-Za-z0-9]{1,15}_[^/]+$|(^|/)(\d{5,}|[A-Z]{1,4}-?\d{4,}[A-Z0-9-]*|B0[0-9A-Z]{8})(:\d+)?$"),
]
INHOUSE = r"^DH\d\d-\d{5}"      # company drawing numbers: never dropped as tiny, never treated as vendor codes
# solid entities in a STEP file, in file order (solids with cavities are BREP_WITH_VOIDS)
BREP_RE = r"=\s*(?:MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS|FACETED_BREP)\s*\(\s*'((?:[^']|'')*)'"
BREP_SUB_RE = r"(=\s*(?:MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS|FACETED_BREP)\s*\(\s*)'(?:[^']|'')*'"
DROP_CLASSES = {"fastener", "pyrotechnic", "cable", "motor", "connector", "electronics", "foam", "vendor", "tiny", "unnamed"}


def classify(path: str, name: str, volume_mm3: float, args, unnamed: bool = False) -> str:
    text = path or name
    if args.keep and re.search(args.keep, text, re.I):
        return "structural"
    if args.drop and re.search(args.drop, text, re.I):
        return "dropped-by-rule"
    if unnamed:
        # bodies without any label: in Inventor exports these are the cable-harness segments and
        # other multi-body sweeps; keep them only on request
        return "structural" if args.keep_unnamed else "unnamed"
    inhouse = re.match(INHOUSE, name) is not None
    for cls, pat in RULES:
        if cls == "vendor" and inhouse:
            continue
        if re.search(pat, text, re.I):
            if cls == "motor" and args.keep_motor:
                return "structural"
            if cls in ("electronics", "connector", "vendor") and args.keep_electronics:
                return "structural"
            return cls
    if volume_mm3 < args.min_volume and not inhouse:
        return "tiny"
    return "structural"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--min-volume", type=float, default=50.0)
    ap.add_argument("--keep", default="")
    ap.add_argument("--drop", default="")
    ap.add_argument("--keep-motor", action="store_true")
    ap.add_argument("--keep-electronics", action="store_true")
    ap.add_argument("--keep-unnamed", action="store_true", help="keep bodies that carry no name in the STEP")
    ap.add_argument("--box", default="", help="regex over the path: replace matching bodies by their bounding box "
                                             "(stand-in for parts whose CAD export cannot be meshed)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out) if args.out else src.with_name(src.stem + "_simplified.stp")
    report_path = out.with_suffix(".report.json")

    t0 = time.time()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.Verbosity", 1)
    gmsh.option.setNumber("General.AbortOnError", 0)
    gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
    for k in ("OCCFixDegenerated", "OCCFixSmallEdges", "OCCFixSmallFaces"):
        gmsh.option.setNumber(f"Geometry.{k}", 0)        # healing happens later, in the FEM tool
    print(f"importing {src.name} ({src.stat().st_size/1e6:.1f} MB) ...", flush=True)
    gmsh.model.occ.importShapes(str(src), highestDimOnly=True)
    gmsh.model.occ.synchronize()
    vols = gmsh.model.getEntities(3)
    print(f"  {len(vols)} solids, {len(gmsh.model.getEntities(2))} faces in {time.time()-t0:.0f} s", flush=True)

    # Fusion 360 puts body names on the BREP entities, where gmsh does not see them: read them from the text
    try:
        brep_names = re.findall(BREP_RE, src.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        brep_names = []
    if len(brep_names) != len(vols):
        brep_names = []
    rows = []
    seen = Counter()
    for i, (d, t) in enumerate(vols):
        label = gmsh.model.getEntityName(3, t) or ""
        path = label[7:] if label.startswith("Shapes/") else label
        name = path.split("/")[-1] if path else ""
        unnamed = False
        if not name or "STEP translator" in name or name.upper() == "COMPOUND":
            if brep_names and brep_names[i].strip():
                name = brep_names[i].replace("''", "'").strip()
            else:
                name = f"Solid {t}"
                unnamed = not path.strip() or "STEP translator" in path
            if not path:
                path = name
        try:
            vol = gmsh.model.occ.getMass(3, t)
            cen = np.array(gmsh.model.occ.getCenterOfMass(3, t))
            bb = np.array(gmsh.model.getBoundingBox(3, t)).reshape(2, 3)
        except Exception:
            vol, cen, bb = 0.0, np.zeros(3), np.zeros((2, 3))
        cls = classify(path, name, vol, args, unnamed=unnamed)
        if not np.isfinite(vol) or vol <= 0:
            cls = "degenerate"
        seen[name] += 1
        uname = name if seen[name] == 1 else f"{name} #{seen[name]}"
        rows.append(dict(tag=t, name=uname, path=path, cls=cls, volume_mm3=round(float(vol), 3),
                         centroid_mm=[round(float(x), 2) for x in cen],
                         extent_mm=[round(float(x), 2) for x in (bb[1] - bb[0])],
                         sub_assembly=path.split("/")[1] if path.count("/") >= 1 else ""))

    keep = [r for r in rows if r["cls"] == "structural"]
    drop = [r for r in rows if r["cls"] != "structural"]
    by_cls = defaultdict(list)
    for r in drop:
        by_cls[r["cls"]].append(r)

    print(f"\nkeep {len(keep)} structural bodies, drop {len(drop)}:")
    for cls, lst in sorted(by_cls.items(), key=lambda kv: -len(kv[1])):
        names = Counter(re.sub(r" #\d+$", "", r["name"]) for r in lst)
        print(f"  {cls:<16} {len(lst):4d} bodies, {sum(r['volume_mm3'] for r in lst)/1e3:8.1f} cm3   "
              + ", ".join(f"{n} x{c}" if c > 1 else n for n, c in names.most_common(8))
              + (" ..." if len(names) > 8 else ""))
    print("\nkept (by sub-assembly):")
    by_sub = defaultdict(list)
    for r in keep:
        by_sub[r["sub_assembly"]].append(r)
    for sub, lst in sorted(by_sub.items(), key=lambda kv: -len(kv[1])):
        names = Counter(re.sub(r" #\d+$", "", r["name"]) for r in lst)
        print(f"  {sub or '(top)':<28} {len(lst):3d} bodies: " + ", ".join(f"{n} x{c}" if c > 1 else n for n, c in names.most_common(10))
              + (" ..." if len(names) > 10 else ""))

    # point-mass suggestions: removed non-fastener bodies grouped by sub-assembly
    pm = []
    for cls in ("electronics", "connector", "vendor", "motor", "pyrotechnic", "cable", "unnamed", "foam"):
        groups = defaultdict(list)
        for r in by_cls.get(cls, []):
            groups[(r["sub_assembly"], re.sub(r" #\d+$", "", r["name"]))].append(r)
        for (sub, n), lst in groups.items():
            v = sum(r["volume_mm3"] for r in lst)
            c = np.average([r["centroid_mm"] for r in lst], axis=0, weights=[max(r["volume_mm3"], 1e-9) for r in lst])
            pm.append(dict(cls=cls, sub_assembly=sub, name=n, bodies=len(lst), volume_cm3=round(v / 1e3, 2),
                           centroid_mm=[round(float(x), 1) for x in c]))
    report = dict(source=str(src), output=str(out), bodies_in=len(rows), bodies_kept=len(keep), bodies_dropped=len(drop),
                  dropped_by_class={k: len(v) for k, v in by_cls.items()}, min_volume_mm3=args.min_volume,
                  point_mass_candidates=sorted(pm, key=lambda x: -x["volume_cm3"]), kept=keep, dropped=drop)
    report_path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nreport: {report_path}")
    if args.dry_run:
        return 0

    # export the kept solids only. occ.remove(recursive=True) on ~1000 bodies takes tens of
    # minutes, so instead: deep-copy the kept solids (identical instances would otherwise be
    # written as one shared entity and could not carry individual names), hide everything
    # else and let gmsh export only visible shapes.
    t1 = time.time()
    boxed = [r for r in keep if args.box and re.search(args.box, r["path"] or r["name"], re.I)]
    copies = gmsh.model.occ.copy([(3, r["tag"]) for r in keep if r not in boxed])
    for r in boxed:
        bb = np.array(gmsh.model.getBoundingBox(3, r["tag"])).reshape(2, 3)
        tag = gmsh.model.occ.addBox(*bb[0], *(bb[1] - bb[0]))
        copies.append((3, tag))
        r["replaced_by"] = "bounding box"
        print(f"  {r['name']} replaced by its bounding box {np.round(bb[1]-bb[0], 2)} mm")
    keep = [r for r in keep if r not in boxed] + boxed      # same order as `copies`
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Geometry.OCCExportOnlyVisible", 1)
    gmsh.model.setVisibility(gmsh.model.getEntities(), 0, recursive=False)
    gmsh.model.setVisibility(copies, 1, recursive=True)
    remaining = copies
    kept_by_tag = {c[1]: r for c, r in zip(copies, keep)}
    print(f"writing {out.name} with {len(remaining)} solids ...", flush=True)
    gmsh.write(str(out))
    print(f"  written in {time.time()-t1:.0f} s", flush=True)
    # gmsh writes empty body names; put ours back in the same order (order is preserved, verified below)
    order = [kept_by_tag[t]["name"] for d, t in remaining if t in kept_by_tag]
    txt = out.read_text(encoding="utf-8", errors="replace")
    it = iter(order)

    def sub(m):
        try:
            n = next(it).replace("'", "''")
        except StopIteration:
            n = ""
        return f"{m.group(1)}'{n}'"
    txt2, n_sub = re.subn(BREP_SUB_RE, sub, txt)
    if n_sub != len(order):
        print(f"  WARNING: {n_sub} solid entities in the file but {len(order)} names; names may be misaligned")
    out.write_text(txt2, encoding="utf-8")
    # verify order by re-import
    gmsh.model.add("verify")
    gmsh.model.occ.importShapes(str(out), highestDimOnly=True)
    gmsh.model.occ.synchronize()
    v2 = gmsh.model.getEntities(3)
    bad = 0
    for (d, t), (d2, t2) in zip(remaining, v2):
        r = kept_by_tag.get(t)
        if r is None:
            continue
        vol2 = gmsh.model.occ.getMass(3, t2)
        expected = float(np.prod(r["extent_mm"])) if r.get("replaced_by") == "bounding box" else r["volume_mm3"]
        if abs(vol2 - expected) > 1e-4 * max(expected, 1):
            bad += 1
    size_mb = out.stat().st_size / 1e6
    print(f"written {out.name}: {size_mb:.1f} MB, {len(v2)} solids, {n_sub} names written, "
          f"order check {'OK' if bad == 0 and len(v2) == len(remaining) else f'MISMATCH ({bad})'}, total {time.time()-t0:.0f} s")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
