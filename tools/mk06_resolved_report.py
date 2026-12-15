r"""Markdown summary of a resolved-wall MK06 run against the hand build-up and the old
wall-function run, plus the HTML report with pictures:

    python tools\mk06_resolved_report.py [runs\DH06-00133-V3_Habiert\cfd\MK06_100ms_half_resolved]

Writes <run>_summary.md next to the run folder (2026-11-10)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd.domain import FluidMesh                 # noqa: E402
from cfd.results import CFDResults               # noqa: E402
from cfd.study import CFDStudy                   # noqa: E402
from cfd import report                           # noqa: E402
from mk06_drag_split import split, PARTS         # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
run = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "DH06-00133-V3_Habiert" / "cfd" / "MK06_100ms_half_resolved"
old = ROOT / "runs" / "DH06-00133-V3_Habiert" / "cfd" / "MK06_100ms_half"
res = CFDResults.load(run / "summary.json")
project = json.loads((ROOT / "MK06" / "MK06_flow.skycae.json").read_text(encoding="utf-8"))
st = next(CFDStudy.from_dict(d) for d in project["cfd_studies"] if d["name"] == run.name)
fm = FluidMesh.load(run / f"{run.name}.fluid.npz")
new = split(run)
ref = split(old) if (old / "surface_body.vtp").exists() else None
html = report.build(st, fm, res, run, log=print)


def stats(history: Path, n: int = 600) -> dict:
    """Mean and half-range of CD over the last n iterations, in N on the full body."""
    rows = [line.split(",") for line in history.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    hdr = [h.strip().strip('"') for h in rows[0]]
    import numpy as np
    data = np.array([[float(x) for x in r] for r in rows[1:] if len(r) == len(hdr)])
    cd = data[-n:, hdr.index("CD")]
    f = res.q * res.ref_area
    return dict(mean=float(cd.mean() * f), half=float((cd.max() - cd.min()) / 2 * f), n=int(min(n, len(cd))))


# a converged run is judged over its last 200 iterations (the convergence window); a swinging one over 600
jst = stats(run / "history.csv", 200 if res.convergence.get("status") == "converged" else 600)
# earlier attempts on the same mesh, kept aside in the run folder as *_<tag>.*
ATTEMPTS = (("jst_sustaining", "JST + SST sustaining terms"), ("fds_limiter", "upwind + limiter"))
alts = []
for tag, label in ATTEMPTS:
    if (run / f"surface_body_{tag}.vtp").exists():
        import shutil
        tmp = run / "_alt" / tag
        tmp.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run / f"surface_body_{tag}.vtp", tmp / "surface_body.vtp")
        a = split(tmp)
        a["label"] = label
        a["stats"] = stats(run / f"history_{tag}.csv")
        alts.append(a)

# hand build-up of MK06_100ms_results_summary.md (2026-11-09)
hand = {"body": 2.24, "fins laminar": 0.68, "fins turbulent": 2.16}
fp, fs = new["total"]


def body_friction(s: dict) -> float:
    return s["parts"]["body"][1] + s["parts"]["nose"][1] + s["parts"]["boat tail"][1]


lines = []
w = lines.append
w("# MK06 (DH06-00133-V3) at 100 m/s, resolved wall: results of 2026-11-11")
w("")
w(f"Study `{run.name}`: the half model of `MK06\\DH06-00133-V3_Habiert_clean.step`, {st.numerics.turbulence} "
  f"without wall functions, {fm.summary()}. Prism layers: {fm.layers['n']} from "
  f"{fm.layers['first'] * 1e6:.1f} um (y+ {st.numerics.yplus:g}) to {fm.layers['thickness'] * 1e3:.1f} mm, growth "
  f"{fm.layers['growth']:.2f}, thinned to {fm.layers['thickness_min'] * 1e3:.2f} mm in the fin roots "
  f"({fm.layers['reduced_nodes']:,} of {fm.layers['surface_nodes']:,} surface nodes).")
w(f"Dynamic pressure {res.q:.0f} Pa, reference area {res.ref_area * 1e4:.1f} cm2 (full body).")
w("")
w(f"## Result (JST central scheme, no sustaining terms): drag {jst['mean']:.2f} N +- {jst['half']:.2f} N (mean and "
  f"swing over the last {jst['n']} iterations), last snapshot {res.drag:.2f} N = pressure {fp:.2f} N + friction {fs:.2f} N")
w("")
conv = res.convergence
w(f"{conv.get('status', '?')} after {conv.get('iterations', 0)} JST iterations (plus 300 first-order); the drag swings "
  f"by +-{jst['half'] / jst['mean'] * 100:.0f} % over the last {jst['n']} iterations; "
  f"residual down {conv.get('residual_drop', 0):.1f} orders, {res.solve_seconds / 60:.0f} min on {res.ranks} ranks. "
  f"y+ {res.yplus_min:.1f} to {res.yplus_max:.1f}, mean {res.yplus_mean:.1f}; {new['yplus'][3] * 100:.0f} % of the "
  f"area above 5.")
w("")
for ck in res.checks:
    w(f"- [{'ok' if ck.ok else 'CHECK'}] {ck.name}: {ck.text}")
w("")
if alts:
    w("Earlier attempts on the same mesh, listed for comparison and superseded:")
    w("")
    w("- JST + SST sustaining terms (2026-11-10): the sustaining terms hold SU2's default inflow turbulence "
      "(omega 64,000 1/s at 50 m/s) up to the wall and cap the eddy viscosity inside the boundary layer at the "
      "free-stream 10 mu, a quarter of what a turbulent layer has. Friction too low (flat plate 62 to 69 %).")
    w("- upwind + limiter (2026-11-10): the limited FDS scheme loses boundary-layer momentum to numerical "
      "dissipation (flat plate 56 %) and damps the base shedding; friction low, fin pressures high.")
    w("")
hdr = "| part | wetted cm2 | pressure N | friction N | total N |"
sep = "|---|---|---|---|---|"
for a in alts:
    hdr += f" {a['label']}: pressure N | friction N |"
    sep += "---|---|"
if ref:
    hdr += " old wall-function run: pressure N | friction N |"
    sep += "---|---|"
w(hdr)
w(sep)
for name in PARTS:
    p_, s_ = new["parts"][name]
    row = f"| {name} | {new['wetted_cm2'][name]:.0f} | {p_:.2f} | {s_:.2f} | {p_ + s_:.2f} |"
    for a in alts:
        row += f" {a['parts'][name][0]:.2f} | {a['parts'][name][1]:.2f} |"
    if ref:
        row += f" {ref['parts'][name][0]:.2f} | {ref['parts'][name][1]:.2f} |"
    w(row)
row = f"| **total** | {sum(new['wetted_cm2'].values()):.0f} | **{fp:.2f}** | **{fs:.2f}** | **{fp + fs:.2f}** |"
for a in alts:
    row += f" {a['total'][0]:.2f} | {a['total'][1]:.2f} |"
if ref:
    row += f" {ref['total'][0]:.2f} | {ref['total'][1]:.2f} |"
w(row)
w("")
w("## Against the hand build-up (flat-plate formulas, 2026-11-09)")
w("")
w("| | hand build-up [N] | resolved CFD [N] |" + "".join(f" {a['label']} [N] |" for a in alts))
w("|---|---|---|" + "---|" * len(alts))
w(f"| body + nose + boat tail friction (turbulent, Prandtl-Schlichting x 1.06) | {hand['body']:.2f} | {body_friction(new):.2f} |"
  + "".join(f" {body_friction(a):.2f} |" for a in alts))
w(f"| fin friction (laminar Blasius ... fully turbulent) | {hand['fins laminar']:.2f} ... {hand['fins turbulent']:.2f} | "
  f"{new['parts']['fins'][1]:.2f} |" + "".join(f" {a['parts']['fins'][1]:.2f} |" for a in alts))
w(f"| friction total | 2.9 ... 4.4 | {fs:.2f} |" + "".join(f" {a['total'][1]:.2f} |" for a in alts))
w(f"| pressure drag (old wall-function run 3.33) | 3.3 | {fp:.2f} |" + "".join(f" {a['total'][0]:.2f} |" for a in alts))
w(f"| total drag | 6.2 ... 7.7 | {jst['mean']:.2f} +- {jst['half']:.2f} |"
  + "".join(f" {a['stats']['mean']:.2f} +- {a['stats']['half']:.2f} |" for a in alts))
w("")
w(f"Friction share of the drag: {fs / (fp + fs) * 100:.0f} % (last snapshot).")
w("")
w("How far to trust the friction (flat-plate validation of 2026-11-11, round-nosed 250 mm plate, Re 8.6e5, same "
  "mesher and solver set-up): the integrated shear is 78 % (SST) and 87 % (SA) of the fully turbulent "
  "Prandtl-Schlichting value. Along the plate the layer is turbulent (shape factor 1.4, eddy viscosity 40 mu, log "
  "law) and the local friction is 89 to 92 % (SST) and 96 to 99 % (SA) of 0.0592 / Re_x^0.2 on the rear half. The "
  "integrated shortfall sits in the first quarter of the plate, where the layer recovers from a nose that is only "
  "one to two surface cells wide. The rocket nose is resolved and its Reynolds number is five times higher, so "
  "expect the SST friction here to be low by about 10 %, not more.")
w("")
w(f"Pictures: `{run.name}_fin_root.png`, `{run.name}_fin_root_wide.png` (prism layers at a fin root, cut z = 180 mm), "
  f"`{run.name}_layers_overview.png`, `{html.relative_to(ROOT)}` (Cp, y+, pressure maps, convergence). Surface loads "
  f"for the structural side: `{run.name}\\surface_body.vtp` (last snapshot, with shear).")
out = run.parent / f"{run.name}_summary.md"
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print("wrote", out)

