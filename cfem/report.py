"""HTML report per analysis (all load cases), optional PDF through Qt."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
from jinja2 import Template

from . import __version__
from .geometry import Geometry
from .materials import MaterialLibrary
from .mesh import Mesh
from .model import Model
from .postprocess import Results, interface_force, STATUS_OK, STATUS_TEST, STATUS_FAIL
from . import viewer

STATUS_LABEL = {STATUS_OK: ("OK", "#2e8b57"), STATUS_TEST: ("TEST", "#e6a700"), STATUS_FAIL: ("FAIL", "#c62828")}

TEMPLATE = Template(r"""<!doctype html>
<html><head><meta charset="utf-8"><title>C-FEM report – {{ title }}</title>
<style>
 body { font-family: Segoe UI, Arial, sans-serif; font-size: 11pt; color: #222; margin: 24px; }
 h1 { font-size: 20pt; margin-bottom: 0; } h2 { font-size: 15pt; margin-top: 28px; border-bottom: 1px solid #999; }
 h3 { font-size: 12pt; margin-top: 18px; }
 table { border-collapse: collapse; margin: 8px 0; } th, td { border: 1px solid #bbb; padding: 3px 8px; text-align: right; }
 th { background: #eee; } td.l, th.l { text-align: left; }
 .pill { color: white; padding: 1px 8px; border-radius: 8px; font-weight: bold; }
 .small { color: #666; font-size: 9pt; } img { max-width: 100%; border: 1px solid #ccc; margin: 4px 0; }
 .warn { background: #fff6d6; padding: 6px; border-left: 4px solid #e6a700; }
</style></head><body>
<h1>C-FEM analysis report</h1>
<div class="small">{{ title }} · {{ date }} · C-FEM {{ version }} · CalculiX {{ ccx }} · units: mm, MPa, N, kg, g</div>

<h2>Model</h2>
<table>
<tr><th class="l">STEP file</th><td class="l">{{ model.step_path }}</td></tr>
<tr><th class="l">Parts analysed</th><td>{{ parts|length }}</td></tr>
<tr><th class="l">Mesh</th><td class="l">{{ mesh_summary }} (max {{ "%.2f"|format(model.mesh_size_max*1e3) }} mm, min {{ "%.2f"|format(model.mesh_size_min*1e3) }} mm, quadratic tetrahedra)</td></tr>
<tr><th class="l">Free gap threshold</th><td>{{ "%.3f"|format(model.free_gap*1e3) }} mm</td></tr>
<tr><th class="l">Total mass</th><td>{{ "%.4f"|format(total_mass) }} kg{% if model.point_masses %} + {{ "%.4f"|format(pm_mass) }} kg point masses{% endif %}</td></tr>
</table>

<h3>Parts and materials</h3>
<table><tr><th class="l">Part</th><th class="l">Material</th><th>E [MPa]</th><th>ν</th><th>ρ [kg/m³]</th><th>Strength [MPa]</th><th>Cross-layer [MPa]</th><th>Mass [kg]</th><th>Target SF</th></tr>
{% for p in parts %}<tr><td class="l">{{ p.name }}</td><td class="l">{{ p.material }}</td><td>{{ "%.0f"|format(p.E/1e6) }}</td><td>{{ p.nu }}</td><td>{{ "%.0f"|format(p.rho) }}</td><td>{{ "%.1f"|format(p.strength/1e6) }} ({{ p.failure }})</td><td>{{ "%.1f"|format(p.cross/1e6) if p.cross else "–" }}</td><td>{{ "%.4f"|format(p.mass) }}</td><td>{{ p.target_sf }}</td></tr>
{% endfor %}</table>

<h3>Constraints</h3>
<table><tr><th class="l">Name</th><th class="l">Type</th><th class="l">Faces</th><th class="l">Fixed DOF</th><th>μ</th></tr>
{% for c in model.constraints %}<tr><td class="l">{{ c.name }}</td><td class="l">{{ "resting (compression-only)" if c.is_resting else "fixed (bilateral)" }}</td><td class="l">{{ c.face_tags|join(", ") }}</td><td class="l">{% if c.is_resting %}contact with a rigid ground{% else %}{{ "X " if c.dofs[0] }}{{ "Y " if c.dofs[1] }}{{ "Z" if c.dofs[2] }}{% endif %}</td><td>{{ "%.2f"|format(c.friction) if c.is_resting else "–" }}</td></tr>{% endfor %}</table>
{% if has_resting %}<div class="small">A resting support is a rigid ground under the faces joined to them by frictional surface-to-surface contact: the part can press on it, lift off and rock. Its reaction below is the contact force on that ground. Load cases with a resting support are solved as analysis type 2.</div>{% endif %}

{% if model.point_masses %}<h3>Point masses</h3>
<table><tr><th class="l">Name</th><th>Mass [kg]</th><th class="l">Location [mm]</th><th class="l">Attached faces</th></tr>
{% for pm in model.point_masses %}<tr><td class="l">{{ pm.name }}</td><td>{{ "%.4f"|format(pm.mass) }}</td><td class="l">{{ pm.location|map("mm")|join(", ") }}</td><td class="l">{{ pm.face_tags|join(", ") }}</td></tr>{% endfor %}</table>{% endif %}

{% if model.fasteners %}<h3>Fasteners</h3>
<table><tr><th class="l">Name</th><th class="l">Type</th><th class="l">Preset</th><th>Count</th><th>Ø [mm]</th><th>Allow. tension</th><th>Allow. shear</th><th>Target SF</th></tr>
{% for f in model.fasteners %}<tr><td class="l">{{ f.name }}</td><td class="l">{{ f.kind }}</td><td class="l">{{ f.preset }}</td><td>{{ f.count }}</td><td>{{ "%.1f"|format(f.diameter*1e3) if not f.is_area else "–" }}</td><td>{{ "%.0f N"|format(f.allow_tension) if not f.is_area else "%.1f MPa"|format(f.allow_tension_stress/1e6) }}</td><td>{{ "%.0f N"|format(f.allow_shear) if not f.is_area else "%.1f MPa"|format(f.allow_shear_stress/1e6) }}</td><td>{{ f.target_sf }}</td></tr>{% endfor %}</table>{% endif %}

<h3>Interfaces</h3>
<table><tr><th class="l">Interface</th><th class="l">Type</th><th>Gap [mm]</th><th>Overlap</th><th>μ</th></tr>
{% for i in interfaces %}<tr><td class="l">{{ i.name }}</td><td class="l">{{ i.kind }}</td><td>{{ "%+.3f"|format(i.gap*1e3) }}</td><td>{{ "%.0f"|format(i.overlap*100) }} %</td><td>{{ i.friction if i.kind == "contact" else "–" }}</td></tr>{% endfor %}</table>

{% for lc in cases %}
<h2>Load case: {{ lc.name }}</h2>
<table>
<tr><th class="l">Acceleration</th><td class="l">{{ lc.accel_text }}</td></tr>
<tr><th class="l">Analysis</th><td class="l">{{ lc.level_text }}</td></tr>
{% if lc.loads %}<tr><th class="l">Loads</th><td class="l">{% for ld in lc.loads %}{{ ld }}<br>{% endfor %}</td></tr>{% endif %}
<tr><th class="l">Solve time</th><td>{{ "%.1f"|format(lc.res.solve_seconds) }} s</td></tr>
<tr><th class="l">Max displacement</th><td>{{ "%.4f"|format(lc.res.max_disp*1e3) }} mm</td></tr>
<tr><th class="l">Reactions ΣF [N]</th><td class="l">{% for k, v in lc.res.reactions.items() %}{{ reaction_names.get(k, k) }}: ({{ "%.1f"|format(v[0]) }}, {{ "%.1f"|format(v[1]) }}, {{ "%.1f"|format(v[2]) }}) {% endfor %} · applied ({{ "%.1f"|format(lc.applied[0]) }}, {{ "%.1f"|format(lc.applied[1]) }}, {{ "%.1f"|format(lc.applied[2]) }})</td></tr>
<tr><th class="l">Overall</th><td class="l"><span class="pill" style="background:{{ lc.color }}">{{ lc.status }}</span></td></tr>
</table>

<h3>Parts</h3>
<table><tr><th class="l">Part</th><th class="l">Material</th><th>Max vM [MPa]</th><th>Max σ1 [MPa]</th><th>Min σ3 [MPa]</th><th>Max disp [mm]</th><th>SF</th><th>SF cross-layer</th><th>Target</th><th>Status</th></tr>
{% for p in lc.res.parts %}<tr><td class="l">{{ p.name }}</td><td class="l">{{ p.material }}</td><td>{{ "%.1f"|format(p.max_vm/1e6) }}</td><td>{{ "%.1f"|format(p.max_s1/1e6) }}</td><td>{{ "%.1f"|format(p.min_s3/1e6) }}</td><td>{{ "%.4f"|format(p.max_disp*1e3) }}</td><td>{{ "%.2f"|format(p.sf) if p.sf < 1000 else "&gt;1000" }}</td><td>{{ "%.2f"|format(p.sf_cross) if p.sf_cross is not none and p.sf_cross < 1000 else ("–" if p.sf_cross is none else "&gt;1000") }}</td><td>{{ p.target_sf }}</td><td><span class="pill" style="background:{{ status_label[p.status][1] }}">{{ status_label[p.status][0] }}</span></td></tr>
{% endfor %}</table>
<div class="small">SF = strength / demand (von Mises vs yield for ductile, max principal vs tensile strength for brittle). SF cross-layer uses the weak-direction strength of printed, fibre and wood materials against the max principal stress regardless of orientation: TEST means the part only survives if the layers are favourably oriented and should be tested; FAIL means it exceeds even the strong-direction strength.</div>

{% if lc.res.fasteners %}<h3>Fasteners</h3>
<table><tr><th class="l">Fastener</th><th class="l">Type</th><th>Axial [N]</th><th>Shear [N]</th><th>σn [MPa]</th><th>τ [MPa]</th><th>SF</th><th>Status</th></tr>
{% for f in lc.res.fasteners %}<tr><td class="l">{{ f.name }}</td><td class="l">{{ f.kind }} x{{ f.count }}</td><td>{{ "%.1f"|format(f.axial) }}</td><td>{{ "%.1f"|format(f.shear) }}</td><td>{{ "%.3f"|format(f.sigma_n/1e6) if f.area else "–" }}</td><td>{{ "%.3f"|format(f.tau/1e6) if f.area else "–" }}</td><td>{{ "%.2f"|format(f.sf) if f.sf < 1000 else "&gt;1000" }}</td><td><span class="pill" style="background:{{ status_label[f.status][1] }}">{{ status_label[f.status][0] }}</span>{% if f.note %} <span class="small">{{ f.note }}</span>{% endif %}</td></tr>{% endfor %}</table>
<div class="small">Axial and shear are per single fastener (+ axial = tension). SF is the interaction safety factor (T/Ta)² + (S/Sa)² against the allowables. Glue and weld rows give total forces and mean stresses on the glued area.</div>{% endif %}

{% if lc.interface_forces %}<h3>Interface forces</h3>
<table><tr><th class="l">Interface</th><th class="l">Type</th><th>Area [mm²]</th><th>Normal force [N]</th><th>Shear force [N]</th><th>Mean normal stress [MPa]</th><th>Mean shear [MPa]</th></tr>
{% for f in lc.interface_forces %}<tr><td class="l">{{ f.name }}</td><td class="l">{{ f.kind }}</td><td>{{ "%.1f"|format(f.area*1e6) }}</td><td>{{ "%.1f"|format(f.fn) }}</td><td>{{ "%.1f"|format(f.ft) }}</td><td>{{ "%.2f"|format(f.sn/1e6) }}</td><td>{{ "%.2f"|format(f.st/1e6) }}</td></tr>{% endfor %}</table>
<div class="small">Positive normal force = tension across the interface (pulling apart), negative = compression. Screw interfaces: compare the tension with the screw's pull-out allowable and the shear with its shear allowable from a test.</div>{% endif %}

{% if lc.images %}<h3>Plots</h3>{% for im in lc.images %}<div><img src="{{ im.src }}"><div class="small">{{ im.caption }}</div></div>{% endfor %}{% endif %}

{% if lc.res.warnings %}<h3>Solver warnings</h3><div class="warn">{% for w in lc.res.warnings[:15] %}{{ w }}<br>{% endfor %}</div>{% endif %}
{% endfor %}

<h2>Assumptions and limits</h2>
<ul>
<li>Linear elastic, small deformation, isotropic effective properties per part. No plasticity, no creep, no temperature effects.</li>
<li>Printed, fibre and wood parts are not modelled orientation-dependent. The cross-layer check is a screening flag, not a strength prediction.</li>
<li>Analysis 1 (linear static, tied interfaces): every interface is a tie constraint, overestimating joint stiffness; joints cannot open. Analysis 2 (nonlinear static, frictional contact): contact interfaces use surface-to-surface penalty contact with Coulomb friction, solved incrementally.</li>
<li>Screws are solid bodies without threads and without preload. Their holding capacity must come from tests.</li>
<li>Stress peaks at sharp re-entrant corners and at constraint edges are mesh dependent (singularities). Check that a flagged location is physical before acting on it.</li>
<li>Acceleration loads are applied quasi-statically. Dynamic amplification from shocks or vibration is not included unless already in the chosen g level.</li>
</ul>
</body></html>
""")


def _mm(v):
    return f"{float(v)*1e3:.1f}"


TEMPLATE.environment.filters["mm"] = _mm


def _part_mass(mesh: Mesh, ptag: int, rho: float) -> float:
    eids, conn = mesh.part_elements[ptag]
    c = mesh.index_of(conn[:, :4])
    p = mesh.coords[c]
    v = np.abs(np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])) / 6
    return float(v.sum()) * rho


def build(model: Model, geom: Geometry, mesh: Mesh, results: list[Results], out_dir: Path,
          lib: MaterialLibrary | None = None, title: str = "", images: bool = True,
          ccx_version: str = "2.23", log=print) -> Path:
    lib = lib or MaterialLibrary()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "img"
    parts, total_mass = [], 0.0
    for ps in model.active_parts():
        mat = lib[ps.material]
        mass = _part_mass(mesh, ps.part_tag, mat.rho)
        total_mass += mass
        parts.append(dict(name=ps.name or f"P{ps.part_tag}", material=ps.material, E=mat.E, nu=mat.nu, rho=mat.rho,
                          strength=mat.strength_primary, failure=mat.failure, cross=mat.strength_cross_layer,
                          mass=mass, target_sf=ps.target_sf))
    pm_mass = sum(pm.mass for pm in model.point_masses)
    interfaces = [i for i in model.interfaces if i.kind != "ignore"]

    cases = []
    # plots show the solved parts only (an unticked part has no result)
    grid = viewer.volume_grid(mesh, {p.part_tag for p in model.active_parts()}) if images else None
    for res in results:
        lc = next((l for l in model.load_cases if l.name == res.load_case), None)
        a = lc.acceleration() if lc else np.zeros(3)
        g = a / 9.80665
        accel_text = f"({g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f}) g  = {np.linalg.norm(g):.2f} g"
        applied = (total_mass + pm_mass) * a
        worst = res.worst_status
        label, color = STATUS_LABEL[worst]
        # interface forces (bonded + contact): traction on face_a
        forces = []
        for itf in interfaces:
            F, area = interface_force(mesh, res, itf.face_a)
            if area <= 0:
                continue
            tris = mesh.face_tris[itf.face_a]
            c = mesh.index_of(tris[:, :3])
            p0, p1, p2 = mesh.coords[c[:, 0]], mesh.coords[c[:, 1]], mesh.coords[c[:, 2]]
            nvec = np.cross(p1 - p0, p2 - p0).sum(axis=0)
            nrm = nvec / (np.linalg.norm(nvec) or 1.0)
            # outward normal of face_a's part: point from part centroid to face centroid
            pa = geom.faces[itf.face_a]
            outward = pa.centroid - geom.part_by_tag[pa.part_tag].centroid
            if np.dot(nrm, outward) < 0:
                nrm = -nrm
            fn = float(np.dot(F, nrm))         # traction on the face: + = tension (pulled outward)
            ft = float(np.linalg.norm(F - fn * nrm))
            forces.append(dict(name=itf.name, kind=itf.kind, area=area, fn=fn, ft=ft, sn=fn / area, st=ft / area))
        imgs = []
        if images and grid is not None:
            try:
                viewer.attach_results(grid, res)
                img_dir.mkdir(exist_ok=True)
                safe = "".join(ch if ch.isalnum() else "_" for ch in res.load_case)
                scale = 0.1 * geom.size / max(res.max_disp, 1e-12)
                # the colour range ends at the 99.9th percentile: a single singular node (CAD sliver,
                # constraint edge) would otherwise stretch the scale until the whole model is dark blue
                vm = np.asarray(grid.point_data["von_mises_MPa"], float)
                vm = vm[np.isfinite(vm)]
                top = float(np.percentile(vm, 99.9)) if len(vm) else 0.0
                vmax = float(vm.max()) if len(vm) else 0.0
                capped = top > 0 and vmax > 1.5 * top
                p1 = viewer.screenshot(grid, "von_mises_MPa", img_dir / f"{safe}_vm.png",
                                       f"{res.load_case}: von Mises [MPa]"
                                       + (f", colours capped at {top:.2g} (99.9 %), peak {vmax:.3g}" if capped else ""),
                                       clim=[0.0, top] if capped else None)
                p2 = viewer.screenshot(grid, "disp_mm", img_dir / f"{safe}_disp.png",
                                       f"{res.load_case}: displacement [mm], deformation x{scale:.0f}", warp=scale)
                p3 = viewer.screenshot(grid, "status", img_dir / f"{safe}_status.png",
                                       f"{res.load_case}: status (green OK, amber TEST, red FAIL)", categorical=True)
                p4 = viewer.screenshot(grid, "safety_factor", img_dir / f"{safe}_sf.png",
                                       f"{res.load_case}: safety factor (capped at 10)", clim=[0, 10], cmap="RdYlGn")
                for p, cap in ((p1, "von Mises stress"), (p2, "Displacement on deformed shape"),
                               (p3, "Status map"), (p4, "Safety factor")):
                    imgs.append(dict(src=f"img/{p.name}", caption=cap))
            except Exception as e:      # rendering is optional
                log(f"report: plots skipped ({e})")
        loads_txt = []
        for ld in (lc.loads if lc else []):
            dtxt = (f", direction ({ld.direction[0]:.2f}, {ld.direction[1]:.2f}, {ld.direction[2]:.2f})"
                    if ld.direction else "")
            if ld.kind == "force":
                loads_txt.append(f"{ld.name}: force ({ld.vector[0]:.1f}, {ld.vector[1]:.1f}, {ld.vector[2]:.1f}) N on faces {ld.face_tags}")
            elif ld.kind == "mass":
                loads_txt.append(f"{ld.name}: mass {ld.mass:.3f} kg{dtxt or ' along the case acceleration'} on faces {ld.face_tags}")
            else:
                loads_txt.append(f"{ld.name}: pressure {ld.pressure/1e6:.4f} MPa{dtxt or ' normal to the face'} on faces {ld.face_tags}")
        from .model import level_name
        level = model.effective_level(lc) if lc else 1
        level_text = f"{level} · {level_name(level)}"
        if lc and level != lc.level:
            level_text += f" (set to {lc.level}; a resting support needs contact)"
        cases.append(dict(name=res.load_case, res=res, accel_text=accel_text, applied=applied, loads=loads_txt,
                          level_text=level_text, status=label, color=color, interface_forces=forces, images=imgs))
    reaction_names = {f"FIX{i}": f"{c.name} ({'resting' if c.is_resting else 'fixed'})"
                      for i, c in enumerate(model.constraints)}
    html = TEMPLATE.render(title=title or Path(model.step_path).stem, date=dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                           version=__version__, ccx=ccx_version, model=model, parts=parts, mesh_summary=mesh.summary(),
                           total_mass=total_mass, pm_mass=pm_mass, interfaces=interfaces, cases=cases,
                           status_label=STATUS_LABEL, reaction_names=reaction_names,
                           has_resting=bool(model.resting_constraints()))
    out = out_dir / "report.html"
    out.write_text(html, encoding="utf-8")
    log(f"report: {out}")
    return out


def to_pdf(html_path: Path, pdf_path: Path | None = None) -> Path:
    """Render the HTML report to PDF with Qt's rich-text engine (no browser needed)."""
    from PySide6.QtCore import QUrl, QMarginsF
    from PySide6.QtGui import QTextDocument, QPageSize, QPageLayout
    from PySide6.QtPrintSupport import QPrinter
    from PySide6.QtWidgets import QApplication
    html_path = Path(html_path)
    pdf_path = Path(pdf_path) if pdf_path else html_path.with_suffix(".pdf")
    app = QApplication.instance() or QApplication([])
    doc = QTextDocument()
    doc.setBaseUrl(QUrl.fromLocalFile(str(html_path.parent) + "/"))
    doc.setHtml(html_path.read_text(encoding="utf-8"))
    printer = QPrinter(QPrinter.PrinterMode.HighResolution)
    printer.setOutputFormat(QPrinter.OutputFormat.PdfFormat)
    printer.setOutputFileName(str(pdf_path))
    printer.setPageLayout(QPageLayout(QPageSize(QPageSize.PageSizeId.A4), QPageLayout.Orientation.Portrait,
                                      QMarginsF(12, 12, 12, 12), QPageLayout.Unit.Millimeter))
    doc.print_(printer)
    return pdf_path
