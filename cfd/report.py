"""HTML report of a flow study: conditions, mesh, forces, checks, convergence
plot and contour pictures. PDF through cfem.report.to_pdf."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from jinja2 import Template

from .domain import FluidMesh
from .results import CFDResults, SURFACE_FILE
from .study import CFDStudy
from .su2_runner import read_history

TEMPLATE = Template(r"""<!doctype html>
<html><head><meta charset="utf-8"><title>SKY-CAE flow report: {{ study.name }}</title>
<style>
body { font-family: Arial, Helvetica, sans-serif; font-size: 10.5pt; color: #222; margin: 24px; }
h1 { font-size: 18pt; } h2 { font-size: 13pt; margin-top: 22px; border-bottom: 1px solid #999; }
table { border-collapse: collapse; margin: 6px 0; } td, th { border: 1px solid #bbb; padding: 3px 8px; text-align: left; }
th { background: #eee; } .ok { background: #d8f0dc; } .check { background: #fff0c2; }
img { max-width: 100%; border: 1px solid #ccc; margin: 4px 0; } .small { color: #666; font-size: 9pt; }
</style></head><body>
<h1>SKY-CAE flow report: {{ study.name }}</h1>
<p class="small">{{ date }} &middot; SU2 8.5.0 &middot; gmsh &middot; body {{ body }}</p>
<h2>Conditions</h2>
<table>
<tr><th>Speed</th><td>{{ "%.1f"|format(res.velocity) }} m/s (Mach {{ "%.3f"|format(res.mach) }}, {{ res.regime }})</td></tr>
<tr><th>Altitude / ISA offset</th><td>{{ "%.0f"|format(c.altitude) }} m / {{ "%.1f"|format(c.dT) }} K</td></tr>
<tr><th>Air</th><td>rho {{ "%.4f"|format(air.rho) }} kg/m3, T {{ "%.1f"|format(air.T - 273.15) }} C, p {{ "%.0f"|format(air.p) }} Pa, mu {{ "%.3e"|format(air.mu) }} Pa s</td></tr>
<tr><th>Dynamic pressure</th><td>{{ "%.1f"|format(res.q) }} Pa</td></tr>
<tr><th>Angle of attack / sideslip</th><td>{{ "%.2f"|format(c.aoa) }} / {{ "%.2f"|format(c.sideslip) }} deg; flow along {{ c.flow_axis }}, up {{ c.up_axis }}</td></tr>
<tr><th>Reynolds number</th><td>{{ "%.3g"|format(re) }} on {{ "%.0f"|format(res.ref_length * 1e3) }} mm</td></tr>
<tr><th>Model</th><td>{{ solver }}, turbulence {{ study.numerics.turbulence }}{% if study.numerics.turbulence != 'none' %}{% if study.numerics.wall_functions %}, wall functions{% else %}, resolved wall (prism layers, no wall function){% endif %}{% endif %}</td></tr>
</table>
<h2>Mesh</h2>
<table>
<tr><th>Cells</th><td>{% if fm %}{{ fm.summary() }}{% else %}{{ "{:,}".format(res.n_cells) }} cells{% endif %}</td></tr>
{% if fm %}<tr><th>Wall cell size</th><td>{{ "%.2f"|format(fm.wall_size * 1e3) }} mm{% if fm.layered %} on the surface, {{ fm.layers.n }} prism layers from {{ "%.1f"|format(fm.layers.first * 1e6) }} um{% endif %} (y+ {{ "%.1f"|format(res.yplus_min) }} to {{ "%.1f"|format(res.yplus_max) }}, mean {{ "%.1f"|format(res.yplus_mean) }})</td></tr>
<tr><th>Domain</th><td>{{ domain }}</td></tr>{% endif %}
<tr><th>Symmetry</th><td>{% if res.half %}half model, forces doubled{% else %}full model{% endif %}</td></tr>
<tr><th>Fidelity</th><td>{{ study.fidelity }}, {{ res.convergence.get('iterations', 0) }} iterations, {{ "%.1f"|format(res.solve_seconds / 60) }} min on {{ res.ranks }} processes</td></tr>
</table>
<h2>Forces and moments (body coordinates{% if res.half %}, whole body{% endif %})</h2>
<table>
<tr><th>Drag</th><td>{{ "%.3f"|format(res.drag) }} N</td><th>Cd</th><td>{{ "%.4f"|format(res.cd) }}</td></tr>
<tr><th>Lift</th><td>{{ "%.3f"|format(res.lift) }} N</td><th>Cl</th><td>{{ "%.4f"|format(res.cl) }}</td></tr>
<tr><th>Side force</th><td>{{ "%.3f"|format(res.side) }} N</td><th>Cs</th><td>{{ "%.4f"|format(res.cs) }}</td></tr>
<tr><th>Force x, y, z</th><td colspan="3">{{ fmt3(res.force) }} N (pressure {{ fmt3(res.force_pressure) }}, shear {{ fmt3(res.force_shear) }})</td></tr>
<tr><th>Moment x, y, z</th><td colspan="3">{{ fmt3(res.moment, 4) }} N m about ({{ fmt3(study.moment_ref) }}) m</td></tr>
{% if cp and cp.from_nose is defined %}<tr><th>Centre of pressure</th><td colspan="3">{{ "%.0f"|format(cp.from_nose * 1000) }} mm behind the nose = {{ "%.1f"|format(cp.percent) }} % of the length ({{ "%.0f"|format(cp.length * 1000) }} mm); normal force {{ "%.3f"|format(cp.normal) }} N across the body axis</td></tr>{% endif %}
<tr><th>Reference area</th><td colspan="3">{{ "%.2f"|format(res.ref_area * 1e4) }} cm2 (projected frontal area unless set)</td></tr>
<tr><th>Cp max / min</th><td colspan="3">{{ "%.2f"|format(res.cp_max) }} / {{ "%.2f"|format(res.cp_min) }}</td></tr>
</table>
<h2>Checks</h2>
<table>
{% for ck in res.checks %}<tr class="{{ 'ok' if ck.ok else 'check' }}"><th>{{ ck.name }}</th><td>{{ 'OK' if ck.ok else 'CHECK' }}</td><td>{{ ck.text }}</td></tr>{% endfor %}
</table>
<p class="small">A converged, checked run is still a RANS model: expect drag within about 15 % on a mesh-independent result,
pressures on windward faces within 5 %, lee-side and separated-region pressures within 30 %.
{% if study.numerics.wall_functions and study.numerics.turbulence != 'none' %}With wall functions on a tetrahedral mesh the
skin friction is not trustworthy (SU2's wall function gives 5 to 20 times too little shear here): use the pressure field
and take friction from a resolved-wall run or a flat-plate estimate.{% else %}The wall is resolved with prism layers
(first node at y+ below 5): the shear force is part of the result.{% endif %}
Run the next fidelity preset and compare the drag before relying on local pressures.</p>
<h2>Convergence</h2>
{% if conv_png %}<img src="{{ conv_png }}">{% else %}<p>no history</p>{% endif %}
<h2>Pictures</h2>
{% for p in pics %}<p><b>{{ p[0] }}</b><br><img src="{{ p[1] }}"></p>{% endfor %}
</body></html>""")


def _conv_plot(workdir: Path, out: Path) -> str | None:
    h = read_history(workdir / "history.csv")
    if not h.n:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    it = h.iteration if h.iteration is not None else np.arange(h.n)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True, tight_layout=True)
    r = h.residual
    if r is not None:
        a1.plot(it, r, lw=1)
    a1.set_ylabel("log10 residual")
    a1.grid(alpha=0.3)
    for name, col in (("CD", "#d62728"), ("CL", "#1f77b4"), ("CSF", "#2ca02c")):
        v = h.col(name)
        if v is not None:
            a2.plot(it, v, lw=1, color=col, label=name)
    a2.set_ylabel("coefficients")
    a2.set_xlabel("iteration")
    a2.legend(loc="best")
    a2.grid(alpha=0.3)
    cd = h.col("CD")
    if cd is not None and len(cd) > 50:
        tail = cd[-200:]
        a2.set_ylim(tail.min() - 3 * (tail.max() - tail.min() + 1e-4), tail.max() + 3 * (tail.max() - tail.min() + 1e-4))
    p = out / "convergence.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p.name


def _pictures(study: CFDStudy, workdir: Path, out: Path, log=print) -> list[tuple[str, str]]:
    import pyvista as pv
    p = workdir / SURFACE_FILE
    if not p.exists():
        return []
    surf = pv.read(str(p))
    surf.cell_data["shear_mag"] = np.linalg.norm(np.asarray(surf.cell_data["shear"]), axis=1)
    d = study.conditions.flow_direction_body()
    up = study.conditions.frame().T @ np.array([0.0, 0.0, 1.0])
    side = np.cross(up, d)
    c = np.asarray(surf.center)
    L = float(np.linalg.norm(np.asarray(surf.bounds[1::2]) - np.asarray(surf.bounds[::2]))) or 1.0
    views = [("windward", -d + 0.5 * up + 0.4 * side), ("lee", d + 0.5 * up - 0.4 * side)]
    pics = []
    for key, title, clim in (("cp", "Pressure coefficient Cp", [-1.5, 1.0]), ("yplus", "y+", [0, 300]),
                             ("p_gauge", "Gauge pressure [Pa]", None)):
        for vname, vdir in views:
            try:
                pl = pv.Plotter(off_screen=True, window_size=[1100, 750])
                pl.set_background("white")
                pl.add_mesh(surf, scalars=key, cmap="jet", clim=clim,
                            scalar_bar_args=dict(title=title, vertical=True, color="black", position_x=0.88,
                                                 position_y=0.12, width=0.06, height=0.7, title_font_size=16,
                                                 label_font_size=14, n_labels=6, fmt="%.3g"))
                pl.add_text(f"{study.name}: {title}, {vname} side", position="upper_left", font_size=12, color="black")
                pl.add_axes()
                vdir = vdir / np.linalg.norm(vdir)
                pl.camera_position = [(c + vdir * 2.2 * L).tolist(), c.tolist(), up.tolist()]
                f = out / f"{key}_{vname}.png"
                pl.screenshot(str(f))
                pl.close()
                pics.append((f"{title}, {vname} side", f.name))
            except Exception as e:  # noqa: BLE001
                log(f"picture {key} {vname}: {e}")
    return pics


def _cp(study: CFDStudy, res: CFDResults):
    from .results import centre_of_pressure
    try:
        return centre_of_pressure(study, res)
    except Exception:  # noqa: BLE001
        return None


def build(study: CFDStudy, fm: FluidMesh | None, res: CFDResults, workdir: Path, log=print) -> Path:
    import datetime as dt
    workdir = Path(workdir)
    out = workdir / "report"
    out.mkdir(parents=True, exist_ok=True)
    c = study.conditions
    air = c.air()
    conv = _conv_plot(workdir, out)
    pics = _pictures(study, workdir, out, log)
    inc = res.mach < 0.3
    euler = study.numerics.turbulence == "none"
    solver = ("incompressible " if inc else "compressible ") + ("Euler" if euler else "RANS")
    domain = ""
    if fm is not None:
        b = fm.domain_bounds()
        domain = f"{b[1] - b[0]:.2f} x {b[3] - b[2]:.2f} x {b[5] - b[4]:.2f} m"

    def fmt3(v, dec=3):
        return ", ".join(f"{x:.{dec}f}" for x in v)

    html = TEMPLATE.render(study=study, res=res, c=c, air=air, re=study.reynolds(res.ref_length), solver=solver,
                           fm=fm, domain=domain, conv_png=conv, pics=pics, fmt3=fmt3, cp=_cp(study, res),
                           date=dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                           body=Path(study.body_step).name if study.body_step else "")
    p = out / "report.html"
    p.write_text(html, encoding="utf-8")
    log(f"flow report: {p}")
    return p
