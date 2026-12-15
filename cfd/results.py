"""Flow results: the SU2 surface solution turned into pressures, shear, forces and
checks in the body frame, saved next to the run for the structural side."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pyvista as pv

from .domain import FluidMesh
from .study import CFDStudy
from .su2_runner import History, verdict as history_verdict

SURFACE_FILE = "surface_body.vtp"
SUMMARY_FILE = "summary.json"


@dataclass
class Check:
    name: str
    ok: bool
    text: str


@dataclass
class CFDResults:
    study: str
    workdir: str
    q: float                          # Pa, dynamic pressure
    velocity: float
    mach: float
    regime: str
    half: bool
    ref_area: float
    ref_length: float
    n_cells: int
    force: list[float]                # N, body frame, pressure + shear (full body)
    force_pressure: list[float]
    force_shear: list[float]
    moment: list[float]               # N m about the moment reference, body frame
    drag: float
    lift: float
    side: float
    cd: float
    cl: float
    cs: float
    cp_max: float
    cp_min: float
    yplus_min: float
    yplus_mean: float
    yplus_max: float
    yplus_in_band: float              # area fraction with 30 <= y+ <= 300
    convergence: dict
    solve_seconds: float
    ranks: int
    yplus_over_band: float = 0.0      # area fraction with y+ > 300
    yplus_buffer: float = 0.0         # area fraction with 5 < y+ < 30
    checks: list[Check] = field(default_factory=list)
    su2_cd: float | None = None
    cp_peak: float = 0.0              # Cp exceeded on 0.1 % of the body area (robust against corner cells)
    mach_local: float = 0.0           # compressible solves: local Mach number exceeded on 0.1 % of the body area
    supersonic_area: float = 0.0      # m2 of the body surface (whole body) with a local Mach number above 1

    @property
    def worst_ok(self) -> bool:
        return all(c.ok for c in self.checks)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CFDResults":
        d = dict(d)
        checks = [Check(**c) for c in d.pop("checks", [])]
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        r = cls(**known)
        r.checks = checks
        return r

    def save(self, path: Path) -> Path:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return Path(path)

    @classmethod
    def load(cls, path: Path) -> "CFDResults":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def summary(self) -> str:
        f = self.force
        dec = 1 if self.yplus_max < 20 else 0
        s = (f"{self.study}: drag {self.drag:.2f} N (Cd {self.cd:.3f} on {self.ref_area * 1e4:.1f} cm2), lift {self.lift:.2f} N, "
             f"side {self.side:.2f} N; force ({f[0]:.2f}, {f[1]:.2f}, {f[2]:.2f}) N; Cp max {self.cp_max:.2f}, "
             f"y+ {self.yplus_min:.{dec}f} to {self.yplus_max:.{dec}f} (mean {self.yplus_mean:.{dec}f}); "
             f"{self.convergence.get('status', '?')} after {self.convergence.get('iterations', 0)} iterations, "
             f"{self.solve_seconds / 60:.0f} min")
        # forces that still swing: the numbers above are the last snapshot, the mean over the window is the result
        c = self.convergence
        if (c.get("status") in ("oscillating", "running") and c.get("drag_mean") is not None
                and (c.get("drag_flatness") or 0.0) > 0.005):
            qa = self.q * self.ref_area
            # drag only: SU2's lift and side coefficients of a half model hold the force on the cut plane
            s += (f"; the forces swing: over the last 200 iterations drag {c['drag_mean'] * qa:.2f} "
                  f"± {c['drag_amplitude'] * qa:.2f} N")
        return s


def _cell_centroids(pd: pv.PolyData) -> np.ndarray:
    return pd.cell_centers().points


def _point_to_cell(pd: pv.PolyData, name: str) -> np.ndarray | None:
    if name in pd.cell_data:
        return np.asarray(pd.cell_data[name])
    if name not in pd.point_data:
        return None
    c = pd.point_data_to_cell_data(pass_point_data=False)
    return np.asarray(c.cell_data[name])


def _oriented_body_normals(fm: FluidMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centroids, unit normals pointing out of the body (into the fluid) and areas of
    the body triangles, oriented with the tetrahedron each triangle belongs to."""
    tris = fm.markers["body"].astype(np.int64)
    tets = fm.tets.astype(np.int64)
    pts = fm.points
    # all tet faces (and the triangular end faces of the prisms), sorted node triples, with the opposite node
    face_list = [tets[:, [1, 2, 3]], tets[:, [0, 2, 3]], tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]]
    opp_list = [tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3]]
    if len(fm.prisms):
        pr = fm.prisms.astype(np.int64)
        face_list += [pr[:, [0, 1, 2]], pr[:, [3, 4, 5]]]
        opp_list += [pr[:, 3], pr[:, 0]]
    faces = np.concatenate(face_list)
    opp = np.concatenate(opp_list)
    key = np.sort(faces, axis=1)
    order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
    key, opp = key[order], opp[order]
    tkey = np.sort(tris, axis=1)
    # locate each body triangle among the tet faces
    idx = np.searchsorted(key[:, 0], tkey[:, 0])
    found = np.full(len(tris), -1, np.int64)
    for i in range(len(tris)):
        j = idx[i]
        while j < len(key) and key[j, 0] == tkey[i, 0]:
            if key[j, 1] == tkey[i, 1] and key[j, 2] == tkey[i, 2]:
                found[i] = j
                break
            j += 1
    p = pts[tris]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    n = n / np.maximum(2 * area, 1e-30)[:, None]
    c = p.mean(axis=1)
    ok = found >= 0
    to_opp = pts[opp[found[ok]]] - c[ok]
    flip = np.einsum("ij,ij->i", n[ok], to_opp) < 0       # normal must point toward the fluid node
    nn = n.copy()
    sub = nn[ok]
    sub[flip] = -sub[flip]
    nn[ok] = sub
    return c, nn, area


def evaluate(study: CFDStudy, fm: FluidMesh, workdir: Path, surface_vtu: Path | None = None,
             history: History | None = None, solve_seconds: float = 0.0, ranks: int = 1,
             log=print, residual_start: float | None = None) -> CFDResults:
    """Read SU2's surface output, integrate forces in the body frame, run the checks
    and write surface_body.vtp (cell data: p_gauge, cp, shear, yplus, normal, area,
    centre) plus summary.json into the work folder."""
    workdir = Path(workdir)
    surface_vtu = surface_vtu or workdir / "surface_flow.vtu"
    c = study.conditions
    R = c.frame()
    q = study.dynamic_pressure()
    surf = pv.read(str(surface_vtu))
    if not isinstance(surf, pv.PolyData):
        surf = surf.extract_surface()
    # back into the body frame
    surf.points = np.asarray(surf.points) @ R          # x_body = R^T x_flow
    cp = _point_to_cell(surf, "Pressure_Coefficient")
    if cp is None:
        p = _point_to_cell(surf, "Pressure")
        if p is None:
            raise RuntimeError("SU2 surface output has neither Pressure_Coefficient nor Pressure")
        cp = (p - c.air().p) / q if c.mach_number() >= 0.3 else p / q
    cf = _point_to_cell(surf, "Skin_Friction_Coefficient")          # SU2 8: one 3-component array
    if cf is None or np.ndim(cf) != 2 or cf.shape[1] != 3:
        cfx = [_point_to_cell(surf, f"Skin_Friction_Coefficient_{a}") for a in "xyz"]
        cf = np.column_stack([v if v is not None else np.zeros(surf.n_cells) for v in cfx])
    shear_flow = np.asarray(cf, float) * q
    shear = shear_flow @ R                               # vectors back to the body frame
    yplus = _point_to_cell(surf, "Y_Plus")
    if yplus is None:
        yplus = np.zeros(surf.n_cells)
    # geometry from the oriented fluid mesh, matched by centroid
    bc, bn, ba = _oriented_body_normals(fm)
    from scipy.spatial import cKDTree
    tree = cKDTree(bc)
    cen = _cell_centroids(surf)
    dist, j = tree.query(cen)
    normal, area = bn[j], ba[j]
    if dist.max() > 0.5 * fm.wall_size:
        log(f"warning: surface output and fluid mesh differ by up to {dist.max() * 1e3:.2f} mm")
    p_gauge = cp * q
    dF_p = -(p_gauge * area)[:, None] * normal
    dF_s = shear * area[:, None]
    r = cen - np.asarray(study.moment_ref, float)
    M = np.cross(r, dF_p + dF_s).sum(axis=0)
    Fp, Fs = dF_p.sum(axis=0), dF_s.sum(axis=0)
    mult = 2.0 if fm.half else 1.0
    if fm.half:
        k = "xyz".index(fm.symmetry)
        Fp[k] = Fs[k] = 0.0                              # mirror image cancels the normal component
        M[[i for i in range(3) if i != k]] = 0.0
    F = (Fp + Fs) * mult
    Fp, Fs, M = Fp * mult, Fs * mult, M * mult
    d = c.flow_direction_body()
    up = R.T @ np.array([0.0, 0.0, 1.0])
    lift_dir = up - np.dot(up, d) * d
    lift_dir /= np.linalg.norm(lift_dir) or 1.0
    side_dir = np.cross(lift_dir, d)
    ref_area = study.ref_area or fm.frontal_area * mult
    drag, lift, side = float(F @ d), float(F @ lift_dir), float(F @ side_dir)
    denom = q * ref_area
    total_area = float(area.sum())
    band = float(area[(yplus >= 30) & (yplus <= 300)].sum() / total_area) if total_area else 0.0
    over = float(area[yplus > 300].sum() / total_area) if total_area else 0.0
    buf = float(area[(yplus > 5) & (yplus < 30)].sum() / total_area) if total_area else 0.0
    conv = history_verdict(history, residual_start=residual_start) if history is not None else {}
    su2_cd = conv.get("drag")
    order = np.argsort(cp)[::-1]
    cum = np.cumsum(area[order])
    cp_peak = float(cp[order][min(int(np.searchsorted(cum, 1e-3 * total_area)), len(cp) - 1)]) if total_area else 0.0
    res = CFDResults(
        study=study.name, workdir=str(workdir), q=q, velocity=c.velocity(), mach=c.mach_number(),
        regime=study.regime(), half=fm.half, ref_area=ref_area, ref_length=fm.ref_length, n_cells=fm.n_cells,
        force=F.tolist(), force_pressure=Fp.tolist(), force_shear=Fs.tolist(), moment=M.tolist(),
        drag=drag, lift=lift, side=side, cd=drag / denom, cl=lift / denom, cs=side / denom,
        cp_max=float(np.max(cp)), cp_min=float(np.min(cp)),
        yplus_min=float(np.min(yplus)), yplus_mean=float((yplus * area).sum() / total_area) if total_area else 0.0,
        yplus_max=float(np.max(yplus)), yplus_in_band=band, convergence=conv, solve_seconds=solve_seconds,
        ranks=ranks, su2_cd=su2_cd, yplus_over_band=over, yplus_buffer=buf, cp_peak=cp_peak)
    if c.mach_number() >= 0.3 and total_area:
        ml = local_mach(cp, c.mach_number())
        order = np.argsort(ml)[::-1]
        cum = np.cumsum(area[order])
        res.mach_local = float(ml[order][min(int(np.searchsorted(cum, 1e-3 * total_area)), len(ml) - 1)])
        res.supersonic_area = float(area[ml > 1.0].sum() * mult)
    res.checks = _checks(study, res, fm)
    # the surface for the structural side and the 3D view
    out = pv.PolyData(surf.points, surf.faces)
    out.cell_data["p_gauge"] = p_gauge
    out.cell_data["cp"] = cp
    out.cell_data["shear"] = shear
    out.cell_data["yplus"] = yplus
    out.cell_data["normal"] = normal
    out.cell_data["area"] = area
    out.field_data["symmetry"] = np.array([{"": 0, "x": 1, "y": 2, "z": 3}[fm.symmetry]])
    out.field_data["symmetry_coord"] = np.array([fm.symmetry_coord])
    out.field_data["q"] = np.array([q])
    out.save(str(workdir / SURFACE_FILE))
    res.save(workdir / SUMMARY_FILE)
    return res


def local_mach(cp: np.ndarray, mach: float) -> np.ndarray:
    """Local Mach number on the surface from the pressure coefficient: the air is taken to speed up and slow
    down without losses from the free stream (isentropic, gamma 1.4). Right outside separated regions."""
    ratio = np.clip(1.0 + 0.7 * mach ** 2 * np.asarray(cp, float), 1e-3, None)         # p / p_free stream
    total = (1.0 + 0.2 * mach ** 2) ** 3.5                                             # p_total / p_free stream
    return np.sqrt(np.clip(5.0 * ((total / ratio) ** (2.0 / 7.0) - 1.0), 0.0, None))


def _checks(study: CFDStudy, r: CFDResults, fm: FluidMesh) -> list[Check]:
    out = []
    st = r.convergence.get("status", "short")
    it = r.convergence.get("iterations", 0)
    drop = r.convergence.get("residual_drop", 0.0)
    fl = r.convergence.get("drag_flatness")
    fl_txt = f"{fl * 100:.2f} %" if fl is not None else "n/a"
    if st == "converged":
        out.append(Check("convergence", True, f"converged: residual down {drop:.1f} orders, drag flat within "
                                              f"{fl_txt} over the last 200 iterations ({it} iterations)"))
    elif st == "stalled":
        out.append(Check("convergence", True, f"forces flat ({fl_txt}) but the residual only dropped {drop:.1f} "
                                              f"orders: acceptable for loads, check the y+ map and the wake"))
    elif st == "oscillating":
        amp = r.convergence.get("drag_amplitude") or 0.0
        out.append(Check("convergence", False, f"oscillating: drag varies by {fl_txt} (± {amp:.3g} in Cd) over the "
                                               f"last 200 iterations. The flow is unsteady (shedding); take the "
                                               f"mean and this amplitude as the uncertainty"))
    elif st == "diverged":
        out.append(Check("convergence", False, "diverged: the residual grew. Check the mesh quality and lower the CFL"))
    else:
        hint = ("the residual stalled: re-mesh (a slightly different mesh usually converges) or lower the CFL"
                if drop < 3.0 and it >= 400 else "raise the iteration budget or continue the run")
        out.append(Check("convergence", False, f"not converged after {it} iterations ({st}, residual down "
                                               f"{drop:.1f} orders); {hint}"))
    if study.numerics.turbulence != "none":
        if study.numerics.wall_functions:
            # above 300 the log law is extrapolated (too coarse); 5 to 30 is the buffer layer where
            # neither the wall function nor the no-slip treatment holds; below 5 and inside the band
            # are both fine. Separated and stagnation regions always have low y+: not a mesh fault.
            over, buf = r.yplus_over_band, r.yplus_buffer
            ok = over <= 0.10 and buf <= 0.50
            out.append(Check("y+", ok, f"y+ {r.yplus_min:.0f} to {r.yplus_max:.0f}, mean {r.yplus_mean:.0f}; "
                                       f"{r.yplus_in_band * 100:.0f} % of the body area in the wall-function band 30 to "
                                       f"300, {over * 100:.0f} % above it, {buf * 100:.0f} % in the buffer layer 5 to 30"
                                       + ("" if ok else ": change the wall cell size (coarser if above, finer if buffer)")))
        else:
            # resolved wall: the first node must sit in the viscous sublayer. Single cells at sharp edges
            # (leading edges, fin tips) overshoot; judge the area share above 5 and the area-weighted mean
            over5 = r.yplus_buffer + r.yplus_in_band + r.yplus_over_band
            ok = over5 <= 0.10 and r.yplus_mean <= 5.0
            out.append(Check("y+", ok, f"y+ {r.yplus_min:.1f} to {r.yplus_max:.1f}, mean {r.yplus_mean:.1f}; "
                                       f"{over5 * 100:.0f} % of the body area above 5 (a resolved boundary layer needs "
                                       f"the first node at y+ below 5)"
                                       + ("" if ok else ": lower the target y+ or check the prism layers")))
    settled = st in ("converged", "stalled", "oscillating")
    # judge the peak that covers at least 0.1 % of the area: single cells at sharp corners (fin tips,
    # trailing edges) overshoot Cp 1 numerically without meaning anything for the inlet conditions
    peak = r.cp_peak if r.cp_peak else r.cp_max
    ok = 0.85 <= peak <= 1.3 or r.mach >= 0.3 or not settled
    txt = f"Cp max {r.cp_max:.2f}" + (f" (single cells), {peak:.2f} over 0.1 % of the area" if r.cp_peak else "")
    out.append(Check("stagnation", ok, txt + (
        "" if ok else
        (" (transient peak; judge it once the run has settled)" if not settled else
         " (expected close to 1 at the stagnation point: check the inlet conditions)"))))
    if r.mach >= 0.3 and r.mach_local > 0.0:
        cm2 = r.supersonic_area * 1e4
        sonic = r.mach_local >= 1.0
        txt = (f"compressible flow at Mach {r.mach:.2f}: the air reaches Mach {r.mach_local:.2f} on the body "
               f"(exceeded on 0.1 % of the surface)")
        if cm2 >= 0.05:
            txt += f"; {cm2:.1f} cm2 of the surface are faster than sound"
        if sonic:
            txt += (": shock waves form there. Forces are an estimate; drag and control-surface effect can change "
                    "quickly with speed")
        elif r.mach_local >= 0.9:
            txt += ": close to the speed of sound. A little more speed, angle or flap brings shock waves"
        else:
            txt += ": below the speed of sound everywhere"
        out.append(Check("local speed", not sonic, txt))
    if r.su2_cd is not None and abs(r.su2_cd) > 1e-9:
        # SU2 integrates in the flow frame on the same surface: the two must agree. On a half model SU2
        # gets the half area and the half force, here both are doubled: the coefficients are equal as
        # they are (the old x2 flagged every half model, MK06 2026-11-09)
        ratio = r.cd / r.su2_cd
        ok = 0.9 <= ratio <= 1.1
        out.append(Check("force balance", ok, f"integrated Cd {r.cd:.4f} vs SU2 monitor {r.su2_cd:.4f}"
                                              + ("" if ok else ": integration mismatch")))
    return out


def centre_of_pressure(study: CFDStudy, res: "CFDResults", surface=None) -> dict | None:
    """Where the normal force acts: the point on the body axis (the study's flow axis through the moment
    reference) about which the force across the axis has no moment. Works for angle of attack and sideslip
    together. None when the normal force is below 1 % of q x reference area (zero incidence: no such point).

    Returns normal [N], s [m along the axis from the moment reference, downstream positive], point [m, body
    frame] and, when the body surface is at hand, from_nose [m], length [m] and percent of the length."""
    from .study import AXES
    a = np.asarray(AXES[study.conditions.flow_axis], float)              # downstream along the body
    F, M = np.asarray(res.force, float), np.asarray(res.moment, float)
    r0 = np.asarray(study.moment_ref, float)
    Fn = F - np.dot(F, a) * a
    N = float(np.linalg.norm(Fn))
    if not np.isfinite(N) or N <= 0.0 or N < 0.01 * res.q * res.ref_area:
        return None
    s = float(np.dot(M, np.cross(a, Fn)) / N ** 2)
    out = dict(normal=N, s=s, point=(r0 + s * a).tolist())
    if surface is None:
        f = Path(res.workdir) / SURFACE_FILE
        if f.exists():
            surface = pv.read(str(f))
    if surface is not None and surface.n_points:
        proj = np.asarray(surface.points, float) @ a
        nose, base = float(proj.min()), float(proj.max())
        out.update(from_nose=float(np.dot(r0, a)) + s - nose, length=base - nose)
        out["percent"] = 100.0 * out["from_nose"] / out["length"] if out["length"] > 0 else float("nan")
    return out
