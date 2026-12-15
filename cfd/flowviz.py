"""3D views of a finished flow study from SU2's volume output: planes with isolines,
streamlines, vortex cores (Q criterion) and cross-section swirl arrows.

Everything is computed in the body frame on the part of the volume near the body
(the domain is 20 body lengths long; the far field holds nothing to look at). Half
models are mirrored at the symmetry plane for display. The returned lists hold dicts
for `View3D.set_cfd_scene` (name, mesh, scalars/cmap/clim/title or color, ...).

"fine" detail: planes are resampled on a 400 x 400 grid with isolines, streamlines
are seeded denser and drawn thinner, vortex surfaces are smoothed. The information is
still bounded by the CFD mesh (0.9 mm at the wall, centimetres in the wake); fine
makes the pictures smoother and readable, not more accurate.

The station slider of the UI needs a cross plane for every percent of the body
length: `cross_planes_all` and `swirl_all` precompute them (about half a minute) at
SLIDER_RES so that sliding only swaps meshes.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyvista as pv

from .study import CFDStudy

PLANE_SCALARS = [("speed", "Speed [m/s]"), ("cp", "Pressure coefficient Cp"), ("vorticity", "Vorticity [1/s]")]
DETAIL = ["normal", "fine"]
VORTEX_STRENGTH = {"weak": 95.0, "medium": 98.5, "strong": 99.7}      # percentile of positive Q kept
ARROW_SPACING = {"coarse": 24, "normal": 36, "dense": 56}             # arrows across the swirl plane
STATIONS = list(range(0, 101))                                        # % of the length behind the nose
SLIDER_RES = 200                                                      # samples across a slider plane
FINE_RES = 400
LONG_STEPS = 40                                                       # slider steps of a long plane to each side of the axis


@dataclass
class FlowVolume:
    grid: pv.UnstructuredGrid            # body frame, metres, clipped around the body
    body: pv.PolyData                    # surface_body.vtp
    V: float
    d: np.ndarray                        # flow direction
    up: np.ndarray
    side: np.ndarray
    L: float
    bbox: np.ndarray                     # (2,3) bounds of the whole body
    sym_axis: int = -1                   # 0/1/2 for a half model, else -1
    sym_coord: float = 0.0
    sym_sign: float = 1.0                # the kept side: sign of (centre - sym_coord) along sym_axis
    seconds: float = 0.0
    _derived: bool = field(default=False, repr=False)

    @property
    def half(self) -> bool:
        return self.sym_axis >= 0

    def nose(self) -> np.ndarray:
        """Upstream end of the body on its axis."""
        c = 0.5 * (self.bbox[0] + self.bbox[1])
        k = int(np.argmax(np.abs(self.d)))
        c[k] = self.bbox[0][k] if self.d[k] > 0 else self.bbox[1][k]
        return c

    def centre(self) -> np.ndarray:
        return 0.5 * (self.bbox[0] + self.bbox[1])

    def station(self, pct: float) -> np.ndarray:
        """Point on the body axis `pct` % of the length downstream of the nose."""
        return self.nose() + self.d * (pct / 100.0) * self.L

    def lateral(self) -> float:
        """Largest body extent across the flow."""
        ext = self.bbox[1] - self.bbox[0]
        k = int(np.argmax(np.abs(self.d)))
        return float(max(ext[i] for i in range(3) if i != k))

    def derivatives(self, log=print):
        """Vorticity magnitude and Q criterion as point data (computed once)."""
        if self._derived:
            return
        t0 = time.time()
        d = self.grid.compute_derivative(scalars="U", vorticity=True, qcriterion=True)
        self.grid.point_data["vorticity"] = np.linalg.norm(np.asarray(d.point_data["vorticity"]), axis=1)
        self.grid.point_data["Q"] = np.asarray(d.point_data["qcriterion"])
        self._derived = True
        log(f"vorticity and Q criterion on {self.grid.n_points:,} points in {time.time() - t0:.0f} s")

    def mirror(self, pd):
        """A half model's polydata plus its mirror image at the symmetry plane."""
        if not self.half or pd is None or pd.n_points == 0:
            return pd
        n = np.zeros(3)
        n[self.sym_axis] = 1.0
        p = np.zeros(3)
        p[self.sym_axis] = self.sym_coord
        m = pd.reflect(n, point=p)
        return pd.merge(m)

    def in_symmetry_plane(self, normal) -> bool:
        return self.half and self.sym_axis == int(np.argmax(np.abs(np.asarray(normal))))


def load_volume(study: CFDStudy, workdir: Path, log=print) -> FlowVolume:
    from .results import SURFACE_FILE
    workdir = Path(workdir)
    vol = workdir / "flow.vtu"
    if not vol.exists():
        raise FileNotFoundError(f"no volume result ({vol.name}) in {workdir}")
    t0 = time.time()
    log(f"reading {vol.name} ({vol.stat().st_size / 1e6:.0f} MB) ...")
    grid = pv.read(str(vol))
    c = study.conditions
    R = c.frame()
    grid.points = np.asarray(grid.points) @ R                 # x_body = R^T x_flow
    vel = None
    for name in ("Velocity", "Momentum"):
        if name in grid.point_data:
            vel = np.asarray(grid.point_data[name], float)
            if name == "Momentum" and "Density" in grid.point_data:
                vel = vel / np.asarray(grid.point_data["Density"])[:, None]
            break
    if vel is None:
        raise RuntimeError("no velocity field in the volume output")
    V = c.velocity()
    if c.mach_number() < 0.3:
        vel = vel * V                                          # incompressible: non-dimensional by V
    vel = vel @ R
    cp = None
    if "Pressure_Coefficient" in grid.point_data:
        cp = np.asarray(grid.point_data["Pressure_Coefficient"], float)
    elif "Pressure" in grid.point_data:
        q = study.dynamic_pressure()
        p = np.asarray(grid.point_data["Pressure"], float)
        cp = (p - c.air().p) / q if c.mach_number() >= 0.3 else p / q
    for k in list(grid.point_data.keys()):
        del grid.point_data[k]                                 # keep the file's other arrays out of memory
    for k in list(grid.cell_data.keys()):
        del grid.cell_data[k]
    grid.point_data["U"] = vel
    grid.point_data["speed"] = np.linalg.norm(vel, axis=1)
    if cp is not None:
        grid.point_data["cp"] = cp
    body = pv.read(str(workdir / SURFACE_FILE))
    bbox = np.asarray(body.bounds, float).reshape(3, 2).T.copy()
    d = c.flow_direction_body()
    up = R.T @ np.array([0.0, 0.0, 1.0])
    side = R.T @ np.array([0.0, 1.0, 0.0])
    sym = int(np.asarray(body.field_data["symmetry"])[0]) - 1 if "symmetry" in body.field_data else -1
    sym_coord = float(np.asarray(body.field_data["symmetry_coord"])[0]) if sym >= 0 else 0.0
    sym_sign = 1.0
    if sym >= 0:
        sym_sign = 1.0 if 0.5 * (bbox[0][sym] + bbox[1][sym]) >= sym_coord else -1.0
        # bounds of the whole body: centre, lateral size and seeds then refer to the full rocket
        lo_s, hi_s = bbox[0][sym], bbox[1][sym]
        bbox[0][sym] = min(lo_s, 2 * sym_coord - hi_s)
        bbox[1][sym] = max(hi_s, 2 * sym_coord - lo_s)
    L = float(np.max(bbox[1] - bbox[0]))
    # the part of the volume worth looking at: a quarter length upstream, 1.2 lengths downstream
    lo, hi = bbox[0] - 0.35 * L, bbox[1] + 0.35 * L
    k = int(np.argmax(np.abs(d)))
    if d[k] > 0:
        lo[k], hi[k] = bbox[0][k] - 0.25 * L, bbox[1][k] + 1.2 * L
    else:
        lo[k], hi[k] = bbox[0][k] - 1.2 * L, bbox[1][k] + 0.25 * L
    grid = grid.clip_box([lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]], invert=False)
    fv = FlowVolume(grid, body, V, d, up, side, L, bbox, sym, sym_coord, sym_sign, time.time() - t0)
    log(f"flow volume near the body: {grid.n_cells:,} cells in {fv.seconds:.0f} s"
        + (" (half model, mirrored for display)" if fv.half else ""))
    return fv


# ------------------------------------------------------------------- helpers
def _clim(fv: FlowVolume, scalar: str) -> list[float]:
    if scalar == "speed":
        return [0.0, 1.1 * fv.V]
    if scalar == "cp":
        return [-1.0, 1.0]
    v = np.asarray(fv.grid.point_data[scalar])
    v = v[np.isfinite(v)]
    return [0.0, float(np.percentile(v, 98))] if len(v) else [0.0, 1.0]


def _cmap(scalar: str) -> str:
    return {"speed": "jet", "cp": "coolwarm", "vorticity": "magma"}.get(scalar, "jet")


def _title(scalar: str) -> str:
    return dict(PLANE_SCALARS).get(scalar, scalar)


def _prune(pd, keep=()):
    """Drop every array but `keep` (101 cached planes must stay small)."""
    for k in list(pd.point_data.keys()):
        if k not in keep:
            del pd.point_data[k]
    for k in list(pd.cell_data.keys()):
        del pd.cell_data[k]
    return pd


def _sample_plane(fv: FlowVolume, normal, origin, size_i, size_j, res: int, keep=(), axis_i=None):
    """The flow sampled on a res x res plane; points inside the body or outside the
    volume are removed. Returns PolyData with only the `keep` arrays. `axis_i`: the direction of the
    plane's first side (size_i); without it pyvista chooses, which is only right for square planes."""
    if axis_i is None:
        plane = pv.Plane(center=origin, direction=normal, i_size=size_i, j_size=size_j, i_resolution=res,
                         j_resolution=res)
    else:
        n = np.asarray(normal, float) / np.linalg.norm(normal)
        e1 = np.asarray(axis_i, float) - np.dot(axis_i, n) * n
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        plane = pv.Plane(center=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0), i_size=size_i, j_size=size_j,
                         i_resolution=res, j_resolution=max(2, int(round(res * size_j / size_i))))
        P = np.asarray(plane.points, float)
        plane.points = np.asarray(origin, float) + np.outer(P[:, 0], e1) + np.outer(P[:, 1], e2)
    pd = plane.sample(fv.grid)
    if "vtkValidPointMask" in pd.point_data:
        pd = pd.threshold(0.5, scalars="vtkValidPointMask", preference="point").extract_surface()
    return _prune(pd, keep)


def _isolines(pd, scalar: str, n: int = 12):
    try:
        v = np.asarray(pd.point_data[scalar])
        lo, hi = np.percentile(v, [1, 99])
        if hi <= lo:
            return None
        lines = pd.contour(isosurfaces=np.linspace(lo, hi, n).tolist(), scalars=scalar)
        return lines if lines.n_points else None
    except Exception:  # noqa: BLE001
        return None


def _plane_items(fv: FlowVolume, name: str, normal, origin, size_i, size_j, scalar: str, fine: bool,
                 res: int | None, mirror: bool, show_bar: bool, axis_i=None) -> list[dict]:
    """One plane with the scalar. `res` None and not fine: an exact slice through the mesh;
    otherwise resampled on res x res (default FINE_RES) with isolines when fine."""
    normal = np.asarray(normal, float)
    normal /= np.linalg.norm(normal)
    if res is None and not fine:
        pd = _prune(fv.grid.slice(normal=normal, origin=origin), (scalar,))
        lines = None
    else:
        pd = _sample_plane(fv, normal, origin, size_i, size_j, res or FINE_RES, (scalar,), axis_i)
        lines = _isolines(pd, scalar) if fine else None
    if pd.n_points == 0:
        return []
    if mirror:
        pd = fv.mirror(pd)
        lines = fv.mirror(lines) if lines is not None else None
    items = [dict(name=name, mesh=pd, scalars=scalar, cmap=_cmap(scalar), clim=_clim(fv, scalar),
                  title=_title(scalar), show_scalar_bar=show_bar, lighting=False)]
    if lines is not None:
        items.append(dict(name=name + "_lines", mesh=lines, color="#202020", line_width=1.0, style="wireframe"))
    return items


def _long_sizes(fv: FlowVolume):
    lat = fv.lateral()
    return 1.9 * fv.L, 1.6 * lat + 0.3 * fv.L, fv.centre() + fv.d * 0.3 * fv.L


# --------------------------------------------------------------------- views
def long_reach(fv: FlowVolume, which: int) -> float:
    """How far (m) long plane `which` can be moved to either side of the axis: a little beyond the body."""
    n = fv.side if which == 1 else fv.up
    k = int(np.argmax(np.abs(n)))
    return 0.55 * float(fv.bbox[1][k] - fv.bbox[0][k])


def long_plane(fv: FlowVolume, which: int, offset: float = 0.0, scalar: str = "speed", fine: bool = False,
               log=print) -> list[dict]:
    """One of the two planes along the flow: which = 1 the vertical plane (flow x up), moved sideways by
    `offset` metres; which = 2 the horizontal plane (flow x side), moved up or down. offset 0 = through the axis."""
    if scalar == "vorticity":
        fv.derivatives(log)
    long_size, lat_size, centre = _long_sizes(fv)
    name, normal, bar = ("cfd_cut1", fv.side, True) if which == 1 else ("cfd_cut2", fv.up, False)
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    # across the plane the origin is the body axis (the centre used for the plane's extent lies downstream along the
    # flow, which with an angle of attack is off the axis: 21 mm at 6 deg on a 683 mm body)
    origin = centre - normal * float(np.dot(centre - fv.centre(), normal)) + normal * float(offset)
    if not fv.in_symmetry_plane(normal):
        return _plane_items(fv, name, normal, origin, long_size, lat_size, scalar, fine, None, True, bar, fv.d)
    # half model, plane parallel to the symmetry plane: the kept half holds the flow of both sides
    c = origin[fv.sym_axis] - fv.sym_coord
    reflect = False
    if abs(c) < 1e-4 * fv.L:            # the boundary face itself gives nothing: a hair inside
        origin[fv.sym_axis] = fv.sym_coord + fv.sym_sign * 1e-4 * fv.L
    elif c * fv.sym_sign < 0:           # on the side that was not meshed: cut its mirror image and turn it back
        origin[fv.sym_axis] = fv.sym_coord - c
        reflect = True
    items = _plane_items(fv, name, normal, origin, long_size, lat_size, scalar, fine, None, False, bar, fv.d)
    if reflect:
        n = np.zeros(3)
        n[fv.sym_axis] = 1.0
        p = np.zeros(3)
        p[fv.sym_axis] = fv.sym_coord
        for it in items:
            it["mesh"] = it["mesh"].reflect(n, point=p)
    return items


def long_planes(fv: FlowVolume, scalar: str = "speed", fine: bool = False, log=print) -> list[dict]:
    """The vertical plane through the axis (flow x up) and the horizontal plane (flow x side)."""
    return long_plane(fv, 1, 0.0, scalar, fine, log) + long_plane(fv, 2, 0.0, scalar, fine, log)


def cross_plane(fv: FlowVolume, scalar: str = "speed", station: float = 60.0, fine: bool = False,
                res: int | None = None, show_bar: bool = False, log=print) -> list[dict]:
    """The cross plane `station` % of the length behind the nose."""
    if scalar == "vorticity":
        fv.derivatives(log)
    _, lat_size, _ = _long_sizes(fv)
    return _plane_items(fv, "cfd_cut3", fv.d, fv.station(station), lat_size, lat_size, scalar, fine, res, True,
                        show_bar)


def planes(fv: FlowVolume, scalar: str = "speed", station: float = 60.0, fine: bool = False, log=print) -> list[dict]:
    """Both long planes plus the cross plane at `station`."""
    items = long_planes(fv, scalar, fine, log) + cross_plane(fv, scalar, station, fine, log=log)
    log(f"planes ({scalar}, {'fine' if fine else 'normal'}): "
        + ", ".join(f"{it['mesh'].n_cells:,}" for it in items if not it["name"].endswith("_lines")) + " cells")
    return items


def cross_planes_all(fv: FlowVolume, scalar: str = "speed", fine: bool = False, stations=STATIONS,
                     log=print) -> dict[int, list[dict]]:
    """A cross plane for every station (SLIDER_RES samples, isolines when fine) for the
    station slider: computed once, sliding then only swaps meshes."""
    if scalar == "vorticity":
        fv.derivatives(log)
    t0 = time.time()
    out = {}
    for i, st in enumerate(stations):
        out[int(st)] = cross_plane(fv, scalar, float(st), fine, res=SLIDER_RES, log=log)
        if (i + 1) % 20 == 0:
            log(f"cross planes: {i + 1} of {len(stations)} stations ({time.time() - t0:.0f} s)")
    log(f"cross planes: {len(stations)} stations of {scalar} in {time.time() - t0:.0f} s")
    return out


def streamlines(fv: FlowVolume, density: float = 1.0, fine: bool = False, log=print) -> list[dict]:
    """Streamlines seeded on a disc upstream of the body (and a small one behind its
    base for the wake), coloured by speed. `density` scales the seed grid: 1 = 5 rings
    x 28 sectors, 0.5 half as many in each direction, 2 twice as many (four times the lines)."""
    t0 = time.time()
    lat = fv.lateral()
    density = max(0.25, float(density))
    r_res, c_res = max(2, round(5 * density)), max(8, round(28 * density))
    if fine:
        r_res, c_res = int(r_res * 1.3), int(c_res * 1.3)
    seed = pv.Disc(center=fv.nose() - fv.d * 0.08 * fv.L, inner=0.0, outer=0.7 * lat, normal=fv.d,
                   r_res=r_res, c_res=c_res)
    base = fv.station(100.5)
    seed_wake = pv.Disc(center=base, inner=0.0, outer=0.25 * lat, normal=fv.d, r_res=2, c_res=max(8, c_res // 3))
    if fv.half:                                    # keep the seeds in the meshed half
        n = np.zeros(3)
        n[fv.sym_axis] = fv.sym_sign
        p = np.zeros(3)
        p[fv.sym_axis] = fv.sym_coord + fv.sym_sign * 1e-3 * fv.L
        seed = seed.clip(normal=-n, origin=p)
        seed_wake = seed_wake.clip(normal=-n, origin=p)
    # steps in cell lengths: physical step lengths below the wall cells make VTK give up at the seed
    step = 0.3 if fine else 0.5
    s1 = fv.grid.streamlines_from_source(seed, vectors="U", max_length=2.2 * fv.L, integration_direction="forward",
                                         initial_step_length=0.2, max_step_length=step, step_unit="cl",
                                         max_steps=40000, terminal_speed=0.3)
    s2 = fv.grid.streamlines_from_source(seed_wake, vectors="U", max_length=1.0 * fv.L, integration_direction="both",
                                         initial_step_length=0.1, max_step_length=step / 2, step_unit="cl",
                                         max_steps=40000, terminal_speed=0.05)
    radius = fv.L / (3000 if fine else 1800)
    out = []
    for name, s in (("cfd_stream", s1), ("cfd_stream_wake", s2)):
        if s.n_points < 50 or "speed" not in s.point_data:
            continue
        tubes = fv.mirror(_prune(s, ("speed",)).tube(radius=radius, n_sides=8 if fine else 6))
        out.append(dict(name=name, mesh=tubes, scalars="speed", cmap="jet", clim=[0.0, 1.1 * fv.V],
                        title="Speed [m/s]", show_scalar_bar=(name == "cfd_stream")))
    log(f"streamlines: {s1.n_points:,} + {s2.n_points:,} points in {time.time() - t0:.0f} s")
    return out


def vortex_cores(fv: FlowVolume, strength: str = "medium", fine: bool = False, log=print) -> list[dict]:
    """Iso-surface of the Q criterion (rotation beating strain), coloured by Cp.
    `strength` picks the level: weak shows shear layers too, strong only the cores."""
    fv.derivatives(log)
    t0 = time.time()
    q = np.asarray(fv.grid.point_data["Q"])
    pos = q[q > 0]
    if len(pos) == 0:
        log("no rotation in the flow volume (Q never positive)")
        return []
    level = float(np.percentile(pos, VORTEX_STRENGTH.get(strength, 98.5)))
    iso = fv.grid.contour(isosurfaces=[level], scalars="Q")
    if iso.n_points == 0:
        log(f"no vortex surface at Q = {level:.3g} 1/s2")
        return []
    if fine:
        iso = iso.smooth(n_iter=40, relaxation_factor=0.1, feature_smoothing=False)
    scalar = "cp" if "cp" in iso.point_data else "speed"
    iso = fv.mirror(_prune(iso, (scalar,)))
    log(f"vortex cores: Q = {level:.3g} 1/s2, {iso.n_cells:,} faces in {time.time() - t0:.0f} s")
    return [dict(name="cfd_vortex", mesh=iso, scalars=scalar, cmap=_cmap(scalar), clim=_clim(fv, scalar),
                 title=("Cp on the vortex surface" if scalar == "cp" else "Speed [m/s]"))]


# ---------------------------------------------------------------------- swirl
def swirl_data(fv: FlowVolume, station: float = 60.0, fine: bool = False, n_arrow: int = 36) -> dict | None:
    """Cross section `station` % behind the nose: the plane with the in-plane speed and a
    coarse n_arrow x n_arrow sampling with the in-plane velocity for the arrows. The
    arrows are drawn later (`swirl_items`) so their size can change without resampling."""
    _, size, _ = _long_sizes(fv)
    size = 0.8 * size
    origin = fv.station(station)
    pd = _sample_plane(fv, fv.d, origin, size, size, FINE_RES // 2 if fine else SLIDER_RES, ("U",))
    if pd.n_points == 0:
        return None
    U = np.asarray(pd.point_data["U"], float)
    inplane = U - np.outer(U @ fv.d, fv.d)
    pd.point_data["swirl"] = np.linalg.norm(inplane, axis=1)
    del pd.point_data["U"]
    coarse = _sample_plane(fv, fv.d, origin, size, size, n_arrow, ("U",))
    Uc = np.asarray(coarse.point_data["U"], float)
    inc = Uc - np.outer(Uc @ fv.d, fv.d)
    coarse.point_data["U_inplane"] = inc
    coarse.point_data["swirl"] = np.linalg.norm(inc, axis=1)
    del coarse.point_data["U"]
    vmax = float(np.percentile(np.asarray(pd.point_data["swirl"]), 99)) if pd.n_points else 0.0
    return dict(plane=fv.mirror(pd), coarse=coarse, vmax=max(vmax, 1e-6), size=size, station=float(station))


def swirl_items(fv: FlowVolume, data: dict, scale: float = 1.0, vmax: float | None = None) -> list[dict]:
    """Scene items for a swirl station: the plane coloured by in-plane speed and arrows
    (length proportional to the in-plane speed, `scale` 1 = the strongest arrow spans
    about 12 % of the plane), coloured the same way. `vmax` fixes the colour scale."""
    vmax = float(vmax or data["vmax"])
    coarse = data["coarse"]
    keep = coarse.threshold(0.05 * vmax, scalars="swirl", preference="point")    # no arrows in still air
    items = [dict(name="cfd_swirl", mesh=data["plane"], scalars="swirl", cmap="viridis", clim=[0.0, vmax],
                  title="In-plane speed [m/s]", lighting=False)]
    if keep.n_points:
        arrows = keep.glyph(orient="U_inplane", scale="swirl", factor=0.12 * scale * data["size"] / vmax,
                            geom=pv.Arrow(tip_length=0.3, tip_radius=0.12, shaft_radius=0.04))
        # plain light arrows: coloured ones vanish against the coloured plane
        items.append(dict(name="cfd_swirl_arrows", mesh=fv.mirror(_prune(arrows, ())), color="#f4f4f4"))
    return items


def swirl(fv: FlowVolume, station: float = 60.0, fine: bool = False, n_arrow: int = 36, scale: float = 1.0,
          log=print) -> list[dict]:
    """One swirl station, arrows included."""
    t0 = time.time()
    data = swirl_data(fv, station, fine, n_arrow)
    if data is None:
        log("the cross plane lies outside the flow volume")
        return []
    log(f"swirl at {station:.0f} %: in-plane speed up to {data['vmax']:.1f} m/s in {time.time() - t0:.0f} s")
    return swirl_items(fv, data, scale)


def swirl_all(fv: FlowVolume, fine: bool = False, n_arrow: int = 36, stations=STATIONS, log=print
              ) -> tuple[dict[int, dict], float]:
    """Swirl data for every station plus one colour scale (the 95th percentile of the
    stations' peaks, so sliding keeps the colours comparable)."""
    t0 = time.time()
    out = {}
    for i, st in enumerate(stations):
        d = swirl_data(fv, float(st), fine, n_arrow)
        if d is not None:
            out[int(st)] = d
        if (i + 1) % 20 == 0:
            log(f"swirl: {i + 1} of {len(stations)} stations ({time.time() - t0:.0f} s)")
    vmax = float(np.percentile([d["vmax"] for d in out.values()], 95)) if out else 1.0
    log(f"swirl: {len(out)} stations in {time.time() - t0:.0f} s, colour scale up to {vmax:.1f} m/s")
    return out, vmax
