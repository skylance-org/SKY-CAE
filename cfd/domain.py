"""Fluid domain and mesh around a body with gmsh.

The body STEP (one closed outer skin, millimetres) is imported into its own gmsh
model, wrapped in a box, subtracted, and meshed with linear tetrahedra. Cell
sizes come from a distance field off the body (wall size growing to the far
size) and a wake box. A planar body face lying on a global coordinate plane at
the edge of the body is taken as a symmetry plane and the box is built on one
side of it only.

With a resolved wall (no wall functions) the body surface mesh is extruded into
prism layers first (cfd.layers), and gmsh then meshes the air between the offset
surface and the box with tetrahedra in a second model built from the box (geo
kernel) and the offset surface (discrete surface). SU2 gets prisms and tets.

The structural geometry lives in another gmsh model ("cfem"); this module
switches models and restores the previous one when it is done.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import gmsh
import numpy as np

from cfem.geometry import ensure_gmsh
from cfem.units import MM
from .study import CFDStudy, AXES, safe_name
from . import layers as bl

MODEL_NAME = "skycae_cfd"
VOL_MODEL = "skycae_cfd_vol"               # second model: box + offset body surface, tets only
MARKERS = ("body", "inlet", "outlet", "farfield", "symmetry")

# SU2 (VTK) element type ids
SU2_TRI, SU2_QUAD, SU2_TET, SU2_PYRAMID, SU2_PRISM = 5, 9, 10, 14, 13


def _empty(cols: int) -> np.ndarray:
    return np.zeros((0, cols), np.int32)


@dataclass
class FluidMesh:
    points: np.ndarray                     # (n,3) m, body frame
    tets: np.ndarray                       # (m,4) int, 0-based
    markers: dict[str, np.ndarray]         # name -> (k,3) triangles, 0-based
    ref_length: float                      # m, body extent along the flow axis
    body_bbox: np.ndarray                  # (2,3) m
    frontal_area: float                    # m^2, projected along the flow axis
    wall_size: float                       # m
    symmetry: str = ""                     # "" or body axis letter x|y|z
    symmetry_coord: float = 0.0            # m
    settings: dict = field(default_factory=dict)
    source: dict | None = None
    gap_cells: int = 0                     # cells with all four nodes on the body: thin gaps inside the body
    prisms: np.ndarray = field(default_factory=lambda: _empty(6))      # (p,6) VTK wedge order, bottom on the body side
    pyramids: np.ndarray = field(default_factory=lambda: _empty(5))    # (q,5) VTK pyramid order (none from this mesher)
    marker_quads: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (k,4) quads (prism sides on the symmetry plane)
    layers: dict = field(default_factory=dict)                         # resolved wall: n, first, growth, thickness (m) ...

    @property
    def n_cells(self) -> int:
        return int(len(self.tets) + len(self.prisms) + len(self.pyramids))

    @property
    def work_cells(self) -> int:
        """Tet-equivalent cell count for time and memory estimates: a prism holds about
        three tets' worth of nodes and edges, a pyramid two."""
        return int(len(self.tets) + 3 * len(self.prisms) + 2 * len(self.pyramids))

    @property
    def n_points(self) -> int:
        return int(len(self.points))

    @property
    def half(self) -> bool:
        return bool(self.symmetry)

    @property
    def layered(self) -> bool:
        return len(self.prisms) > 0

    def summary(self) -> str:
        s = f"{len(self.tets):,} tetrahedra"
        if self.layered:
            s += (f" + {len(self.prisms):,} prisms ({self.layers.get('n', '?')} layers from "
                  f"{self.layers.get('first', 0.0) * 1e6:.1f} um to {self.layers.get('thickness', 0.0) * 1e3:.1f} mm)")
        s += f", {self.n_points:,} points, {len(self.markers.get('body', ())):,} body triangles"
        if self.half:
            s += f", half model (symmetry {self.symmetry} = {self.symmetry_coord * 1e3:.1f} mm)"
        return s

    # ----------------------------------------------------------- persistence
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        arrays = {"points": self.points, "tets": self.tets, "prisms": self.prisms, "pyramids": self.pyramids}
        for k, v in self.markers.items():
            arrays[f"mk_{k}"] = v
        for k, v in self.marker_quads.items():
            arrays[f"mq_{k}"] = v
        meta = dict(ref_length=self.ref_length, body_bbox=self.body_bbox.tolist(), frontal_area=self.frontal_area,
                    wall_size=self.wall_size, symmetry=self.symmetry, symmetry_coord=self.symmetry_coord,
                    settings=self.settings, source=self.source, markers=list(self.markers),
                    marker_quads=list(self.marker_quads), gap_cells=self.gap_cells, layers=self.layers)
        arrays["meta"] = np.array(json.dumps(meta))
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "FluidMesh":
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            markers = {k: z[f"mk_{k}"] for k in meta["markers"]}
            quads = {k: z[f"mq_{k}"] for k in meta.get("marker_quads", [])}
            return cls(z["points"], z["tets"], markers, meta["ref_length"], np.asarray(meta["body_bbox"]),
                       meta["frontal_area"], meta["wall_size"], meta.get("symmetry", ""),
                       meta.get("symmetry_coord", 0.0), meta.get("settings", {}), meta.get("source"),
                       int(meta.get("gap_cells", 0)),
                       z["prisms"] if "prisms" in z else _empty(6), z["pyramids"] if "pyramids" in z else _empty(5),
                       quads, meta.get("layers", {}))

    def matches(self, study: CFDStudy) -> bool:
        return self.source == _source_meta(study.body_step) and self.settings == mesh_settings(study)

    # ------------------------------------------------------------------ SU2
    def write_su2(self, path: str | Path, R: np.ndarray) -> Path:
        """SU2 native mesh in the flow frame (x downstream, z up), metres. Tetrahedra,
        prisms and pyramids in the volume; triangles and quads on the markers."""
        path = Path(path)
        pts = self.points @ R.T
        blocks = [(SU2_TET, self.tets), (SU2_PRISM, self.prisms), (SU2_PYRAMID, self.pyramids)]
        n_el = sum(len(b) for _, b in blocks)
        with open(path, "w", encoding="ascii", newline="\n") as fh:
            fh.write("NDIME= 3\n")
            fh.write(f"NELEM= {n_el}\n")
            start = 0
            for code, conn in blocks:
                if len(conn) == 0:
                    continue
                el = np.column_stack([np.full(len(conn), code, np.int64), conn.astype(np.int64),
                                      np.arange(start, start + len(conn))])
                np.savetxt(fh, el, fmt="%d")
                start += len(conn)
            fh.write(f"NPOIN= {len(pts)}\n")
            np.savetxt(fh, np.column_stack([pts, np.arange(len(pts))]), fmt=["%.9e", "%.9e", "%.9e", "%d"])
            names = [k for k in dict.fromkeys(list(self.markers) + list(self.marker_quads))
                     if len(self.markers.get(k, ())) or len(self.marker_quads.get(k, ()))]
            fh.write(f"NMARK= {len(names)}\n")
            for name in names:
                tris = self.markers.get(name, _empty(3))
                quads = self.marker_quads.get(name, _empty(4))
                fh.write(f"MARKER_TAG= {name}\n")
                fh.write(f"MARKER_ELEMS= {len(tris) + len(quads)}\n")
                if len(tris):
                    np.savetxt(fh, np.column_stack([np.full(len(tris), SU2_TRI, np.int64), tris.astype(np.int64)]), fmt="%d")
                if len(quads):
                    np.savetxt(fh, np.column_stack([np.full(len(quads), SU2_QUAD, np.int64), quads.astype(np.int64)]), fmt="%d")
        return path

    # --------------------------------------------------------------- pyvista
    def body_polydata(self):
        import pyvista as pv
        tris = self.markers.get("body", np.zeros((0, 3), np.int64))
        uniq, inv = np.unique(tris, return_inverse=True)
        faces = np.hstack([np.full((len(tris), 1), 3), inv.reshape(-1, 3)]).ravel()
        return pv.PolyData(self.points[uniq], faces)

    def volume_grid(self):
        """pyvista UnstructuredGrid of all cells (tets, prisms, pyramids) for cut views."""
        import pyvista as pv
        cells, types = [], []
        for code, vtk, conn in ((SU2_TET, 10, self.tets), (SU2_PRISM, 13, self.prisms), (SU2_PYRAMID, 14, self.pyramids)):
            if len(conn):
                cells.append(np.hstack([np.full((len(conn), 1), conn.shape[1]), conn.astype(np.int64)]).ravel())
                types.append(np.full(len(conn), vtk, np.uint8))
        return pv.UnstructuredGrid(np.concatenate(cells), np.concatenate(types), self.points)

    def domain_bounds(self) -> list[float]:
        lo, hi = self.points.min(0), self.points.max(0)
        return [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]]


GB_PER_MILLION_CELLS = 1.5     # SU2 RANS, 8 ranks, measured on the cube runs


def memory_gb(n_cells: int) -> float:
    return n_cells / 1e6 * GB_PER_MILLION_CELLS


def cell_limit() -> int:
    """Cells the machine can hold: 80 % of the physical memory, 32 GB assumed when unknown."""
    try:
        from cfem.ccx_runner import _ram_gb
        ram = _ram_gb() or 32.0
    except Exception:
        ram = 32.0
    return int(0.8 * ram / GB_PER_MILLION_CELLS * 1e6)


def mesh_settings(study: CFDStudy) -> dict:
    """Everything the mesh depends on (so a cached mesh can be matched). The layer keys
    appear only for a resolved wall so meshes cached before prism layers existed still match."""
    c, d, n = study.conditions, study.domain, study.numerics
    s = dict(version=MESH_VERSION,
             flow_axis=c.flow_axis, up_axis=c.up_axis, fidelity=study.fidelity, wall_size=study.wall_size,
             upstream=d.upstream, downstream=d.downstream, lateral=d.lateral, symmetry=d.symmetry,
             turbulence=n.turbulence, wall_functions=n.wall_functions,
             speed=round(c.velocity(), 3), altitude=c.altitude)
    if n.resolved_wall:
        s.update(layers_version=LAYERS_VERSION, yplus=n.yplus, bl_growth=n.bl_growth, bl_layers=n.bl_layers)
    # the refinement keys appear only when used, so meshes cached before they existed still match
    if study.edge_refine > 1:
        s["edge_refine"] = int(study.edge_refine)
    if study.refine_boxes:
        s["refine_boxes"] = [dict(lo=[float(x) for x in b["lo"]], hi=[float(x) for x in b["hi"]], size=float(b["size"]))
                             for b in study.refine_boxes]
    if study.refine_faces:
        s["refine_faces"] = sorted([round(float(x), 6) for x in e["point"]] + [int(e.get("factor", 2))]
                                   for e in study.refine_faces)
    return s


def _source_meta(path: str | Path) -> dict | None:
    try:
        st = Path(path).stat()
        return dict(name=Path(path).name, size=st.st_size, mtime=int(st.st_mtime))
    except OSError:
        return None


def mesh_path(study: CFDStudy, workdir: Path) -> Path:
    return Path(workdir) / f"{safe_name(study.name)}.fluid.npz"


class _ModelSwitch:
    """Context: work in the CFD gmsh model, then restore whichever model was current."""

    def __enter__(self):
        ensure_gmsh()
        self.previous = None
        try:
            if gmsh.model.list():
                self.previous = gmsh.model.getCurrent()
        except Exception:
            self.previous = None
        self._remove_ours()
        gmsh.model.add(MODEL_NAME)
        gmsh.model.setCurrent(MODEL_NAME)
        return self

    @staticmethod
    def _remove_ours():
        for name in (MODEL_NAME, VOL_MODEL):
            if name in gmsh.model.list():
                gmsh.model.setCurrent(name)
                gmsh.model.remove()

    def __exit__(self, *exc):
        try:
            try:
                gmsh.model.mesh.removeSizeCallback()
            except Exception:
                pass
            self._remove_ours()
        finally:
            if self.previous and self.previous in gmsh.model.list():
                gmsh.model.setCurrent(self.previous)
        return False


@dataclass
class DomainPlan:
    """What the mesher is going to do, for the preview and the log."""
    ref_length: float
    body_bbox: np.ndarray
    wall_size: float
    far_size: float
    wake_size: float
    box: np.ndarray                        # (2,3) m
    symmetry: str
    symmetry_coord: float
    n_body_faces: int
    yplus: float
    warnings: list[str] = field(default_factory=list)
    n_solids: int = 1
    layers: bl.LayerSpec | None = None     # resolved wall: the prism stack (m)
    solid_volume: float = 0.0              # m^3, the CAD solid
    edge_size: float = 0.0                 # m, smallest surface cell at curved edges (0 = half the wall size)
    edge_curves: int = 0                   # sharp outward edges found on the body for the edge refinement
    edge_length: float = 0.0               # m, their total length
    refine_boxes: list = field(default_factory=list)   # the study's refinement boxes (m, body frame)
    painted: dict = field(default_factory=dict)        # painted faces found on the body: {surface tag: factor}
    painted_lost: int = 0                              # painted faces of the study that were not found on the body

    def summary(self) -> str:
        bb = self.body_bbox
        ext = (bb[1] - bb[0]) * 1e3
        if self.layers is not None:
            s = (f"body {ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm, {self.n_body_faces} faces; surface cells "
                 f"{self.wall_size * 1e3:.2f} mm, {self.layers.summary(1e3)} (first node at y+ about {self.yplus:g}), "
                 f"wake {self.wake_size * 1e3:.1f} mm, far field {self.far_size * 1e3:.0f} mm")
        else:
            s = (f"body {ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm, {self.n_body_faces} faces; wall cells "
                 f"{self.wall_size * 1e3:.2f} mm (y+ about {self.yplus:.0f}), wake {self.wake_size * 1e3:.1f} mm, "
                 f"far field {self.far_size * 1e3:.0f} mm")
        if self.edge_size > 0:
            s += f", curved edges down to {self.edge_size * 1e3:.2f} mm"
            if self.edge_curves:
                s += f" and {self.edge_curves} sharp edges ({self.edge_length * 1e3:.0f} mm in all)"
        if self.painted:
            by = {}
            for f in self.painted.values():
                by[f] = by.get(f, 0) + 1
            s += ", painted faces: " + ", ".join(f"{n} at {self.wall_size / f * 1e3:.2f} mm" for f, n in sorted(by.items()))
        for b in self.refine_boxes:
            e = (np.asarray(b["hi"], float) - np.asarray(b["lo"], float)) * 1e3
            s += f", refinement box {e[0]:.0f} x {e[1]:.0f} x {e[2]:.0f} mm at {b['size'] * 1e3:.1f} mm"
        box = (self.box[1] - self.box[0])
        s += f"; domain {box[0]:.1f} x {box[1]:.1f} x {box[2]:.1f} m"
        if self.symmetry:
            s += f"; half model, symmetry plane {self.symmetry} = {self.symmetry_coord * 1e3:.1f} mm"
        return s


def _axis_index(axis: str) -> tuple[int, int]:
    v = AXES[axis]
    k = int(np.argmax(np.abs(v)))
    return k, int(np.sign(v[k]))


def _detect_symmetry(body_vols: list[int], bbox_mm: np.ndarray, want: str, flow_axis: str,
                     warnings: list[str] | None = None) -> tuple[str, float]:
    """A planar face of the body that lies on a global coordinate plane at the edge of
    the body's bounding box. Returns (axis letter, coordinate in mm) or ("", 0).
    A large planar face on a global plane that is not at the edge (the body sticks
    out beyond the cut) is reported in `warnings`: that is a half model cut badly."""
    if want == "none":
        return "", 0.0
    # a face may sit this far off the global plane: a thousandth of the body length, but never more than a
    # quarter of the smallest extent (the 1.5 m x 2 mm plate's top face at z = 1 mm passed as a cut, 2026-11-10)
    ext_all = bbox_mm[1] - bbox_mm[0]
    if not np.any(ext_all > 0):
        return "", 0.0
    tol = min(1e-3 * float(np.max(ext_all)), 0.25 * float(np.min(ext_all[ext_all > 0]))) + 1e-6
    best = None
    ext = bbox_mm[1] - bbox_mm[0]
    surfs = gmsh.model.getBoundary([(3, v) for v in body_vols], combined=True, oriented=False, recursive=False)
    kf, _ = _axis_index(flow_axis)
    for dim, s in surfs:
        try:
            if gmsh.model.getType(dim, abs(s)) != "Plane":
                continue
        except Exception:
            continue
        b = np.asarray(gmsh.model.getBoundingBox(dim, abs(s))).reshape(2, 3)
        for k, letter in enumerate("xyz"):
            if k == kf:
                continue
            if b[1][k] - b[0][k] > tol:
                continue
            c = 0.5 * (b[0][k] + b[1][k])
            if abs(c) > tol:
                continue                                  # not on the global plane through the origin
            if want not in ("auto", letter):
                continue
            area = gmsh.model.occ.getMass(dim, abs(s))
            # a cut face spans the body's silhouette on that plane; a rocket base or a flat nose at the
            # origin is a small fraction of it (MK06: base 10 %, the real y = 0 cut 55 %)
            i, j = [m for m in range(3) if m != k]
            silhouette = float(ext[i] * ext[j])
            if want == "auto" and silhouette > 0 and area < 0.3 * silhouette:
                continue
            beyond = min(c - bbox_mm[0][k], bbox_mm[1][k] - c)
            if beyond > tol:                              # not at the edge of the body
                if warnings is not None:
                    warnings.append(
                        f"a {area / 100:.0f} cm2 planar face lies on the {letter} = 0 plane, but the body extends "
                        f"{beyond:.1f} mm beyond that plane, so it is not a half model: the whole body is meshed "
                        f"without a symmetry plane. For a half model, cut the body exactly on {letter} = 0 in "
                        f"the CAD (nothing may stick out on the other side).")
                continue
            if best is None or area > best[2]:
                best = (letter, c, area)
    if best is None:
        if want not in ("auto", "none"):
            raise RuntimeError(f"no planar body face found on the global {want} = 0 plane at the edge of the body; "
                               f"cut the body on that plane or set symmetry to none")
        return "", 0.0
    return best[0], best[1]


def _import_body(path, repair_small_faces: bool, log) -> list[int]:
    """Read the body STEP into the current (empty) gmsh model; returns its solids."""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"body STEP not found: {path}")
    gmsh.option.setNumber("Geometry.OCCFixSmallFaces", 1 if repair_small_faces else 0)
    gmsh.logger.start()
    try:
        gmsh.model.occ.importShapes(str(path), highestDimOnly=True)
        gmsh.model.occ.synchronize()
    except Exception as e:      # noqa: BLE001  (an empty or damaged file ends in an access violation inside OCC)
        why = "" if "access violation" in str(e) else f" ({str(e)[:120]})"
        raise RuntimeError(f"{path.name} could not be read as a STEP file{why}: it is empty or damaged. "
                           f"Export it again from the CAD.") from None
    finally:
        errs = [l for l in gmsh.logger.get() if l.startswith("Error")]
        gmsh.logger.stop()
    for e in errs[:5]:
        log(f"import: {e}")
    vols = [t for _, t in gmsh.model.getEntities(3)]
    if not vols:
        raise RuntimeError(f"{path.name}: no solid found. The flow body must be a closed solid.")
    return vols


def _fuse(vols: list[int]) -> list[int]:
    """Union of the solids; [] when OCC gives up (it then removes the inputs as well)."""
    try:
        out, _ = gmsh.model.occ.fuse([(3, vols[0])], [(3, v) for v in vols[1:]], removeObject=True, removeTool=True)
        gmsh.model.occ.synchronize()
    except Exception:           # noqa: BLE001
        return []
    return [t for d, t in out if d == 3]


def build(study: CFDStudy, workdir: Path, log=print, preview_only: bool = False,
          progress=None) -> tuple[FluidMesh | None, DomainPlan, dict]:
    """Import the body, build the domain, mesh it. With `preview_only` the surface
    mesh is generated (fast) and returned in the preview dict without the volume.
    Returns (fluid mesh or None, plan, preview) where preview holds pyvista
    polydata of the body surface mesh and the domain box."""
    import pyvista as pv
    t0 = time.time()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    c = study.conditions
    R = c.frame()
    kf, sf = _axis_index(c.flow_axis)
    with _ModelSwitch():
        gmsh.option.setNumber("General.AbortOnError", 0)
        # bounding boxes from the triangulation, not OCC's loose B-spline bounds: the MK06 half skin
        # (y 0..65 mm) came out as y -25..78 and was refused as a half model (2026-11-09)
        gmsh.option.setNumber("Geometry.OCCBoundsUseStl", 1)
        gmsh.option.setNumber("Geometry.OCCFixDegenerated", 1)
        gmsh.option.setNumber("Geometry.Tolerance", 1e-3)
        vols = _import_body(study.body_step, True, log)
        warnings: list[str] = []
        n_in = len(vols)
        if len(vols) > 1:
            log(f"{len(vols)} solids in the body file: fusing them into one skin")
            fused = _fuse(vols)
            if not fused:
                # the small-face repair of the import can leave a solid that OCC's union rejects as
                # self-intersecting; it then answers with nothing and the model is empty (roll model with
                # 0.8 um faces at the fin roots, 2026-11-12: the crash was a zero-size bounding box later on)
                log("the join failed after the small-face repair of the import; reading the file again without it")
                gmsh.model.remove()
                gmsh.model.add(MODEL_NAME)
                gmsh.model.setCurrent(MODEL_NAME)
                vols = _import_body(study.body_step, False, log)
                fused = _fuse(vols)
            if not fused:
                raise RuntimeError(
                    f"{Path(study.body_step).name} holds {n_in} solids that could not be joined into one skin. "
                    f"Join them in the CAD (combine / unite the bodies) and export one solid.")
            vols = fused
            if len(vols) > 1:
                warnings.append(
                    f"{Path(study.body_step).name} holds {n_in} solids that fuse into {len(vols)} separate bodies: "
                    f"this is an assembly, not a closed outer skin. Parts inside a hollow tube become wetted "
                    f"surfaces and the air is meshed around every one of them (tens of millions of cells). "
                    f"Export one filled solid of the outer skin from the CAD (shell the assembly, fill the "
                    f"tube, delete the internals) and load that.")
        n_faces = len(gmsh.model.getEntities(2))
        if n_faces > 400:
            warnings.append(
                f"the body has {n_faces} faces: a skin has tens, an assembly has hundreds. Fillets, screw heads "
                f"and small features each cost cells; remove them in the CAD if the cell count is too high.")
        # a thin shell (tube wall, hollow fairing) has little volume for its surface: the air would flow inside
        solid_vol = 0.0
        try:
            solid_vol = sum(gmsh.model.occ.getMass(3, v) for v in vols)
            skin_area = sum(gmsh.model.occ.getMass(2, s) for _, s in gmsh.model.getEntities(2))
            bb = np.asarray(gmsh.model.getBoundingBox(-1, -1)).reshape(2, 3)
            char = float(np.sort(bb[1] - bb[0])[1])          # the middle extent, e.g. a tube's diameter
            # volume / (area * characteristic size): about 0.25 for a filled cylinder, below 0.02 for a thin tube
            if skin_area > 0 and char > 0 and solid_vol / (skin_area * char) < 0.02:
                warnings.append(
                    "the body is a thin shell (its volume is tiny for its surface): a hollow tube or fairing. "
                    "The air would be meshed inside it. Fill it to a solid in the CAD.")
        except Exception:
            pass
        bbox_mm = np.asarray(gmsh.model.getBoundingBox(-1, -1)).reshape(2, 3)
        ext_mm = bbox_mm[1] - bbox_mm[0]
        if float(ext_mm.max()) <= 0.0:
            raise RuntimeError(f"{Path(study.body_step).name}: the body has no size after the import "
                               f"(no usable solid). Export one closed solid from the CAD.")
        k_long = int(np.argmax(ext_mm))
        if k_long != kf and ext_mm[k_long] > 2.0 * ext_mm[kf]:
            warnings.append(
                f"the body is {ext_mm[k_long]:.0f} mm long along {'XYZ'[k_long]} but the flow axis is "
                f"{c.flow_axis} ({ext_mm[kf]:.0f} mm): a slender body normally flies along its long axis. "
                f"Check the flow axis (and the up axis); the reference length, the wall cells and the "
                f"symmetry plane all follow from it.")
        for wmsg in warnings:
            log(f"warning: {wmsg}")
        L = float(ext_mm[kf]) * MM                     # reference length along the flow
        Lref = float(ext_mm.max()) * MM                 # for the domain size
        n_warned = len(warnings)
        sym_axis, sym_c_mm = _detect_symmetry(vols, bbox_mm, study.domain.symmetry, c.flow_axis, warnings)
        for wmsg in warnings[n_warned:]:
            log(f"warning: {wmsg}")
        # sizes (mm in the model)
        wall = study.effective_wall_size(L)
        pre = study.preset()
        far = pre["far_fraction"] * Lref
        wake = max(pre["wake_factor"] * wall, pre["wake_fraction"] * L)
        yplus = study.expected_yplus(L, wall)
        # the box
        lo, hi = bbox_mm[0].copy(), bbox_mm[1].copy()
        Lmm = Lref / MM
        for k in range(3):
            if k == kf:
                if sf > 0:
                    lo[k] -= study.domain.upstream * Lmm
                    hi[k] += study.domain.downstream * Lmm
                else:
                    lo[k] -= study.domain.downstream * Lmm
                    hi[k] += study.domain.upstream * Lmm
            else:
                lo[k] -= study.domain.lateral * Lmm
                hi[k] += study.domain.lateral * Lmm
        if sym_axis:
            ks = "xyz".index(sym_axis)
            # the body sits on one side of the plane: the box stops at the plane
            if abs(sym_c_mm - bbox_mm[0][ks]) <= abs(sym_c_mm - bbox_mm[1][ks]):
                lo[ks] = sym_c_mm
            else:
                hi[ks] = sym_c_mm
        edge_refine = max(1, int(study.edge_refine))
        plan = DomainPlan(L, bbox_mm * MM, wall, far, wake, np.vstack([lo, hi]) * MM, sym_axis, sym_c_mm * MM,
                          n_faces, yplus, warnings, len(vols), study.layer_spec(L, wall), solid_vol * MM ** 3,
                          edge_size=wall / (2 * edge_refine) if edge_refine > 1 else 0.0,
                          refine_boxes=list(study.refine_boxes or []))
        log(plan.summary())
        box = gmsh.model.occ.addBox(*lo, *(hi - lo))
        fluid, _ = gmsh.model.occ.cut([(3, box)], [(3, v) for v in vols], removeObject=True, removeTool=True)
        gmsh.model.occ.synchronize()
        fluid_vols = [t for d, t in fluid if d == 3]
        if len(fluid_vols) != 1:
            raise RuntimeError(f"the domain cut gave {len(fluid_vols)} volumes; the body must be a single closed "
                               f"solid that does not touch the domain box (symmetry plane excepted)")
        # classify the boundary
        surfs = [abs(s) for _, s in gmsh.model.getBoundary([(3, fluid_vols[0])], combined=True, oriented=False)]
        tol = 1e-4 * Lmm + 1e-6
        groups: dict[str, list[int]] = {m: [] for m in MARKERS}
        for s in surfs:
            b = np.asarray(gmsh.model.getBoundingBox(2, s)).reshape(2, 3)
            name = "body"
            for k in range(3):
                if b[1][k] - b[0][k] > tol:
                    continue
                cc = 0.5 * (b[0][k] + b[1][k])
                on_lo, on_hi = abs(cc - lo[k]) < tol, abs(cc - hi[k]) < tol
                if not (on_lo or on_hi):
                    continue
                if sym_axis and k == "xyz".index(sym_axis) and abs(cc - sym_c_mm) < tol:
                    name = "symmetry"
                elif k == kf:
                    upstream_side = on_lo if sf > 0 else on_hi
                    name = "inlet" if upstream_side else "outlet"
                else:
                    name = "farfield"
                break
            groups[name].append(s)
        for name, tags in groups.items():
            if tags:
                gmsh.model.addPhysicalGroup(2, tags, name=name)
        gmsh.model.addPhysicalGroup(3, fluid_vols, name="fluid")
        if not groups["body"]:
            raise RuntimeError("no body surface left after the cut")
        # size fields (mm)
        wall_mm, far_mm, wake_mm = wall / MM, far / MM, wake / MM
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", groups["body"])
        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 60)
        f_thr = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thr, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMin", wall_mm)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMax", far_mm)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMin", 3 * wall_mm)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMax", 3 * Lmm)
        # wake box downstream of the body, half a body wide around it
        f_wake = gmsh.model.mesh.field.add("Box")
        wlo, whi = bbox_mm[0] - 0.5 * ext_mm, bbox_mm[1] + 0.5 * ext_mm
        if sf > 0:
            whi[kf] = bbox_mm[1][kf] + 3 * ext_mm[kf]
        else:
            wlo[kf] = bbox_mm[0][kf] - 3 * ext_mm[kf]
        for k, letter in enumerate("XYZ"):
            gmsh.model.mesh.field.setNumber(f_wake, f"{letter}Min", float(wlo[k]))
            gmsh.model.mesh.field.setNumber(f_wake, f"{letter}Max", float(whi[k]))
        gmsh.model.mesh.field.setNumber(f_wake, "VIn", wake_mm)
        gmsh.model.mesh.field.setNumber(f_wake, "VOut", far_mm)
        gmsh.model.mesh.field.setNumber(f_wake, "Thickness", float(ext_mm.max()))
        # painted faces: the study keeps a point on each; they are found again on the cut body (the surface
        # tags are new on every import) and get cells of wall size / factor, growing back within 1.5 wall cells
        plan.painted, plan.painted_lost = _painted_surfaces(study.refine_faces, groups["body"],
                                                            max(0.05, 0.1 * wall_mm))
        if plan.painted_lost:
            warnings.append(f"{plan.painted_lost} painted face(s) were not found on the body any more (the body "
                            f"changed since they were painted): paint them again.")
            log(f"warning: {warnings[-1]}")
        f_fields = [f_thr, f_wake]
        for fac in sorted(set(plan.painted.values())):
            size_mm = wall_mm / fac
            f_pd = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(f_pd, "SurfacesList", [s for s, f in plan.painted.items() if f == fac])
            gmsh.model.mesh.field.setNumber(f_pd, "Sampling", 120)
            f_pt = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(f_pt, "InField", f_pd)
            gmsh.model.mesh.field.setNumber(f_pt, "SizeMin", size_mm)
            gmsh.model.mesh.field.setNumber(f_pt, "SizeMax", wall_mm)
            gmsh.model.mesh.field.setNumber(f_pt, "DistMin", size_mm)
            gmsh.model.mesh.field.setNumber(f_pt, "DistMax", size_mm + 1.5 * wall_mm)
            gmsh.model.mesh.field.setNumber(f_pt, "StopAtDistMax", 1)
            f_fields.append(f_pt)
        # gmsh clips every size at Mesh.MeshSizeMin: a painted size below the floor of the curved edges lowers it
        size_floor = min([0.5 * wall_mm / edge_refine] + [wall_mm / f for f in plan.painted.values()])
        f_min = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", f_fields)
        gmsh.model.mesh.field.setAsBackgroundMesh(f_min)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
        # curved edges get 16 cells per turn, but not below this size. Half the wall size leaves a leading edge
        # of 1 mm radius under 2.5 mm cells with one to two cells across: no suction peak, the boundary layer
        # starts twice too thick (flat plate 2026-11-11). study.edge_refine lowers the floor.
        gmsh.option.setNumber("Mesh.MeshSizeMin", size_floor)
        gmsh.option.setNumber("Mesh.MeshSizeMax", far_mm)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Algorithm3D", 10)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 0)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        threads = study.threads or max(1, (__import__("os").cpu_count() or 2) // 2)
        gmsh.option.setNumber("General.NumThreads", threads)
        gmsh.option.setNumber("Mesh.MaxNumThreads3D", threads)
        gmsh.option.setNumber("General.Verbosity", 2)
        log("surface mesh ...")
        errs = _generate(2)
        sharp: list[int] = []
        if edge_refine > 1:
            # sharp convex edges (plate fins: leading, trailing and tip edges, the base rim) have no curvature
            # for gmsh to refine at; they are found on this first surface mesh and the surface is meshed again
            # with small cells along them (MK06 fins, 2026-11-17: curvature alone changed 130 of 21,000 triangles)
            sharp = _sharp_convex_curves(groups["body"], ("xyz".index(sym_axis), sym_c_mm) if sym_axis else None)
            if sharp:
                edge_mm = 0.5 * wall_mm / edge_refine
                plan.edge_curves = len(sharp)
                plan.edge_length = float(sum(gmsh.model.occ.getMass(1, cv) for cv in sharp)) * MM
                f_ed = gmsh.model.mesh.field.add("Distance")
                gmsh.model.mesh.field.setNumbers(f_ed, "CurvesList", sharp)
                gmsh.model.mesh.field.setNumber(f_ed, "Sampling", 400)
                f_et = gmsh.model.mesh.field.add("Threshold")
                gmsh.model.mesh.field.setNumber(f_et, "InField", f_ed)
                gmsh.model.mesh.field.setNumber(f_et, "SizeMin", edge_mm)
                gmsh.model.mesh.field.setNumber(f_et, "SizeMax", wall_mm)
                gmsh.model.mesh.field.setNumber(f_et, "DistMin", edge_mm)
                # back to the wall size within 1.5 wall cells of the edge: with 3 the MK06 fins doubled the
                # surface mesh at edge_refine 2 (15 triangles per mm of edge instead of 7)
                gmsh.model.mesh.field.setNumber(f_et, "DistMax", 1.5 * wall_mm)
                gmsh.model.mesh.field.setNumber(f_et, "StopAtDistMax", 1)
                f_min = gmsh.model.mesh.field.add("Min")
                gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", f_fields + [f_et])
                gmsh.model.mesh.field.setAsBackgroundMesh(f_min)
                gmsh.model.mesh.clear()
                log(f"surface mesh again with {edge_mm:.2f} mm cells along {len(sharp)} sharp edges ...")
                errs = _generate(2)
        body_tris, pts_all = _marker_tris(groups["body"])
        if len(body_tris) == 0:
            raise RuntimeError("the surface mesh of the body failed: " + _gmsh_reason(errs))
        # the boundary of the air must be a closed surface: through one missing triangle the volume mesher
        # fills the whole body with cells (roll model, 2026-11-12: 1,416 cm3 of "air" inside the rocket and
        # only an all-wall-cells warning to show for it)
        others = [_marker_tris(tags)[0] for name, tags in groups.items() if name != "body" and tags]
        open_e = _open_edges(np.vstack([body_tris] + others))
        if len(open_e):
            where = pts_all["coords"][np.searchsorted(pts_all["tags"], open_e[0])].mean(axis=0)
            raise RuntimeError(
                f"the surface mesh of the body is not closed: {len(open_e)} open mesh edges, the first near "
                f"x {where[0]:.1f}, y {where[1]:.1f}, z {where[2]:.1f} mm. Through that hole the air would be "
                f"meshed inside the body. The faces of the STEP do not join there (a gap between faces, a "
                f"micron-size face or edge); rebuild that spot in the CAD and export the body again.")
        n_body = len(body_tris)
        est_tets, est_prisms = _estimate_cells(n_body, plan, kf)
        est_tets += _refine_box_cells(plan)
        body_pd = _polydata(pts_all, body_tris)
        body_pd.cell_data["cell_mm"] = _cell_sizes_mm(body_pd)       # for the preview: where the small cells went
        # for painting in the 3D view: the CAD face of every triangle and a point on each face (m)
        body_pd.cell_data["face"] = _marker_tri_faces(groups["body"])
        face_points = _face_points(body_pd) if preview_only else {}
        preview = dict(body=body_pd, bounds=(plan.box.ravel(order="F")).tolist(),
                       n_body_tris=n_body, estimate_cells=est_tets + est_prisms, estimate_work=est_tets + 3 * est_prisms,
                       estimate_prisms=est_prisms, edges=_curve_polydata(sharp, pts_all) if sharp else None,
                       face_points=face_points, painted=dict(plan.painted))
        log(f"surface: {n_body:,} body triangles in {time.time() - t0:.0f} s; about {preview['estimate_cells']:,} "
            f"cells expected" + (f" ({est_prisms:,} prisms + {est_tets:,} tetrahedra)" if est_prisms else ""))
        if preview_only:
            return None, plan, preview
        limit = cell_limit()
        if preview["estimate_work"] > limit:
            raise RuntimeError(
                f"about {preview['estimate_cells']:,} cells expected, which needs ~{memory_gb(preview['estimate_work']):.0f} GB; "
                f"this machine can take about {limit:,} cells ({memory_gb(limit):.0f} GB). "
                + " ".join(plan.warnings) + (" " if plan.warnings else "")
                + "Use larger wall cells, the coarse preset, a half model, or a simpler body.")
        if plan.layers is not None:
            if progress:
                progress(0.2)
            fm = _build_layered(study, plan, groups, lo, hi, kf, sf, sym_axis, sym_c_mm, bbox_mm, ext_mm,
                                wall_mm, far_mm, wake_mm, threads, log, progress)
            fm.source = _source_meta(study.body_step)
            fm.settings = mesh_settings(study)
            log(f"mesh: {fm.summary()} in {time.time() - t0:.0f} s")
            n_bad, q_min, where = tet_quality(fm)
            if n_bad:
                log(f"warning: {n_bad} sliver tetrahedra (worst quality {q_min:.1e}, near {np.round(where * 1e3, 1)} mm) "
                    f"between the prism layers and the far field")
                if q_min < SLIVER_REJECT:
                    raise RuntimeError("the fluid mesh is unusable: sliver tetrahedra next to the prism layers; "
                                       "use larger surface cells or fewer layers")
            _check_body_hole(fm, plan, log)
            return fm, plan, preview
        log(f"volume mesh with {threads} threads ...")
        if progress:
            progress(0.2)
        # refinement boxes act on the air only: they join the size field after the surface mesh is made
        f_boxes = _refine_box_fields(plan, wake_mm, far_mm)
        if f_boxes:
            f_all = gmsh.model.mesh.field.add("Min")
            gmsh.model.mesh.field.setNumbers(f_all, "FieldsList", [f_min] + f_boxes)
            gmsh.model.mesh.field.setAsBackgroundMesh(f_all)
            gmsh.option.setNumber("Mesh.MeshSizeMin", min(size_floor,
                                                         0.5 * min(b["size"] for b in plan.refine_boxes) / MM))
        errs = _generate(3)
        if _n_tets() == 0:
            # HXT gives up on some surface meshes (self-intersections, slivers); Delaunay is slower but tougher
            log("volume mesh failed with HXT (" + _gmsh_reason(errs)[:200] + "); retrying with Delaunay ...")
            gmsh.option.setNumber("Mesh.Algorithm3D", 1)
            gmsh.model.mesh.clear([(3, t) for t in fluid_vols])     # else generate(3) thinks it is done
            errs = _generate(3)
            if _n_tets() == 0:
                raise RuntimeError(
                    "the volume mesh failed: " + _gmsh_reason(errs) + ". The body surface is usually the cause: "
                    "a self-intersecting or non-closed skin, faces much thinner than the wall cell size, or a "
                    "wrong symmetry plane (a flat base at the origin taken as the cut plane because the flow "
                    "axis is wrong). Check the flow axis, the STEP in the CAD (one closed solid, no sliver "
                    "faces), or use larger wall cells."
                    + (" " + " ".join(plan.warnings) if plan.warnings else ""))
        if progress:
            progress(0.8)
        fm = _extract(groups, plan, study, log)
        fm.source = _source_meta(study.body_step)
        fm.settings = mesh_settings(study)
        log(f"mesh: {fm.summary()} in {time.time() - t0:.0f} s")
        n_bad, q_min, where = tet_quality(fm)
        if n_bad:
            msg = (f"{n_bad} sliver cells (worst quality {q_min:.1e}, near {np.round(where * 1e3, 1)} mm): SU2 "
                   f"diverges on cells like these at the first iteration. They come from sub-millimetre edges "
                   f"or faces of the STEP at that spot; remove them in the CAD (merge the faces, drop the "
                   f"tangent fillet) and reload the body.")
            if q_min < SLIVER_REJECT:
                raise RuntimeError("the fluid mesh is unusable: " + msg)
            log("warning: " + msg)
        _check_body_hole(fm, plan, log)
        return fm, plan, preview


SLIVER_Q = 1e-3          # tet volume relative to a regular tet on its longest edge: below this it is a sliver
SLIVER_REJECT = 1e-4     # MK06 skin: four 13 um STEP edges gave 4 tets below 1e-4 and SU2 produced NaN at iteration 1


def _sharp_convex_curves(body_surfs: list[int], plane: tuple[int, float] | None, angle_deg: float = 30.0) -> list[int]:
    """CAD curves of the body along which the surface turns outwards by more than `angle_deg`
    (leading, trailing and tip edges of plate fins, the rim of a flat base). Read off the
    current surface mesh: the two triangles at each mesh edge of a curve give the angle, and
    with outward normals the edge is convex when the neighbour lies behind the triangle's
    plane. Tangent seams and concave edges (fin roots) are left out: fine cells in a concave
    corner only make the prism layers harder."""
    body_tags, pts_all = _marker_tris(body_surfs)
    if len(body_tags) == 0:
        return []
    uniq, inv = np.unique(body_tags, return_inverse=True)
    tris = inv.reshape(-1, 3).astype(np.int64)
    pts = pts_all["coords"][np.searchsorted(pts_all["tags"], uniq)].astype(np.float64)
    tris, comp = bl.orient_consistently(tris)
    tris, _ = bl.orient_outward(pts, tris, comp, plane)
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    nrm = np.cross(b - a, c - a)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    cen = (a + b + c) / 3.0
    of_edge: dict[tuple[int, int], list[int]] = {}
    for t, tri in enumerate(tris):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            p, q = int(tri[i]), int(tri[j])
            of_edge.setdefault((p, q) if p < q else (q, p), []).append(t)
    curves = sorted({abs(t) for _, t in gmsh.model.getBoundary([(2, s) for s in body_surfs], combined=False,
                                                              oriented=False, recursive=False)})
    cos_min = math.cos(math.radians(angle_deg))
    out = []
    for cv in curves:
        _, _, enodes = gmsh.model.mesh.getElements(1, cv)
        if not enodes:
            continue
        pairs = np.asarray(enodes[0], np.int64).reshape(-1, 2)
        idx = np.searchsorted(uniq, pairs)
        ok = (idx < len(uniq)).all(axis=1)
        ok[ok] &= (uniq[idx[ok]] == pairs[ok]).all(axis=1)
        n_sharp = n_all = 0
        for p, q in idx[ok]:
            ts = of_edge.get((int(p), int(q)) if p < q else (int(q), int(p)), [])
            if len(ts) != 2:
                continue                                  # on the symmetry plane, or a non-manifold spot
            n_all += 1
            t1, t2 = ts
            if nrm[t1] @ nrm[t2] < cos_min and (cen[t2] - cen[t1]) @ nrm[t1] < 0.0:
                n_sharp += 1
        if n_all and n_sharp > 0.5 * n_all:
            out.append(int(cv))
    return out


def _open_edges(tris: np.ndarray) -> np.ndarray:
    """Edges used by one triangle only, (k,2) node tags: none for a closed surface."""
    e = np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    u, n = np.unique(e, axis=0, return_counts=True)
    return u[n == 1]


def cell_volume(fm: FluidMesh) -> float:
    """Sum of the cell volumes, m^3 (prisms as three tetrahedra)."""
    def tets_vol(p):
        return float(np.abs(np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]),
                                      p[:, 3] - p[:, 0])).sum()) / 6.0
    pts = fm.points.astype(np.float64)
    total = 0.0
    for start in range(0, len(fm.tets), 1_000_000):
        total += tets_vol(pts[fm.tets[start:start + 1_000_000]])
    if len(fm.prisms):
        w = fm.prisms
        for a, b, c, d in ((0, 1, 2, 5), (0, 1, 5, 4), (0, 4, 5, 3)):
            total += tets_vol(pts[w[:, [a, b, c, d]]])
    return total


def _check_body_hole(fm: FluidMesh, plan: DomainPlan, log=print) -> None:
    """The cells must leave a hole of the body's volume in the domain box. No hole means the
    air was meshed inside the body (a leak in its surface): refuse that mesh."""
    if plan.solid_volume <= 0 or len(fm.pyramids):
        return
    pts = fm.points.astype(np.float64)
    hole = float(np.prod(pts.max(axis=0) - pts.min(axis=0))) - cell_volume(fm)
    log(f"mesh: the cells leave {hole * 1e6:,.1f} cm3 free for the body (CAD solid {plan.solid_volume * 1e6:,.1f} cm3)")
    if hole < 0.7 * plan.solid_volume:
        raise RuntimeError(
            f"the fluid mesh is unusable: the air is meshed inside the body (the cells leave {hole * 1e6:,.0f} cm3 "
            f"free where the body takes {plan.solid_volume * 1e6:,.0f} cm3). The body surface has a leak: faces "
            f"of the STEP that do not join. Rebuild that spot in the CAD and export one closed solid.")


def tet_quality(fm: FluidMesh) -> tuple[int, float, np.ndarray]:
    """(number of sliver tets, worst quality, centroid of the worst tet in m).
    Quality = volume / volume of the regular tet with the same longest edge."""
    n_bad, q_min, where = 0, np.inf, np.zeros(3)
    for start in range(0, len(fm.tets), 1_000_000):          # chunked: 5 M tets would need 1.3 GB at once
        p = fm.points[fm.tets[start:start + 1_000_000]]
        e = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0],
                      p[:, 2] - p[:, 1], p[:, 3] - p[:, 1], p[:, 3] - p[:, 2]], axis=1)
        lmax = np.linalg.norm(e, axis=2).max(axis=1)
        vol = np.abs(np.einsum("ij,ij->i", np.cross(e[:, 0], e[:, 1]), e[:, 2])) / 6.0
        q = vol / (lmax ** 3 / (6.0 * np.sqrt(2.0)))
        i = int(np.argmin(q))
        n_bad += int((q < SLIVER_Q).sum())
        if q[i] < q_min:
            q_min, where = float(q[i]), p[i].mean(axis=0)
    return n_bad, q_min, where


def _generate(dim: int) -> list[str]:
    """Run the mesher with the gmsh log captured; General.AbortOnError is 0 so a
    failed pass logs instead of raising. Returns the error lines."""
    gmsh.logger.start()
    try:
        gmsh.model.mesh.generate(dim)
    except Exception as e:  # noqa: BLE001
        return [f"Error: {e}"]
    finally:
        lines = gmsh.logger.get()
        gmsh.logger.stop()
    return [l for l in lines if l.startswith("Error")]


def _gmsh_reason(errs: list[str]) -> str:
    if not errs:
        return "gmsh gave no reason"
    uniq = list(dict.fromkeys(e.replace("Error   : ", "").replace("Error: ", "").strip() for e in errs))
    return "; ".join(uniq[:3]) + (f" (+{len(uniq) - 3} more)" if len(uniq) > 3 else "")


def _n_tets() -> int:
    types, tags, _ = gmsh.model.mesh.getElements(3)
    return sum(len(t) for t, ty in zip(tags, types) if ty == 4)


def _polydata(pts_all: dict, tris: np.ndarray):
    import pyvista as pv
    tags, coords = pts_all["tags"], pts_all["coords"]
    uniq, inv = np.unique(tris, return_inverse=True)
    idx = np.searchsorted(tags, uniq)
    faces = np.hstack([np.full((len(tris), 1), 3), inv.reshape(-1, 3)]).ravel()
    return pv.PolyData(coords[idx] * MM, faces)


def _painted_surfaces(entries: list | None, body_surfs: list[int], tol_mm: float) -> tuple[dict[int, int], int]:
    """The body surfaces the study's painted faces lie on: ({surface tag: factor}, number not found).
    Each entry holds a point on its face (m); the face is the body surface closest to it, and it counts only
    within `tol_mm` (a body changed in the CAD since the painting loses the face). Two entries on one face:
    the larger factor."""
    from cfem.geometry import Geometry
    out: dict[int, int] = {}
    lost = 0
    if not entries:
        return out, lost
    boxes = {s: np.asarray(gmsh.model.getBoundingBox(2, s)).reshape(2, 3) for s in body_surfs}
    for e in entries:
        try:
            p = np.asarray(e["point"], float).reshape(3) / MM
            fac = int(e.get("factor", 2))
        except Exception:  # noqa: BLE001
            lost += 1
            continue
        cand = sorted((float(np.linalg.norm(np.maximum(0.0, np.maximum(b[0] - p, p - b[1])))), s)
                      for s, b in boxes.items())
        best, best_d = None, np.inf
        for d_box, s in cand:
            if d_box >= best_d:
                break
            d = Geometry._face_distance(s, p)
            if d < best_d:
                best, best_d = s, d
        if best is None or best_d > tol_mm or fac < 2:
            lost += 1
            continue
        out[best] = max(fac, out.get(best, 0))
    return out, lost


def _marker_tri_faces(surf_tags: list[int]) -> np.ndarray:
    """The surface tag of every triangle, in the order `_marker_tris` stacks them."""
    out = []
    for s in surf_tags:
        types, _, nodes = gmsh.model.mesh.getElements(2, s)
        for t, n in zip(types, nodes):
            if t == 2:
                out.append(np.full(len(n) // 3, s, np.int32))
    return np.concatenate(out) if out else np.zeros(0, np.int32)


def _face_points(pd) -> dict[int, list[float]]:
    """A point on every CAD face of the preview surface (m): the centre of the triangle nearest to the
    face's centroid, put onto the CAD surface. A painted face is stored by this point."""
    f = np.asarray(pd.faces).reshape(-1, 4)[:, 1:]
    p = np.asarray(pd.points, np.float64)[f]
    cen = p.mean(axis=1)
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    tags = np.asarray(pd.cell_data["face"])
    out: dict[int, list[float]] = {}
    for s in np.unique(tags):
        m = np.flatnonzero(tags == s)
        w = area[m] / max(float(area[m].sum()), 1e-300)
        c = (cen[m] * w[:, None]).sum(axis=0)
        q = cen[m[int(np.argmin(np.linalg.norm(cen[m] - c, axis=1)))]]
        try:
            cp, _ = gmsh.model.getClosestPoint(2, int(s), (q / MM).tolist())
            cp = np.asarray(cp, float) * MM
            if np.linalg.norm(cp - q) < 0.5 * float(np.sqrt(area[m].mean())) + 1e-9:
                q = cp
        except Exception:  # noqa: BLE001
            pass
        out[int(s)] = [float(x) for x in q]
    return out


def _cell_sizes_mm(pd) -> np.ndarray:
    """Mean edge length of every triangle of a surface in metres, in mm."""
    f = np.asarray(pd.faces).reshape(-1, 4)[:, 1:]
    p = np.asarray(pd.points, np.float64)[f]
    e = (np.linalg.norm(p[:, 1] - p[:, 0], axis=1) + np.linalg.norm(p[:, 2] - p[:, 1], axis=1)
         + np.linalg.norm(p[:, 0] - p[:, 2], axis=1)) / 3.0
    return (e / MM).astype(np.float32)


def _curve_polydata(curves: list[int], pts_all: dict):
    """The mesh edges on the given CAD curves as line segments (m), for the preview."""
    import pyvista as pv
    tags, coords = pts_all["tags"], pts_all["coords"]
    segs = []
    for cv in curves:
        _, _, enodes = gmsh.model.mesh.getElements(1, cv)
        if enodes:
            segs.append(np.asarray(enodes[0], np.int64).reshape(-1, 2))
    if not segs:
        return None
    seg = np.vstack(segs)
    uniq, inv = np.unique(seg, return_inverse=True)
    lines = np.hstack([np.full((len(seg), 1), 2), inv.reshape(-1, 2)]).ravel()
    return pv.PolyData(coords[np.searchsorted(tags, uniq)] * MM, lines=lines)


def _marker_tris(surf_tags: list[int]) -> tuple[np.ndarray, dict]:
    tags, coords, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(tags)
    tags, coords = tags[order], coords.reshape(-1, 3)[order]
    tris = []
    for s in surf_tags:
        types, _, nodes = gmsh.model.mesh.getElements(2, s)
        for t, n in zip(types, nodes):
            if t == 2:
                tris.append(np.asarray(n, np.int64).reshape(-1, 3))
    tri = np.vstack(tris) if tris else np.zeros((0, 3), np.int64)
    return tri, dict(tags=tags, coords=coords)


def _estimate_cells(n_body_tris: int, plan: DomainPlan, kf: int) -> tuple[int, int]:
    """Rough (tetrahedra, prisms) before the volume mesh: near-wall layers (12 tets per
    body triangle, calibrated on the cube), the wake box at its own size, the far
    field. With prism layers the 12 tets per triangle sit on the offset surface
    instead and the prisms are layers x triangles. The wake term was missing
    before: the MK06 skin at 100 m/s came out at 58 M cells against an estimate of 8 M."""
    box = plan.box[1] - plan.box[0]
    far_cells = float(np.prod(box)) / (plan.far_size ** 3) * 3.0
    ext = plan.body_bbox[1] - plan.body_bbox[0]
    wbox = 2.0 * ext                                   # half a body around it on every side
    wbox[kf] = 4.5 * ext[kf]                           # plus three lengths of wake downstream
    wake_vol = float(np.prod(wbox)) * (0.5 if plan.symmetry else 1.0)
    # the box plus its transition zone (Thickness = one body length) at the wake size, 3 cells per h^3
    wake_cells = wake_vol * 2.0 / (plan.wake_size ** 3) * 3.0
    prisms = plan.layers.n * n_body_tris if plan.layers is not None else 0
    return int(12 * n_body_tris + wake_cells + far_cells), int(prisms)


LAYERS_VERSION = 2             # bump when the prism extrusion changes, so cached layered meshes are rebuilt
SHORT_EDGE_FRACTION = 0.05     # mesh edges below this fraction of the wall cell size are collapsed
ALL_WALL_MAX = 2000            # cells with four wall nodes: concave corners (fin roots) are split, far more means thin gaps
ALL_WALL_FRACTION = 5e-3       # (MK06 half rocket: 1,438 of 1.9 M at the fin roots; the cube: 0; the old 100,915 of
                               # 5.4 M were cells inside the solid fins after a failed OCC cut, not gaps)
MESH_VERSION = 3               # bump when the extraction changes, so cached meshes are rebuilt

_TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _collapse_short_edges(pts: np.ndarray, tets: np.ndarray, markers: dict[str, np.ndarray], tol: float
                          ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], int]:
    """Merge the nodes of every tet edge shorter than `tol` (m), drop the tets and
    marker triangles that degenerate, renumber. Returns (pts, tets, markers, n_merged)."""
    pairs = []
    for start in range(0, len(tets), 1_000_000):
        t = tets[start:start + 1_000_000]
        p = pts[t]
        for i, j in _TET_EDGES:
            short = np.linalg.norm(p[:, i] - p[:, j], axis=1) < tol
            if short.any():
                pairs.append(np.sort(np.stack([t[short, i], t[short, j]], axis=1), axis=1))
    if not pairs:
        return pts, tets, markers, 0
    pairs = np.unique(np.vstack(pairs), axis=0)
    parent = np.arange(len(pts))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    root = parent.copy()
    for _ in range(64):                                  # path compression, vectorised
        nxt = root[root]
        if np.array_equal(nxt, root):
            break
        root = nxt
    tets2 = root[tets]
    s = np.sort(tets2, axis=1)
    tets2 = tets2[(s[:, 1:] != s[:, :-1]).all(axis=1)]
    markers2 = {}
    for name, tri in markers.items():
        tri2 = root[tri]
        s = np.sort(tri2, axis=1)
        markers2[name] = tri2[(s[:, 1:] != s[:, :-1]).all(axis=1)].astype(np.int32)
    used = np.unique(tets2)
    remap = np.full(len(pts), -1, np.int64)
    remap[used] = np.arange(len(used))
    for k, v in markers2.items():
        v = remap[v]
        markers2[k] = v[(v >= 0).all(axis=1)].astype(np.int32)   # a face whose tets all collapsed
    return pts[used], remap[tets2], markers2, int(len(pairs))


def _split_all_wall_tets(pts: np.ndarray, tets: np.ndarray, body_tris: np.ndarray, max_split: int
                         ) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Replace every tet whose four nodes all lie on the body by four tets around a new
    centroid node, so each wall node gets an interior neighbour. More than `max_split`
    of them means thin gaps inside the body: left alone. Returns (pts, tets, n_found, n_split)."""
    on_wall = np.zeros(len(pts), bool)
    on_wall[np.unique(body_tris)] = True
    bad = np.flatnonzero(on_wall[tets].all(axis=1))
    if len(bad) == 0 or len(bad) > max_split:
        return pts, tets, int(len(bad)), 0
    t = tets[bad]
    centroids = pts[t].mean(axis=1)
    new_ids = len(pts) + np.arange(len(bad))
    # faces (0,1,2), (0,1,3), (0,2,3), (1,2,3) each with the centroid; orientation fixed afterwards
    new_tets = np.vstack([
        np.column_stack([t[:, 0], t[:, 1], t[:, 2], new_ids]),
        np.column_stack([t[:, 0], t[:, 1], t[:, 3], new_ids]),
        np.column_stack([t[:, 0], t[:, 2], t[:, 3], new_ids]),
        np.column_stack([t[:, 1], t[:, 2], t[:, 3], new_ids]),
    ])
    keep = np.ones(len(tets), bool)
    keep[bad] = False
    return np.vstack([pts, centroids]), np.vstack([tets[keep], new_tets]), int(len(bad)), int(len(bad))


def _extract(groups: dict[str, list[int]], plan: DomainPlan, study: CFDStudy, log=print) -> FluidMesh:
    tags, coords, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(tags)
    tags, coords = tags[order], coords.reshape(-1, 3)[order]
    types, _, nodes = gmsh.model.mesh.getElements(3)
    tets = []
    for t, n in zip(types, nodes):
        if t == 4:
            tets.append(np.asarray(n, np.int64).reshape(-1, 4))
        else:
            raise RuntimeError(f"unexpected 3D element type {t}; only tetrahedra are supported")
    tets = np.vstack(tets)
    # drop unused nodes (gmsh keeps mesh nodes of the removed body volume) and renumber 0-based
    used = np.unique(tets)
    idx = np.searchsorted(tags, used)
    pts = coords[idx] * MM
    remap = np.full(int(tags.max()) + 1, -1, np.int64)
    remap[used] = np.arange(len(used))
    tets0 = remap[tets]
    markers = {}
    for name, stags in groups.items():
        if not stags:
            continue
        tri, _ = _marker_tris(stags)
        tri0 = remap[tri]
        if (tri0 < 0).any():
            raise RuntimeError(f"marker {name} references nodes outside the volume mesh")
        markers[name] = tri0.astype(np.int32)
    # mesh edges far below the wall cell size come from micron-size STEP edges; the tets on them are
    # slivers that SU2 cannot integrate (NaN at the first iteration): collapse them
    pts, tets0, markers, n_collapsed = _collapse_short_edges(pts, tets0, markers, SHORT_EDGE_FRACTION * plan.wall_size)
    if n_collapsed:
        log(f"mesh: collapsed {n_collapsed} edges shorter than {SHORT_EDGE_FRACTION * plan.wall_size * 1e3:.3f} mm "
            f"(micron-size STEP edges)")
    # a tet with all four nodes on the body (thin gap, concave corner) leaves wall nodes without an
    # interior neighbour; SU2's wall function then divides by a zero distance (NaN at iteration 1,
    # MK06 skin: 14 such nodes). Split those tets at their centroid.
    max_split = max(ALL_WALL_MAX, int(ALL_WALL_FRACTION * len(tets0)))
    pts, tets0, n_all_wall, n_split = _split_all_wall_tets(pts, tets0, markers["body"], max_split)
    gap_cells = 0
    if n_split:
        log(f"mesh: split {n_split} cells that had all four nodes on the body (concave corners)")
    elif n_all_wall:
        gap_cells = n_all_wall
        log(f"warning: {n_all_wall:,} cells have all four nodes on the body: the air is meshed inside thin gaps "
            f"of the body (a hollow shell open at the back, parts a few millimetres apart inside a skin). "
            f"SST with wall functions produces NaN there at the first iteration (the run is refused); SA with "
            f"wall functions runs, but the cells inside are wasted and the forces include the gap flow. Export "
            f"one filled solid of the outer skin from the CAD: cap the openings, delete what is inside.")
    # orient tets positively (SU2 expects positive volumes)
    p = pts[tets0]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    neg = vol < 0
    if neg.any():
        tets0[neg, 1], tets0[neg, 2] = tets0[neg, 2].copy(), tets0[neg, 1].copy()
    # projected frontal area of the body along the flow direction
    d = study.conditions.flow_direction_body()
    bt = markers["body"]
    q = pts[bt]
    nrm = 0.5 * np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    frontal = 0.5 * float(np.abs(nrm @ d).sum())
    return FluidMesh(pts.astype(np.float64), tets0.astype(np.int32), markers, plan.ref_length, plan.body_bbox,
                     frontal, plan.wall_size, plan.symmetry, plan.symmetry_coord, gap_cells=gap_cells)


# ------------------------------------------------------------- prism layers
def _wake_box_field(bbox_mm: np.ndarray, ext_mm: np.ndarray, kf: int, sf: int, wake_mm: float, far_mm: float) -> int:
    """Box field: wake size downstream of the body, half a body wide around it."""
    f_wake = gmsh.model.mesh.field.add("Box")
    wlo, whi = bbox_mm[0] - 0.5 * ext_mm, bbox_mm[1] + 0.5 * ext_mm
    if sf > 0:
        whi[kf] = bbox_mm[1][kf] + 3 * ext_mm[kf]
    else:
        wlo[kf] = bbox_mm[0][kf] - 3 * ext_mm[kf]
    for k, letter in enumerate("XYZ"):
        gmsh.model.mesh.field.setNumber(f_wake, f"{letter}Min", float(wlo[k]))
        gmsh.model.mesh.field.setNumber(f_wake, f"{letter}Max", float(whi[k]))
    gmsh.model.mesh.field.setNumber(f_wake, "VIn", wake_mm)
    gmsh.model.mesh.field.setNumber(f_wake, "VOut", far_mm)
    gmsh.model.mesh.field.setNumber(f_wake, "Thickness", float(ext_mm.max()))
    return f_wake


def _refine_box_fields(plan: DomainPlan, wake_mm: float, far_mm: float) -> list[int]:
    """One Box field per refinement box of the study (m, body frame -> mm): its size inside, growing to
    the surrounding size over a distance that keeps neighbouring cells within about 30 % of each other."""
    out = []
    for b in plan.refine_boxes:
        size = float(b["size"]) / MM
        lo, hi = np.asarray(b["lo"], float) / MM, np.asarray(b["hi"], float) / MM
        if size <= 0 or np.any(hi <= lo):
            raise RuntimeError(f"refinement box {b}: needs lo < hi on every axis and a positive size")
        f = gmsh.model.mesh.field.add("Box")
        for k, letter in enumerate("XYZ"):
            gmsh.model.mesh.field.setNumber(f, f"{letter}Min", float(lo[k]))
            gmsh.model.mesh.field.setNumber(f, f"{letter}Max", float(hi[k]))
        gmsh.model.mesh.field.setNumber(f, "VIn", size)
        gmsh.model.mesh.field.setNumber(f, "VOut", far_mm)
        gmsh.model.mesh.field.setNumber(f, "Thickness", max(3.0 * size, (far_mm - size) / 0.3))
        out.append(f)
    return out


def _refine_box_cells(plan: DomainPlan) -> int:
    """Tetrahedra the refinement boxes add (3 per h^3 like the wake term, half as much again for the
    transition zone around each box)."""
    n = 0.0
    for b in plan.refine_boxes:
        e = np.asarray(b["hi"], float) - np.asarray(b["lo"], float)
        n += 1.5 * float(np.prod(e)) / float(b["size"]) ** 3 * 3.0
    return int(n)


def _build_layered(study: CFDStudy, plan: DomainPlan, groups: dict[str, list[int]], lo: np.ndarray, hi: np.ndarray,
                   kf: int, sf: int, sym_axis: str, sym_c_mm: float, bbox_mm: np.ndarray, ext_mm: np.ndarray,
                   wall_mm: float, far_mm: float, wake_mm: float, threads: int, log=print, progress=None) -> FluidMesh:
    """Resolved wall: extrude the body surface mesh into prism layers, then mesh the air
    between the offset surface and the box with tetrahedra in a second gmsh model."""
    t0 = time.time()
    spec_m = plan.layers
    spec = bl.LayerSpec(spec_m.first / MM, spec_m.growth, spec_m.n)          # mm, like the gmsh model
    Lmm = float(ext_mm.max())
    # ---- the body surface mesh (mm, gmsh tags -> local 0-based)
    body_tags, pts_all = _marker_tris(groups["body"])
    uniq, inv = np.unique(body_tags, return_inverse=True)
    tris = inv.reshape(-1, 3).astype(np.int64)
    pts = pts_all["coords"][np.searchsorted(pts_all["tags"], uniq)].astype(np.float64)
    nb = len(pts)
    plane = ("xyz".index(sym_axis), sym_c_mm) if sym_axis else None
    tris, comp = bl.orient_consistently(tris)
    tris, skin_vol = bl.orient_outward(pts, tris, comp, plane)
    solid_mm3 = plan.solid_volume / MM ** 3
    if solid_mm3 > 0 and abs(skin_vol - solid_mm3) > 0.05 * solid_mm3:
        log(f"warning: the body skin encloses {skin_vol / 1e3:.1f} cm3 but the CAD solid has {solid_mm3 / 1e3:.1f} cm3: "
            f"the skin is open or has inner faces; the prism layers may point the wrong way there")
    plane_tol = 1e-5 * Lmm + 1e-9
    loops = bl.boundary_loops(tris)
    if loops and plane is None:
        raise RuntimeError(f"the body surface mesh has {len(loops)} open boundary loops but no symmetry plane: "
                           f"the skin is not closed")
    for lp in loops:
        off = np.abs(pts[lp, plane[0]] - plane[1])
        if off.max() > plane_tol * 10:
            raise RuntimeError("an open edge of the body surface mesh does not lie on the symmetry plane: the skin "
                               "is not closed")
    log(f"layers: extruding {len(tris):,} body triangles ({nb:,} nodes, {len(loops)} loop(s) on the symmetry plane) "
        f"into {spec.n} layers ...")
    ext = bl.extrude(pts, tris, spec, plane, plane_tol, log=log)
    levels = ext.levels                                                      # (n+1, nb, 3) mm
    top = levels[-1]
    log(f"layers: directions smoothed in {ext.smoothing_iters} passes, thickness reduced on {ext.n_reduced:,} nodes "
        f"(min {ext.thickness.min():.2f} mm of {spec.thickness:.2f}), {ext.n_passes} validity passes, "
        f"{time.time() - t0:.0f} s")
    if progress:
        progress(0.35)
    # ---- second gmsh model: the box (geo kernel) and the offset surface (discrete)
    gmsh.model.add(VOL_MODEL)
    gmsh.model.setCurrent(VOL_MODEL)
    gmsh.option.setNumber("Geometry.Tolerance", 1e-8)
    geo = gmsh.model.geo
    X = [[float(lo[0]), float(hi[0])], [float(lo[1]), float(hi[1])], [float(lo[2]), float(hi[2])]]
    corner = {}
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                corner[(i, j, k)] = geo.addPoint(X[0][i], X[1][j], X[2][k])
    line_of = {}

    def line(a, b):
        key = (min(a, b), max(a, b))
        if key not in line_of:
            line_of[key] = geo.addLine(key[0], key[1])
        tag = line_of[key]
        return tag if a < b else -tag

    # the four corners of box face (axis, side) in a consistent loop
    def face_corners(axis: int, side: int):
        others = [m for m in range(3) if m != axis]
        order = [(0, 0), (1, 0), (1, 1), (0, 1)]
        out = []
        for u, v in order:
            idx = [0, 0, 0]
            idx[axis] = side
            idx[others[0]] = u
            idx[others[1]] = v
            out.append(corner[tuple(idx)])
        return out

    ks = "xyz".index(sym_axis) if sym_axis else -1
    sym_side = -1
    if sym_axis:
        sym_side = 0 if abs(sym_c_mm - lo[ks]) <= abs(sym_c_mm - hi[ks]) else 1
    faces: dict[int, str] = {}
    hole_lines: list[int] = []
    loop_point: dict[int, int] = {}                     # top node index -> geo point tag
    for axis in range(3):
        for side in (0, 1):
            c4 = face_corners(axis, side)
            outer = geo.addCurveLoop([line(c4[0], c4[1]), line(c4[1], c4[2]), line(c4[2], c4[3]), line(c4[3], c4[0])])
            inner = []
            if axis == ks and side == sym_side:
                name = "symmetry"
                for lp in loops:
                    ptags = []
                    for i in lp:
                        loop_point[int(i)] = geo.addPoint(*top[i])
                        ptags.append(loop_point[int(i)])
                    lines = [geo.addLine(ptags[m], ptags[(m + 1) % len(ptags)]) for m in range(len(ptags))]
                    hole_lines += lines
                    inner.append(geo.addCurveLoop(lines))
            elif axis == kf:
                upstream_side = (side == 0) if sf > 0 else (side == 1)
                name = "inlet" if upstream_side else "outlet"
            else:
                name = "farfield"
            faces[geo.addPlaneSurface([outer] + inner)] = name
    geo.synchronize()
    s_body = gmsh.model.addDiscreteEntity(2)
    top_tags = np.arange(1, nb + 1)
    on_loop = np.zeros(nb, bool)
    for i, ptag in loop_point.items():
        on_loop[i] = True
        gmsh.model.mesh.addNodes(0, ptag, [int(top_tags[i])], top[i].tolist())
    free = np.flatnonzero(~on_loop)
    gmsh.model.mesh.addNodes(2, s_body, top_tags[free].tolist(), top[free].ravel().tolist())
    gmsh.model.mesh.addElements(2, s_body, [2], [np.arange(1, len(tris) + 1).tolist()], [(tris + 1).ravel().tolist()])
    vol = geo.addVolume([geo.addSurfaceLoop(list(faces) + [s_body])])
    geo.synchronize()
    # every hole line is one element between two offset nodes (set after the last synchronize, which
    # rebuilds the curves and drops mesh constraints set before it)
    for ln in hole_lines:
        gmsh.model.mesh.setTransfiniteCurve(ln, 2)
    for name in MARKERS:
        tags = [s for s, n in faces.items() if n == name]
        if name == "body":
            tags = [s_body]
        if tags:
            gmsh.model.addPhysicalGroup(2, tags, name=name)
    gmsh.model.addPhysicalGroup(3, [vol], name="fluid")
    # sizes: wall size at the offset surface growing to the far size, the wake box
    f_dist = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", [s_body])
    gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 60)
    f_thr = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(f_thr, "InField", f_dist)
    gmsh.model.mesh.field.setNumber(f_thr, "SizeMin", wall_mm)
    gmsh.model.mesh.field.setNumber(f_thr, "SizeMax", far_mm)
    gmsh.model.mesh.field.setNumber(f_thr, "DistMin", 3 * wall_mm)
    gmsh.model.mesh.field.setNumber(f_thr, "DistMax", 3 * Lmm)
    f_wake = _wake_box_field(bbox_mm, ext_mm, kf, sf, wake_mm, far_mm)
    f_boxes = _refine_box_fields(plan, wake_mm, far_mm)
    f_min = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", [f_thr, f_wake] + f_boxes)
    gmsh.model.mesh.field.setAsBackgroundMesh(f_min)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMin", min([0.2 * wall_mm] + [0.5 * float(b["size"]) / MM for b in plan.refine_boxes]))
    gmsh.option.setNumber("Mesh.MeshSizeMax", far_mm)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.option.setNumber("Mesh.OptimizeNetgen", 0)
    gmsh.option.setNumber("General.NumThreads", threads)
    gmsh.option.setNumber("Mesh.MaxNumThreads3D", threads)
    log(f"volume mesh between the prism layers and the far field with {threads} threads ...")
    errs = _generate(3)
    if _n_tets() == 0:
        log("volume mesh failed with HXT (" + _gmsh_reason(errs)[:200] + "); retrying with Delaunay ...")
        gmsh.option.setNumber("Mesh.Algorithm3D", 1)
        gmsh.model.mesh.clear([(3, vol)])
        errs = _generate(3)
        if _n_tets() == 0:
            raise RuntimeError(
                "the volume mesh outside the prism layers failed: " + _gmsh_reason(errs) + ". The offset surface "
                "of the layers probably crosses itself (features of the body smaller than the layer stack: "
                "slots, gaps, needle edges). Use fewer layers, a smaller growth ratio or a simpler body.")
    if progress:
        progress(0.8)
    # ---- assemble
    tags, coords, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(tags)
    tags, coords = tags[order], coords.reshape(-1, 3)[order]
    ng = len(tags)
    types, _, nodes = gmsh.model.mesh.getElements(3)
    tets = [np.asarray(n, np.int64).reshape(-1, 4) for t, n in zip(types, nodes) if t == 4]
    tets = np.vstack(tets)
    remap = np.full(int(tags.max()) + 1, -1, np.int64)
    remap[tags] = np.arange(ng)
    tets0 = remap[tets]
    # the offset nodes as gmsh has them now (it may renumber): match by position
    from scipy.spatial import cKDTree
    dist, gidx = cKDTree(coords).query(top)
    if dist.max() > 1e-6 * Lmm:
        raise RuntimeError(f"the offset surface nodes moved in the volume mesh (up to {dist.max():.3g} mm)")
    n = spec.n

    def level_index(k: int) -> np.ndarray:
        return gidx if k == n else ng + k * nb + np.arange(nb)

    points = np.vstack([coords, levels[:-1].reshape(-1, 3)])
    prisms = bl.prism_connectivity(tris, nb, n, level_index)
    markers: dict[str, np.ndarray] = {"body": level_index(0)[tris]}
    for s, name in faces.items():
        tri_tags, _ = _marker_tris([s])
        if len(tri_tags):
            markers[name] = np.vstack([markers[name], remap[tri_tags]]) if name in markers else remap[tri_tags]
    quads: dict[str, np.ndarray] = {}
    if loops:
        edges = bl.boundary_edges(tris)
        q = []
        for k in range(n):
            a, b = level_index(k), level_index(k + 1)
            q.append(np.column_stack([a[edges[:, 0]], a[edges[:, 1]], b[edges[:, 1]], b[edges[:, 0]]]))
        quads["symmetry"] = np.vstack(q)
    # drop unused nodes, renumber
    used = np.unique(np.concatenate([tets0.ravel(), prisms.ravel()]))
    final = np.full(len(points), -1, np.int64)
    final[used] = np.arange(len(used))
    points = points[used] * MM
    tets0 = final[tets0]
    prisms = final[prisms]
    for k_, v in markers.items():
        v = final[v]
        if (v < 0).any():
            raise RuntimeError(f"marker {k_} references nodes outside the volume mesh")
        markers[k_] = v.astype(np.int32)
    for k_, v in quads.items():
        quads[k_] = final[v].astype(np.int32)
    # orient tets positively (SU2 expects positive volumes)
    p = points[tets0]
    vol6 = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    neg = vol6 < 0
    if neg.any():
        tets0[neg, 1], tets0[neg, 2] = tets0[neg, 2].copy(), tets0[neg, 1].copy()
    pv_ = points[prisms]
    # bottom triangle (0,1,2) must point away from the top node 3 (SU2 / CGNS prism convention)
    v1 = np.einsum("ij,ij->i", np.cross(pv_[:, 1] - pv_[:, 0], pv_[:, 2] - pv_[:, 0]), pv_[:, 3] - pv_[:, 0])
    if (v1 >= 0).any():
        log(f"warning: {int((v1 >= 0).sum())} prisms are inside out")
    d = study.conditions.flow_direction_body()
    bt = markers["body"]
    qb = points[bt]
    nrm = 0.5 * np.cross(qb[:, 1] - qb[:, 0], qb[:, 2] - qb[:, 0])
    frontal = 0.5 * float(np.abs(nrm @ d).sum())
    meta = dict(n=n, first=spec_m.first, growth=spec_m.growth, thickness=spec_m.thickness,
                thickness_min=float(ext.thickness.min()) * MM, reduced_nodes=ext.n_reduced,
                smoothing_iters=ext.smoothing_iters, surface_nodes=nb)
    log(f"layers: {len(prisms):,} prisms, {len(tets0):,} tetrahedra outside them, {len(quads.get('symmetry', ())):,} "
        f"prism faces on the symmetry plane")
    return FluidMesh(points.astype(np.float64), tets0.astype(np.int32), markers, plan.ref_length, plan.body_bbox,
                     frontal, plan.wall_size, plan.symmetry, plan.symmetry_coord, prisms=prisms.astype(np.int32),
                     marker_quads=quads, layers=meta)
