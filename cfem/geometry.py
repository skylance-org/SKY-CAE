"""STEP import and BRep bookkeeping through gmsh / OpenCASCADE.

gmsh is a process-wide singleton. One Geometry object owns the current gmsh
model; loading a new file clears the previous one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import gmsh
import numpy as np

from .units import MM


def ensure_gmsh(verbose: bool = False) -> None:
    if not gmsh.isInitialized():
        # interruptible=False: no SIGINT handler, which Python allows only on the main thread
        # (the flow preview may be the first gmsh call of a session, from a worker thread)
        try:
            gmsh.initialize(interruptible=False)
        except TypeError:                 # older gmsh without the argument
            gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    gmsh.option.setNumber("General.Verbosity", 2)


@dataclass
class Face:
    tag: int
    part_tag: int
    area: float                # m^2
    centroid: np.ndarray       # m
    bbox: np.ndarray           # (2,3) m
    kind: str = ""             # Plane, Cylinder, ... from OCC

    @property
    def label(self) -> str:
        return f"F{self.tag}"


@dataclass
class Part:
    tag: int
    name: str
    volume: float              # m^3
    centroid: np.ndarray       # m
    bbox: np.ndarray           # (2,3) m
    faces: list[Face] = field(default_factory=list)
    path: str = ""             # assembly path from the STEP labels, e.g. "Top/Sub:1/Sub/Part"

    @property
    def label(self) -> str:
        return f"P{self.tag}"


class Geometry:
    """A loaded STEP assembly: solids ("parts") and their boundary faces."""

    def __init__(self) -> None:
        self.path: Path | None = None
        self.parts: list[Part] = []
        self.faces: dict[int, Face] = {}
        self.part_by_tag: dict[int, Part] = {}
        self.scale: float = MM

    # ------------------------------------------------------------------ load
    def load(self, path: str | Path, scale: float = MM) -> "Geometry":
        ensure_gmsh()
        self.path = Path(path)
        self.scale = scale
        self._check_complete(self.path)
        gmsh.clear()
        gmsh.model.add("cfem")
        gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
        gmsh.option.setNumber("Geometry.OCCFixDegenerated", 1)
        # OCCFixSmallEdges breaks some Inventor parts (wires no longer close: DH04-30087 in the
        # DH06 assembly); the 1 um tolerance below already heals sub-micron sliver edges (DH05-30004)
        gmsh.option.setNumber("Geometry.OCCFixSmallEdges", 0)
        gmsh.option.setNumber("Geometry.OCCFixSmallFaces", 1)
        gmsh.option.setNumber("Geometry.OCCSewFaces", 0)
        # healing tolerance 1 um (the file is in mm): removes sub-micron sliver edges
        # that otherwise make the surface mesh non-manifold and the 3D mesh impossible
        gmsh.option.setNumber("Geometry.Tolerance", 1e-3)
        # one unfixable face in a 1000-body assembly must not abort the import:
        # log errors instead of raising, then drop what is degenerate in _collect()
        gmsh.option.setNumber("General.AbortOnError", 0)
        self.import_errors: list[str] = []
        gmsh.logger.start()
        try:
            gmsh.model.occ.importShapes(str(self.path), highestDimOnly=True)
            gmsh.model.occ.synchronize()
        finally:
            self.import_errors = [l for l in gmsh.logger.get() if l.startswith("Error")]
            gmsh.logger.stop()
        self._collect()
        return self

    @staticmethod
    def _check_complete(path: Path) -> None:
        """A STEP file must end with END-ISO-10303-21. A missing marker means the
        file was cut off (interrupted copy or export) and no reader can load it."""
        try:
            size = path.stat().st_size
            with open(path, "rb") as fh:
                fh.seek(max(0, size - 4096))
                tail = fh.read()
        except OSError as e:
            raise RuntimeError(f"cannot open {path}: {e}") from e
        if b"END-ISO-10303-21" not in tail:
            raise RuntimeError(
                f"{path.name} is incomplete: it does not end with END-ISO-10303-21 "
                f"({size/1e6:.1f} MB). The copy or the CAD export was cut off. Re-export or re-copy the file.")

    def _collect(self) -> None:
        self.parts.clear()
        self.faces.clear()
        self.part_by_tag.clear()
        s = self.scale
        vols = gmsh.model.getEntities(3)
        # fallback names from the STEP text (Fusion 360 puts body names on the BREP entities)
        from .step_names import brep_names
        fallback = brep_names(self.path) if self.path else []
        if len(fallback) != len(vols):
            fallback = []
        seen: dict[str, int] = {}
        self.skipped: list[str] = []
        for i, (dim, vtag) in enumerate(vols):
            label = gmsh.model.getEntityName(3, vtag) or ""
            path = label[7:] if label.startswith("Shapes/") else label
            name = label.split("/")[-1] if "/" in label else label
            if not name.strip() or "STEP translator" in name or name.strip().upper() == "COMPOUND":
                name = fallback[i] if fallback and fallback[i].strip() else f"Solid {vtag}"
            if name in seen:
                seen[name] += 1
                name = f"{name} #{seen[name]}"
            else:
                seen[name] = 1
            # degenerate or broken solids (void bounding box, zero volume) must not kill the import
            try:
                bb = np.array(gmsh.model.getBoundingBox(3, vtag)).reshape(2, 3) * s
                vol = gmsh.model.occ.getMass(3, vtag) * s**3
                cen = np.array(gmsh.model.occ.getCenterOfMass(3, vtag)) * s
            except Exception as e:  # noqa: BLE001
                self.skipped.append(f"{name} (P{vtag}): {e}")
                continue
            if not np.all(np.isfinite(bb)) or not np.isfinite(vol) or vol <= 0 or np.any(bb[1] - bb[0] < 0):
                self.skipped.append(f"{name} (P{vtag}): degenerate (volume {vol*1e9:.3g} mm3)")
                continue
            part = Part(tag=vtag, name=name, volume=vol, centroid=cen, bbox=bb, path=path)
            for fdim, ftag in gmsh.model.getBoundary([(3, vtag)], oriented=False, recursive=False):
                if fdim != 2:
                    continue
                if ftag in self.faces:
                    # a face shared by two solids (fused geometry); keep first owner
                    part.faces.append(self.faces[ftag])
                    continue
                try:
                    area = gmsh.model.occ.getMass(2, ftag) * s**2
                    fc = np.array(gmsh.model.occ.getCenterOfMass(2, ftag)) * s
                    fb = np.array(gmsh.model.getBoundingBox(2, ftag)).reshape(2, 3) * s
                    kind = gmsh.model.getType(2, ftag)
                except Exception:  # noqa: BLE001
                    area, fc, fb, kind = 0.0, cen.copy(), bb.copy(), "Unknown"
                face = Face(tag=ftag, part_tag=vtag, area=area, centroid=fc, bbox=fb, kind=kind)
                self.faces[ftag] = face
                part.faces.append(face)
            self.parts.append(part)
            self.part_by_tag[vtag] = part
        if not self.parts:
            raise RuntimeError("no usable solids in the file")

    # --------------------------------------------------------------- queries
    @property
    def bbox(self) -> np.ndarray:
        lo = np.min([p.bbox[0] for p in self.parts], axis=0)
        hi = np.max([p.bbox[1] for p in self.parts], axis=0)
        return np.array([lo, hi])

    @property
    def size(self) -> float:
        bb = self.bbox
        return float(np.linalg.norm(bb[1] - bb[0]))

    def face_at(self, point, part_tag: int | None = None) -> Face | None:
        """Face whose trimmed surface is closest to `point` (m).

        gmsh projects onto the untrimmed underlying surface (a plane through the
        point anywhere in the assembly would win), so the projection only counts
        when it lies inside the face boundary; otherwise the nearest point of the
        face is on one of its edges, see `_face_distance`. Faces are visited in
        order of bounding-box distance, a lower bound of the true distance, so
        the search stops as soon as no remaining face can be closer."""
        pm = np.asarray(point, float)
        p = pm / self.scale
        cands = self.faces.values() if part_tag is None else self.part_by_tag[part_tag].faces
        boxed = sorted((float(np.linalg.norm(np.maximum(0.0, np.maximum(f.bbox[0] - pm, pm - f.bbox[1])))), f.tag, f)
                       for f in cands)
        best, best_d = None, np.inf
        for d_box, _, f in boxed:
            if d_box >= best_d:
                break
            d = self._face_distance(f.tag, p) * self.scale
            if d < best_d:
                best, best_d = f, d
        return best

    @staticmethod
    def _face_distance(ftag: int, p: np.ndarray) -> float:
        """Distance (model units) from p to the trimmed face: the surface projection
        when it lies inside the face boundary, else the nearest point on the face's
        edges (gmsh clamps edge projections to the edge range, so those are exact)."""
        d_proj, inside = np.inf, None
        try:
            cp, par = gmsh.model.getClosestPoint(2, ftag, p)
            d_proj = float(np.linalg.norm(np.asarray(cp) - p))
            inside = gmsh.model.isInside(2, ftag, list(par), parametric=True) > 0
        except Exception:
            pass
        if inside:
            return d_proj
        d_edge = np.inf
        try:
            edges = gmsh.model.getBoundary([(2, ftag)], oriented=False, recursive=False)
        except Exception:
            edges = []
        for dim, ctag in edges:
            if dim != 1:
                continue
            try:
                cp, _ = gmsh.model.getClosestPoint(1, abs(ctag), p)
            except Exception:
                continue
            d_edge = min(d_edge, float(np.linalg.norm(np.asarray(cp) - p)))
        if np.isfinite(d_edge):
            return d_edge
        return d_proj if inside is None else np.inf     # inside-test unavailable: untrimmed distance

    def closest_point(self, face_tag: int, points: np.ndarray) -> np.ndarray:
        """Closest points on the BRep face for an (n,3) array of points (m)."""
        pts = np.asarray(points, float) / self.scale
        cp, _ = gmsh.model.getClosestPoint(2, face_tag, pts.ravel())
        return np.asarray(cp).reshape(-1, 3) * self.scale

    def summary(self) -> str:
        lines = [f"{self.path.name}: {len(self.parts)} solids, {len(self.faces)} faces"]
        if getattr(self, "import_errors", None):
            lines.append(f"  {len(self.import_errors)} geometry errors ignored, e.g. {self.import_errors[0][:120]}")
        if getattr(self, "skipped", None):
            lines.append(f"  skipped {len(self.skipped)} degenerate solids: " + "; ".join(self.skipped[:5])
                         + (" ..." if len(self.skipped) > 5 else ""))
        for p in self.parts:
            lines.append(f"  P{p.tag:<4} {p.name:<40} V={p.volume*1e9:10.1f} mm3  faces={len(p.faces)}")
        return "\n".join(lines)
