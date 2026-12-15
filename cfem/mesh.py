"""Quadratic tetrahedral meshing of every solid with gmsh, with the bookkeeping
CalculiX needs: element sets per part, element-face surfaces per BRep face,
node sets per face.

Element ordering
----------------
gmsh TET10 (type 11): corners 0-3, mid-edge 4:(0,1) 5:(1,2) 6:(0,2) 7:(0,3) 8:(2,3) 9:(1,3)
CalculiX C3D10:        corners 1-4, mid-edge 5:(1,2) 6:(2,3) 7:(3,1) 8:(1,4) 9:(2,4) 10:(3,4)
so the last two mid-edge nodes are swapped.

CalculiX C3D10 faces (corner nodes, 1-based): S1 = 1-2-3, S2 = 1-4-2, S3 = 2-4-3, S4 = 3-4-1
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import gmsh
import numpy as np

from .geometry import Geometry, ensure_gmsh
from .units import MM

GMSH_TET10 = 11
GMSH_TRI6 = 9
GMSH_TO_CCX = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]
CCX_TET_FACES = {1: (0, 1, 2), 2: (0, 3, 1), 3: (1, 3, 2), 4: (2, 3, 0)}


@dataclass
class MeshSettings:
    size_max: float = 5e-3           # m, global maximum element size
    size_min: float = 0.2e-3         # m, global minimum element size
    curvature_nodes: int = 16        # nodes per 2*pi of curvature
    part_sizes: dict[int, float] = field(default_factory=dict)   # part tag -> size (m)
    part_min_sizes: dict[int, float] = field(default_factory=dict)   # part tag -> minimum size (m); meshed separately
    face_sizes: dict[int, float] = field(default_factory=dict)   # face tag -> size (m)
    algorithm_3d: int = 10           # 10 = HXT (parallel), 1 = Delaunay
    optimize: bool = True
    threads: int = 0                 # 0 = gmsh default


@dataclass
class Mesh:
    node_ids: np.ndarray                                   # (n,) int, sorted
    coords: np.ndarray                                     # (n,3) float, metres
    part_elements: dict[int, tuple[np.ndarray, np.ndarray]]  # part -> (eids (m,), conn (m,10) ccx order)
    face_surfaces: dict[int, np.ndarray]                   # face -> (k,2) [eid, ccx face no]
    face_nodes: dict[int, np.ndarray]                      # face -> node ids
    face_tris: dict[int, np.ndarray]                       # face -> (k,6) TRI6 node ids (gmsh order)
    settings: MeshSettings
    dropped: list[int] = field(default_factory=list)       # parts that could not be meshed and were left out
    source: dict | None = None                             # geometry file (name, size, mtime) a loaded mesh was made from

    # --------------------------------------------------------------- helpers
    def index_of(self, ids) -> np.ndarray:
        return np.searchsorted(self.node_ids, np.asarray(ids))

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def n_elements(self) -> int:
        return sum(len(e[0]) for e in self.part_elements.values())

    @property
    def max_node_id(self) -> int:
        return int(self.node_ids[-1])

    @property
    def max_element_id(self) -> int:
        return max(int(e[0].max()) for e in self.part_elements.values())

    def part_nodes(self, part_tag: int) -> np.ndarray:
        return np.unique(self.part_elements[part_tag][1])

    def face_corner_tris(self, face_tag: int) -> np.ndarray:
        """(k,3) corner node ids of the face triangles, for rendering."""
        return self.face_tris[face_tag][:, :3]

    def summary(self) -> str:
        return f"{self.n_nodes} nodes, {self.n_elements} C3D10 elements, {3*self.n_nodes} DOF"

    # ----------------------------------------------------------- persistence
    def save(self, path: str | Path, source: str | Path | None = None) -> Path:
        """Write the mesh as one compressed .npz so a later session can skip meshing.
        `source` is the geometry file; its name, size and mtime are stored so that
        `load_or_generate` can tell whether the mesh still belongs to it."""
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(path.suffix + ".npz")
        arrays: dict[str, np.ndarray] = {"node_ids": self.node_ids, "coords": self.coords}
        for t, (eid, conn) in self.part_elements.items():
            arrays[f"pe{t}"], arrays[f"pc{t}"] = eid, conn
        for t, tri in self.face_tris.items():
            arrays[f"ft{t}"] = tri
            arrays[f"fs{t}"] = self.face_surfaces.get(t, np.zeros((0, 2), np.int64))
            arrays[f"fn{t}"] = self.face_nodes.get(t, np.zeros(0, np.int64))
        meta = dict(format=1, settings=asdict(self.settings), dropped=[int(t) for t in self.dropped],
                    parts=sorted(int(t) for t in self.part_elements), faces=sorted(int(t) for t in self.face_tris),
                    source=_source_meta(source) if source else self.source)
        arrays["meta"] = np.array(json.dumps(meta))
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Mesh":
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            st = dict(meta["settings"])
            for k in ("part_sizes", "part_min_sizes", "face_sizes"):
                st[k] = {int(a): b for a, b in st.get(k, {}).items()}
            settings = MeshSettings(**{k: v for k, v in st.items() if k in MeshSettings.__dataclass_fields__})
            parts = {t: (z[f"pe{t}"], z[f"pc{t}"]) for t in meta["parts"]}
            face_tris = {t: z[f"ft{t}"] for t in meta["faces"]}
            face_surfaces = {t: z[f"fs{t}"] for t in meta["faces"]}
            face_nodes = {t: z[f"fn{t}"] for t in meta["faces"]}
            return cls(z["node_ids"], z["coords"], parts, face_surfaces, face_nodes, face_tris, settings,
                       dropped=list(meta.get("dropped", [])), source=meta.get("source"))

    def matches(self, source: str | Path, settings: MeshSettings) -> bool:
        """True when this mesh was saved from `source` as it is now, with `settings`
        (thread count aside)."""
        if not self.source or self.source != _source_meta(source):
            return False
        a, b = asdict(self.settings), asdict(settings)
        a.pop("threads", None)
        b.pop("threads", None)
        return a == b


def _source_meta(path: str | Path) -> dict:
    p = Path(path)
    st = p.stat()
    return dict(name=p.name, size=int(st.st_size), mtime=round(st.st_mtime, 3))


def load_or_generate(geom: Geometry, settings: MeshSettings | None, path: str | Path, log=print) -> Mesh:
    """The mesh kept at `path` when it was made from this geometry file (same name,
    size and mtime) with the same settings; otherwise generate() and save it there.
    Loading a saved assembly mesh takes seconds where meshing takes minutes."""
    settings = settings or MeshSettings()
    path = Path(path)
    if path.exists():
        try:
            mesh = Mesh.load(path)
            if geom.path is not None and mesh.matches(geom.path, settings):
                log(f"mesh: loaded {path.name}: {mesh.summary()}")
                if repair(mesh, log):      # a mesh saved before the element repair existed
                    mesh.save(path)
                return mesh
            log(f"mesh: {path.name} was made from another geometry or other settings; meshing again")
        except Exception as e:  # noqa: BLE001
            log(f"mesh: could not read {path.name} ({e}); meshing again")
    mesh = generate(geom, settings, log)
    try:
        mesh.save(path, geom.path)
        log(f"mesh: saved {path.name} ({path.stat().st_size/1e6:.0f} MB)")
    except OSError as e:
        log(f"mesh: could not save {path.name} ({e})")
    return mesh


def generate(geom: Geometry, settings: MeshSettings | None = None, log=print) -> Mesh:
    settings = settings or MeshSettings()
    ensure_gmsh()
    s = geom.scale
    opt = gmsh.option.setNumber
    opt("Mesh.MeshSizeMax", settings.size_max / s)
    opt("Mesh.MeshSizeMin", settings.size_min / s)
    opt("Mesh.MeshSizeFromCurvature", settings.curvature_nodes)
    opt("Mesh.MeshSizeExtendFromBoundary", 1)
    opt("Mesh.MeshSizeFromPoints", 1)
    opt("Mesh.Algorithm", 6)
    opt("Mesh.Algorithm3D", settings.algorithm_3d)
    opt("Mesh.ElementOrder", 2)
    opt("Mesh.SecondOrderLinear", 0)
    opt("Mesh.Optimize", 1 if settings.optimize else 0)
    opt("Mesh.OptimizeNetgen", 0)
    opt("Mesh.HighOrderOptimize", 0)
    if settings.threads:
        opt("General.NumThreads", settings.threads)

    # per-part and per-face sizes through the points of their closure
    for ptag, size in settings.part_sizes.items():
        pts = [e for e in gmsh.model.getBoundary([(3, ptag)], recursive=True) if e[0] == 0]
        gmsh.model.mesh.setSize(pts, size / s)
    for ftag, size in settings.face_sizes.items():
        pts = [e for e in gmsh.model.getBoundary([(2, ftag)], recursive=True) if e[0] == 0]
        gmsh.model.mesh.setSize(pts, size / s)

    gmsh.model.mesh.clear()
    log("meshing ...")
    gmsh.option.setNumber("General.AbortOnError", 0)
    # parts with their own minimum size are left out of the main pass and meshed separately
    # (gmsh's minimum size is global, so a 0.05 mm floor for one sliver part would otherwise
    # refine, and sometimes break, every other part)
    separate = {t: m for t, m in settings.part_min_sizes.items() if t in geom.part_by_tag}
    if separate:
        opt("Mesh.MeshOnlyVisible", 1)
        gmsh.model.setVisibility(gmsh.model.getEntities(), 1, recursive=False)
        gmsh.model.setVisibility([(3, t) for t in separate], 0, recursive=True)
    try:
        gmsh.model.mesh.generate(3)
    finally:
        if separate:
            opt("Mesh.MeshOnlyVisible", 0)
            gmsh.model.setVisibility(gmsh.model.getEntities(), 1, recursive=False)
    extras = []
    dropped: list[int] = []
    groups: dict[float, list[int]] = {}
    for t, m in separate.items():
        groups.setdefault(m, []).append(t)
    empty = [t for t in _empty_volumes(geom) if t not in separate]
    if empty:
        log(f"mesh: no volume elements in {_names(geom, empty)}; re-meshing those parts separately ...")
        groups.setdefault(min(settings.size_min, 0.05e-3), []).extend(empty)
    for size_min, tags in groups.items():
        log(f"mesh: meshing {_names(geom, tags)} separately with a {size_min*1e3:.3g} mm minimum size ...")
        try:
            extras.extend(_mesh_in_aux_model(geom, settings, tags, size_min, log, keep_partial=True))
        except RuntimeError as e:
            log(f"mesh: {e}")
        done = {t for ex in extras for t in ex["parts"]}
        lost = [t for t in tags if t not in done]
        if lost:
            dropped.extend(lost)
            log(f"mesh: WARNING {_names(geom, lost)} left out of the mesh (unticked). Fix the sliver faces in CAD "
                f"and re-export to include them.")
    # NOTE: never merge coincident nodes here. Touching parts must keep their own
    # nodes; the bond is made by *TIE, and partially merged meshes create MPC loops.
    _repair_high_order(log)
    mesh = extract(geom, settings, log, extras, dropped)
    repair(mesh, log)
    return mesh


def _tets_in(tag: int) -> int:
    etypes, etags, _ = gmsh.model.mesh.getElements(3, tag)
    return sum(len(t) for t in etags)


def _empty_volumes(geom: Geometry) -> list[int]:
    return [part.tag for part in geom.parts if _tets_in(part.tag) == 0]


def _names(geom: Geometry, tags) -> str:
    return ", ".join(f"{geom.part_by_tag[t].name} (P{t})" for t in tags)


def _points_of(tag: int):
    return [e for e in gmsh.model.getBoundary([(3, tag)], recursive=True) if e[0] == 0]


def _mesh_in_aux_model(geom: Geometry, settings: MeshSettings, empty: list[int], size_min: float, log,
                       keep_partial: bool = False) -> list[dict]:
    """Mesh the given parts alone in a second model built from the same file
    (same tags) with their own minimum size, escalating per pass if they fail:
    Frontal, a jittered size, the Delaunay surface algorithm, half the size.
    gmsh cannot re-mesh a subset of one model (any generate() rebuilds
    everything, per-entity clears are ignored) and its minimum size is global,
    hence the second model. Returns one block of nodes, elements and face
    triangles per successful pass for extract() to merge; raises if parts stay
    unmeshed unless keep_partial, in which case the caller drops them."""
    s = geom.scale
    opt = gmsh.option.setNumber
    main = gmsh.model.getCurrent()
    saved_min = gmsh.option.getNumber("Mesh.MeshSizeMin")
    geo_opts = ("Geometry.Tolerance", "Geometry.OCCFixDegenerated", "Geometry.OCCFixSmallEdges", "Geometry.OCCFixSmallFaces")
    saved_geo = {k: gmsh.option.getNumber(k) for k in geo_opts}
    # (label, 3D algorithm, 2D algorithm, size factor). Duplicated faces in a CAD export give
    # identical surface triangles that HXT rejects; a changed size or surface algorithm
    # breaks the coincidence, which is why the passes jitter both.
    passes = [(f"a {size_min*1e3:.3g} mm minimum element size", 10, 6, 1.0),
              ("the Frontal algorithm", 4, 6, 1.0),
              ("a 15 % larger element size", 10, 6, 1.15),
              ("the Delaunay surface algorithm", 10, 5, 1.0),
              ("half the element size", 10, 6, 0.5)]
    # the import healing that saves some parts (sub-micron slivers) spoils others (duplicate
    # face patches): the second geometry variant imports the file without any healing
    variants = [("as imported", None), ("without geometry healing", {"Geometry.Tolerance": 1e-8,
                 "Geometry.OCCFixDegenerated": 0, "Geometry.OCCFixSmallEdges": 0, "Geometry.OCCFixSmallFaces": 0})]
    still = list(empty)
    harvested: list[dict] = []
    try:
        for vlabel, geo in variants:
            if not still:
                break
            if gmsh.model.getCurrent() == "cfem_retry":
                gmsh.model.remove()
            gmsh.model.add("cfem_retry")
            for k, v in (geo or saved_geo).items():
                opt(k, v)
            gmsh.model.occ.importShapes(str(geom.path), highestDimOnly=True)
            gmsh.model.occ.synchronize()
            for t in still:                   # the second import must reproduce the tags of the first
                part = geom.part_by_tag[t]
                try:
                    v = gmsh.model.occ.getMass(3, t) * s**3
                except Exception:             # noqa: BLE001
                    v = -1.0
                if abs(v - part.volume) > 1e-4 * max(part.volume, 1e-18):
                    raise RuntimeError(f"Could not mesh {_names(geom, still)} and the retry import did not reproduce "
                                       f"the part numbering; untick the part or clean it in CAD.")
            face_maps = {t: _face_map(geom, t) for t in still}
            opt("Mesh.MeshOnlyVisible", 1)
            if geo:
                log(f"mesh: retrying {_names(geom, still)} on the geometry {vlabel} ...")
            for label, algo, algo2d, factor in passes:
                log(f"mesh: meshing {_names(geom, still)} with {label} ...")
                opt("Mesh.MeshSizeMin", size_min / s)
                opt("Mesh.Algorithm", algo2d)
                # only the parts that still fail are meshed in this pass; a part that succeeded is
                # harvested right away, because every generate() wipes the whole model again
                gmsh.model.setVisibility(gmsh.model.getEntities(), 0, recursive=False)
                gmsh.model.setVisibility([(3, t) for t in still], 1, recursive=True)
                for t in still:
                    gmsh.model.mesh.setAlgorithm(3, t, algo)
                    cur = settings.part_sizes.get(t, settings.size_max)
                    gmsh.model.mesh.setSize(_points_of(t), cur * factor / s)
                gmsh.model.mesh.clear()
                try:
                    gmsh.model.mesh.generate(3)
                except Exception as e:        # noqa: BLE001
                    log(f"mesh: retry failed ({e})")
                done = [t for t in still if _tets_in(t) > 0]
                if done:
                    _repair_high_order(log)
                    block = _harvest(geom, done, face_maps)
                    harvested.append(block)
                    log(f"mesh: {_names(geom, done)} meshed separately with {label}{' ' + vlabel if geo else ''} "
                        f"({sum(len(block['parts'][t][0]) for t in done)} elements)")
                still = [t for t in still if t not in done]
                if not still:
                    break
        if still and not keep_partial:
            raise RuntimeError(
                f"Could not mesh the volume of: {_names(geom, still)}. The surface of these parts is not watertight "
                f"for the mesher (sliver faces or features far below the element size), even with a "
                f"{size_min*1e3:.3g} mm minimum size. Options: untick the part in Parts, or remove the sliver feature "
                f"in CAD and re-export.")
        if still:
            log(f"mesh: could not mesh {_names(geom, still)} even separately")
        return harvested
    finally:
        opt("Mesh.MeshOnlyVisible", 0)
        opt("Mesh.MeshSizeMin", saved_min)
        opt("Mesh.Algorithm", 6)
        for k, v in saved_geo.items():
            opt(k, v)
        try:
            gmsh.model.setCurrent("cfem_retry")
            gmsh.model.remove()
        except Exception:                     # noqa: BLE001
            pass
        gmsh.model.setCurrent(main)


def _face_map(geom: Geometry, t: int) -> dict[int, int]:
    """Faces of part `t` in the current (auxiliary) model -> face tags of the main
    model, matched by centroid and area. Tags agree when the auxiliary import used
    the same healing; an unhealed import can renumber faces, hence the matching."""
    s = geom.scale
    main_faces = geom.part_by_tag[t].faces
    out: dict[int, int] = {}
    for d, f in gmsh.model.getBoundary([(3, t)], oriented=False, recursive=False):
        if d != 2:
            continue
        try:
            c = np.array(gmsh.model.occ.getCenterOfMass(2, f)) * s
            a = gmsh.model.occ.getMass(2, f) * s**2
        except Exception:                     # noqa: BLE001
            continue
        best, best_d = None, np.inf
        for mf in main_faces:
            if abs(mf.area - a) > 0.02 * max(mf.area, a, 1e-18):
                continue
            dc = float(np.linalg.norm(mf.centroid - c))
            if dc < best_d:
                best, best_d = mf, dc
        if best is not None and best_d < 0.05e-3:
            out[int(f)] = best.tag
    return out


def _harvest(geom: Geometry, tags: list[int], face_maps: dict[int, dict[int, int]] | None = None) -> dict:
    """Nodes, elements and face triangles of the given parts from the current model,
    restricted to the nodes those parts use (other parts' leftovers are ignored).
    `face_maps` translates auxiliary face tags to main-model face tags."""
    s = geom.scale
    parts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    face_tris: dict[int, np.ndarray] = {}
    used: list[np.ndarray] = []
    for t in tags:
        etypes, etags, enodes = gmsh.model.mesh.getElements(3, t)
        conns, eids = [], []
        for et, tg, nd in zip(etypes, etags, enodes):
            if et == GMSH_TET10:
                conns.append(np.asarray(nd, dtype=np.int64).reshape(-1, 10)[:, GMSH_TO_CCX])
                eids.append(np.asarray(tg, dtype=np.int64))
        conn = np.vstack(conns)
        parts[t] = (np.concatenate(eids), conn)
        used.append(conn.ravel())
        fmap = (face_maps or {}).get(t) or {f.tag: f.tag for f in geom.part_by_tag[t].faces}
        for face in geom.part_by_tag[t].faces:
            face_tris[face.tag] = np.zeros((0, 6), np.int64)
        for aux_tag, main_tag in fmap.items():
            etypes, etags, enodes = gmsh.model.mesh.getElements(2, aux_tag)
            tris = [np.asarray(nd, dtype=np.int64).reshape(-1, 6) for et, nd in zip(etypes, enodes) if et == GMSH_TRI6]
            tri = np.vstack(tris) if tris else np.zeros((0, 6), np.int64)
            face_tris[main_tag] = tri
            if len(tri):
                used.append(tri.ravel())
    all_tags, xyz, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(all_tags)
    node_ids = np.asarray(all_tags, dtype=np.int64)[order]
    coords = np.asarray(xyz, float).reshape(-1, 3)[order] * s
    keep = np.isin(node_ids, np.unique(np.concatenate(used)))
    return dict(node_ids=node_ids[keep], coords=coords[keep], parts=parts, face_tris=face_tris)


def invalid_tets() -> np.ndarray:
    """Tags of TET10 elements with a non-positive Jacobian somewhere."""
    etypes, etags, _ = gmsh.model.mesh.getElements(3)
    bad = []
    for et, tg in zip(etypes, etags):
        if et != GMSH_TET10 or len(tg) == 0:
            continue
        q = gmsh.model.mesh.getElementQualities(tg, "minDetJac")
        q = np.asarray(q)
        bad.append(np.asarray(tg)[q <= 0])
    return np.concatenate(bad) if bad else np.zeros(0, np.int64)


def _repair_high_order(log) -> None:
    """Curved mid-edge nodes on small cylinders/cones can fold coarse elements
    (CalculiX: 'nonpositive jacobian'). A few are worth gmsh's high-order optimiser,
    which keeps the curvature; the rest is left to repair(), which straightens the
    edges of the folded elements on the extracted arrays. (gmsh's own straight-sided
    switch, setOrder(2) with SecondOrderLinear, leaves an existing second-order mesh
    untouched, so it is not used.)"""
    bad = invalid_tets()
    if len(bad) == 0:
        return
    # the optimiser walks the whole mesh: ~10 min on a 400k-element assembly for a few hundred
    # folded elements, so it is only tried for a handful
    if len(bad) <= 100:
        log(f"mesh: {len(bad)} inverted quadratic elements, running high-order optimisation ...")
        try:
            gmsh.option.setNumber("Mesh.HighOrderOptimize", 2)
            gmsh.model.mesh.optimize("HighOrderElastic")
            gmsh.model.mesh.optimize("HighOrder")
        except Exception as e:  # noqa: BLE001
            log(f"mesh: optimisation failed ({e})")
        bad = invalid_tets()
        if len(bad) == 0:
            log("mesh: all elements valid after optimisation")
            return
    log(f"mesh: {len(bad)} inverted quadratic elements; their edges will be straightened")


# ------------------------------------------------------------------ element repair
# CalculiX (e_c3d) rejects a C3D10 whose Jacobian is below 1e-20 at any of its four
# Gauss points. Shape-function derivatives of the 10-node tet at those points, ccx order:
# corners 1-4, mid-edge 5:(1,2) 6:(2,3) 7:(3,1) 8:(1,4) 9:(2,4) 10:(3,4).
_TET_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
_CCX_JAC_MIN = 1e-20


def _tet10_gauss_derivatives() -> np.ndarray:
    a, b = 0.1381966011250105, 0.5854101966249685
    pts = ((a, a, a), (b, a, a), (a, b, a), (a, a, b))
    dL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    out = np.zeros((4, 10, 3))
    for g, (xi, eta, zeta) in enumerate(pts):
        L = np.array([1 - xi - eta - zeta, xi, eta, zeta])
        for i in range(4):
            out[g, i] = (4 * L[i] - 1) * dL[i]
        for k, (i, j) in enumerate(_TET_EDGES):
            out[g, 4 + k] = 4 * (L[i] * dL[j] + L[j] * dL[i])
    return out


_TET10_DN = _tet10_gauss_derivatives()


def element_jacobians(mesh: Mesh, conn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(min Gauss-point Jacobian, straight-sided Jacobian = 6 x volume) per element."""
    p = mesh.coords[mesh.index_of(conn)]                     # (m, 10, 3)
    det = np.linalg.det(np.einsum("gnk,mnj->mgkj", _TET10_DN, p)).min(axis=1)
    c = p[:, :4]
    vol6 = np.einsum("ij,ij->i", np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), c[:, 3] - c[:, 0])
    return det, vol6


def repair(mesh: Mesh, log=print, max_passes: int = 25) -> int:
    """Make every element acceptable to CalculiX, in place, on the mesh arrays (so it
    applies to loaded meshes and to parts meshed in the auxiliary model alike):
    collapsed tets (no volume even with straight edges) are dropped, and elements folded
    by their curved mid-nodes get straight edges, repeated until none is left because a
    straightened edge changes the neighbours too. Returns the number of changes."""
    threshold = 10 * _CCX_JAC_MIN
    dropped_total = 0
    straightened = set()
    for _ in range(max_passes):
        changed = False
        for t in list(mesh.part_elements):
            eids, conn = mesh.part_elements[t]
            if len(eids) == 0:
                continue
            det, vol6 = element_jacobians(mesh, conn)
            collapsed = vol6 <= threshold
            if collapsed.any():
                keep = ~collapsed
                _drop_from_faces(mesh, eids[collapsed], conn[collapsed], eids[keep], conn[keep])
                mesh.part_elements[t] = (eids[keep], conn[keep])
                dropped_total += int(collapsed.sum())
                log(f"mesh: P{t}: {int(collapsed.sum())} collapsed element(s) without volume dropped")
                eids, conn, det = eids[keep], conn[keep], det[keep]
                changed = True
            folded = det <= threshold
            if folded.any():
                c = conn[folded]
                for k, (i, j) in enumerate(_TET_EDGES):
                    mid = mesh.index_of(c[:, 4 + k])
                    mesh.coords[mid] = 0.5 * (mesh.coords[mesh.index_of(c[:, i])] + mesh.coords[mesh.index_of(c[:, j])])
                    straightened.update(mid.tolist())
                changed = True
        if not changed:
            break
    fixed_faces = _reconcile_faces(mesh)
    pruned = _prune_unused_nodes(mesh, log)
    remaining = sum(int((element_jacobians(mesh, conn)[0] <= threshold).sum())
                    for eids, conn in mesh.part_elements.values() if len(eids))
    if straightened:
        log(f"mesh: {len(straightened)} mid-nodes moved onto straight edges to unfold curved elements")
    if fixed_faces:
        log(f"mesh: {fixed_faces} face(s) re-aligned with their element faces")
    if remaining:
        log(f"mesh: WARNING {remaining} invalid elements remain; refine the mesh around small features")
    return dropped_total + len(straightened) + fixed_faces + pruned


_EDGE_MID = {frozenset(e): 4 + n for n, e in enumerate(_TET_EDGES)}


def _tri6(c, idx) -> list[int]:
    """TRI6 (gmsh order: corners, then the mid-nodes of edges 0-1, 1-2, 2-0) of CalculiX
    face `idx` of the tet with connectivity `c` (ccx order)."""
    i, j, k = idx
    return [int(c[i]), int(c[j]), int(c[k]), int(c[_EDGE_MID[frozenset((i, j))]]),
            int(c[_EDGE_MID[frozenset((j, k))]]), int(c[_EDGE_MID[frozenset((k, i))]])]


def _drop_from_faces(mesh: Mesh, gone: np.ndarray, gone_conn: np.ndarray, eids: np.ndarray, conn: np.ndarray) -> None:
    """Take the dropped tets' triangles out of face_surfaces / face_tris / face_nodes, keeping
    the two arrays row for row (the writer pairs them), and put the faces of the surviving
    neighbours that the dropped tets exposed into the same geometric face, so *SURFACE and
    *DLOAD stay complete."""
    gone_set = set(gone.tolist())
    touch = np.isin(conn[:, :4], gone_conn[:, :4]).any(axis=1)
    lut: dict[frozenset, tuple[int, int, list[int]]] = {}
    for e, c in zip(eids[touch], conn[touch]):
        for fno, idx in CCX_TET_FACES.items():
            lut[frozenset(int(c[i]) for i in idx)] = (int(e), fno, _tri6(c, idx))
    gone_row = {int(e): c for e, c in zip(gone, gone_conn)}
    for f, surf in mesh.face_surfaces.items():
        if len(surf) == 0:
            continue
        bad = np.isin(surf[:, 0], gone)
        if not bad.any():
            continue
        tris = mesh.face_tris.get(f)
        aligned = tris is not None and len(tris) == len(surf)
        new_surf = [row for row, b in zip(surf.tolist(), bad) if not b]
        new_tris = [row for row, b in zip(tris.tolist(), bad) if not b] if aligned else None
        for row, b in zip(surf.tolist(), bad):
            if not b:
                continue
            c = gone_row[int(row[0])]
            hit = lut.get(frozenset(int(c[i]) for i in CCX_TET_FACES[int(row[1])]))
            if hit and hit[0] not in gone_set and [hit[0], hit[1]] not in new_surf:
                new_surf.append([hit[0], hit[1]])
                if aligned:
                    new_tris.append(hit[2])
        mesh.face_surfaces[f] = np.asarray(new_surf, np.int64).reshape(-1, 2)
        if aligned:
            mesh.face_tris[f] = np.asarray(new_tris, np.int64).reshape(-1, 6)
            mesh.face_nodes[f] = np.unique(mesh.face_tris[f]) if new_tris else np.zeros(0, np.int64)


def _reconcile_faces(mesh: Mesh) -> int:
    """Faces whose triangle list and element-face list have different lengths (caches saved
    by an earlier repair) get their triangles rebuilt from the element faces. Returns how many."""
    bad = [f for f, surf in mesh.face_surfaces.items()
           if len(surf) != len(mesh.face_tris.get(f, np.zeros((0, 6), np.int64)))]
    if not bad:
        return 0
    need = set()
    for f in bad:
        need.update(mesh.face_surfaces[f][:, 0].tolist())
    conn_of: dict[int, np.ndarray] = {}
    for eids, conn in mesh.part_elements.values():
        if len(eids) == 0:
            continue
        hit = np.isin(eids, list(need))
        for e, c in zip(eids[hit], conn[hit]):
            conn_of[int(e)] = c
    for f in bad:
        rows = [(int(e), int(s)) for e, s in mesh.face_surfaces[f].tolist() if int(e) in conn_of]
        mesh.face_surfaces[f] = np.asarray(rows, np.int64).reshape(-1, 2)
        tris = [_tri6(conn_of[e], CCX_TET_FACES[s]) for e, s in rows]
        mesh.face_tris[f] = np.asarray(tris, np.int64).reshape(-1, 6)
        mesh.face_nodes[f] = np.unique(mesh.face_tris[f]) if tris else np.zeros(0, np.int64)
    return len(bad)


def _prune_unused_nodes(mesh: Mesh, log=print) -> int:
    """Remove nodes that no element references (dropped tets): CalculiX leaves them out of
    the .frd, and saved results are matched to the mesh node for node."""
    parts = [c.ravel() for _, c in mesh.part_elements.values() if len(c)]
    if not parts:
        return 0
    used = np.unique(np.concatenate(parts))
    keep = np.isin(mesh.node_ids, used)
    n = int((~keep).sum())
    if n == 0:
        return 0
    mesh.node_ids, mesh.coords = mesh.node_ids[keep], mesh.coords[keep]
    for f, fn in mesh.face_nodes.items():
        if len(fn):
            mesh.face_nodes[f] = fn[np.isin(fn, used)]
    for f, tris in mesh.face_tris.items():
        if len(tris):
            ok = np.isin(tris, used).all(axis=1)
            if not ok.all():
                mesh.face_tris[f] = tris[ok]
                surf = mesh.face_surfaces.get(f)
                if surf is not None and len(surf) == len(tris):
                    mesh.face_surfaces[f] = surf[ok]
    log(f"mesh: {n} node(s) used by no element removed")
    return n


def extract(geom: Geometry, settings: MeshSettings, log=print, extras=None, dropped=None) -> Mesh:
    """Build the Mesh from the current gmsh model; `extras` holds parts that were
    meshed in the auxiliary model (see _mesh_in_aux_model), whose node and
    element numbers are shifted past the main model's; `dropped` parts get no
    elements and empty faces."""
    dropped = set(dropped or [])
    s = geom.scale
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(tags)
    node_ids = np.asarray(tags, dtype=np.int64)[order]
    coords = np.asarray(xyz, float).reshape(-1, 3)[order] * s
    extra_parts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    extra_tris: dict[int, np.ndarray] = {}
    if isinstance(extras, dict):
        extras = [extras]
    _, all_tags, _ = gmsh.model.mesh.getElements()
    offset_e = int(max((int(t.max()) for t in all_tags if len(t)), default=0)) + 1
    for extra in extras or []:
        offset_n = int(node_ids.max()) + 1 if len(node_ids) else 1
        node_ids = np.concatenate([node_ids, extra["node_ids"] + offset_n])
        coords = np.vstack([coords, extra["coords"]])
        for t, (e, c) in extra["parts"].items():
            extra_parts[t] = (e + offset_e, c + offset_n)
        offset_e += int(max((int(e.max()) for e, _ in extra["parts"].values()), default=0)) + 1
        for f, tri in extra["face_tris"].items():
            extra_tris[f] = tri + offset_n if len(tri) else tri

    part_elements: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    face_lookup: dict[int, dict[frozenset, tuple[int, int]]] = {}
    for part in geom.parts:
        if part.tag in dropped:
            continue
        if part.tag in extra_parts:
            eid, conn = extra_parts[part.tag]
        else:
            etypes, etags, enodes = gmsh.model.mesh.getElements(3, part.tag)
            conns, eids = [], []
            for et, tg, nd in zip(etypes, etags, enodes):
                if et != GMSH_TET10:
                    raise RuntimeError(f"unexpected 3D element type {et} in part {part.tag}; need TET10")
                c = np.asarray(nd, dtype=np.int64).reshape(-1, 10)[:, GMSH_TO_CCX]
                conns.append(c)
                eids.append(np.asarray(tg, dtype=np.int64))
            if not conns:
                raise RuntimeError(f"part {part.tag} ({part.name}) produced no volume elements")
            conn = np.vstack(conns)
            eid = np.concatenate(eids)
        part_elements[part.tag] = (eid, conn)
        lut: dict[frozenset, tuple[int, int]] = {}
        for e, c in zip(eid, conn):
            for fno, (a, b, cc) in CCX_TET_FACES.items():
                lut[frozenset((c[a], c[b], c[cc]))] = (int(e), fno)
        face_lookup[part.tag] = lut

    face_surfaces: dict[int, np.ndarray] = {}
    face_nodes: dict[int, np.ndarray] = {}
    face_tris: dict[int, np.ndarray] = {}
    for ftag, face in geom.faces.items():
        if face.part_tag in dropped:
            tris, owners = [], []
        elif ftag in extra_tris:
            tris = [extra_tris[ftag]] if len(extra_tris[ftag]) else []
            owners = [face.part_tag]
        else:
            etypes, etags, enodes = gmsh.model.mesh.getElements(2, ftag)
            tris = []
            for et, nd in zip(etypes, enodes):
                if et != GMSH_TRI6:
                    continue
                tris.append(np.asarray(nd, dtype=np.int64).reshape(-1, 6))
            owners = [int(t) for t in gmsh.model.getAdjacencies(2, ftag)[0]] or [face.part_tag]
        if not tris:
            face_tris[ftag] = np.zeros((0, 6), np.int64)
            face_surfaces[ftag] = np.zeros((0, 2), np.int64)
            face_nodes[ftag] = np.zeros(0, np.int64)
            continue
        tri = np.vstack(tris)
        face_tris[ftag] = tri
        face_nodes[ftag] = np.unique(tri)
        surf = []
        for t in tri:
            key = frozenset(t[:3].tolist())
            hit = None
            for ptag in owners:
                hit = face_lookup.get(ptag, {}).get(key)
                if hit:
                    break
            if hit is None:
                raise RuntimeError(f"face {ftag}: surface triangle not found in any tet of part {face.part_tag}")
            surf.append(hit)
        face_surfaces[ftag] = np.asarray(surf, dtype=np.int64)

    mesh = Mesh(node_ids, coords, part_elements, face_surfaces, face_nodes, face_tris, settings,
                dropped=sorted(dropped))
    log(f"mesh: {mesh.summary()}")
    return mesh
