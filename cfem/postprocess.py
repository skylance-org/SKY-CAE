"""Stresses, safety factors and flags from CalculiX nodal results."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .frd_reader import FrdResults
from .materials import MaterialLibrary, Material
from .mesh import Mesh
from .model import Model

STATUS_OK, STATUS_TEST, STATUS_FAIL = 0, 1, 2


def von_mises(s: np.ndarray) -> np.ndarray:
    sxx, syy, szz, sxy, syz, szx = (s[:, i] for i in range(6))
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                   + 3.0 * (sxy ** 2 + syz ** 2 + szx ** 2))


def principal(s: np.ndarray) -> np.ndarray:
    """(n,3) principal stresses sorted descending (s1 >= s2 >= s3)."""
    t = np.zeros((len(s), 3, 3))
    t[:, 0, 0], t[:, 1, 1], t[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
    t[:, 0, 1] = t[:, 1, 0] = s[:, 3]
    t[:, 1, 2] = t[:, 2, 1] = s[:, 4]
    t[:, 0, 2] = t[:, 2, 0] = s[:, 5]
    ev = np.linalg.eigvalsh(t)
    return ev[:, ::-1]


@dataclass
class PartResult:
    part_tag: int
    name: str
    material: str
    target_sf: float
    max_vm: float
    max_s1: float
    min_s3: float
    max_disp: float
    sf: float
    sf_cross: float | None
    status: int
    n_test_nodes: int
    n_fail_nodes: int
    node_max_vm: int
    loc_max_vm: np.ndarray

    @property
    def status_text(self) -> str:
        return {STATUS_OK: "OK", STATUS_TEST: "TEST", STATUS_FAIL: "FAIL"}[self.status]


@dataclass
class FastenerResult:
    name: str
    kind: str
    count: int
    axial: float            # N per fastener, + = tension (pulling apart)
    shear: float            # N per fastener
    sf: float               # combined safety factor
    status: int
    area: float = 0.0       # m2 (area kinds)
    sigma_n: float = 0.0    # Pa (area kinds)
    tau: float = 0.0        # Pa (area kinds)
    note: str = ""

    @property
    def status_text(self) -> str:
        return {STATUS_OK: "OK", STATUS_TEST: "TEST", STATUS_FAIL: "FAIL"}[self.status]


@dataclass
class Results:
    load_case: str
    node_ids: np.ndarray
    coords: np.ndarray
    disp: np.ndarray                    # (n,3) m
    disp_mag: np.ndarray
    stress: np.ndarray                  # (n,6) Pa
    vm: np.ndarray
    s_principal: np.ndarray             # (n,3)
    sf: np.ndarray                      # nodal safety factor vs primary strength
    status: np.ndarray                  # nodal 0/1/2
    parts: list[PartResult] = field(default_factory=list)
    fasteners: list[FastenerResult] = field(default_factory=list)
    disconnected: list[str] = field(default_factory=list)   # parts that moved like free bodies (lost tie)
    reactions: dict[str, list[float]] = field(default_factory=dict)
    solve_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def max_disp(self) -> float:
        return float(np.nanmax(self.disp_mag))

    @property
    def worst_status(self) -> int:
        return max((p.status for p in self.parts), default=STATUS_OK)


def evaluate(model: Model, mesh: Mesh, frd: FrdResults, lib: MaterialLibrary,
             load_case: str = "") -> Results:
    if frd.displacement is None or frd.stress is None:
        raise RuntimeError("frd has no displacement or stress block")
    # align frd nodes to mesh nodes (frd may contain extra reference nodes)
    idx = np.searchsorted(frd.node_ids, mesh.node_ids)
    idx = np.minimum(idx, len(frd.node_ids) - 1)
    # nodes of unticked parts are not in the result: no displacement, no stress (NaN, drawn grey)
    missing = frd.node_ids[idx] != mesh.node_ids
    disp = frd.displacement[idx, :3]
    stress = frd.stress[idx, :6]
    stress = np.nan_to_num(stress)
    disp = np.nan_to_num(disp)
    disp[missing] = 0.0
    vm = von_mises(stress)
    sp = principal(stress)
    vm[missing] = np.nan
    sp[missing] = np.nan
    n = mesh.n_nodes
    sf = np.full(n, np.inf)
    status = np.zeros(n, dtype=np.int8)
    parts: list[PartResult] = []
    disp_mag = np.linalg.norm(disp, axis=1)

    disconnected: list[str] = []
    for ps in model.active_parts():
        if ps.part_tag not in mesh.part_elements:
            continue
        mat: Material = lib[ps.material]
        nodes = mesh.part_nodes(ps.part_tag)
        rows = mesh.index_of(nodes)
        # a part whose ties found no master nodes is held only by the soft ground springs and
        # moves by ~10 % of its size: that is a modelling problem, not a result
        size = float(np.linalg.norm(mesh.coords[rows].max(0) - mesh.coords[rows].min(0)))
        if size > 0 and float(disp_mag[rows].max()) > 0.03 * size:
            disconnected.append(ps.name or f"P{ps.part_tag}")
        pvm, ps1, ps3 = vm[rows], sp[rows, 0], sp[rows, 2]
        strength = mat.strength_primary
        if mat.failure == "ductile":
            demand = pvm
        else:
            demand = np.maximum(ps1, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            psf = np.where(demand > 0, strength / demand, np.inf)
        pstatus = np.zeros(len(rows), dtype=np.int8)
        pstatus[psf < ps.target_sf] = STATUS_FAIL
        sf_cross = None
        if mat.is_layered:
            tens = np.maximum(ps1, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                cross = np.where(tens > 0, mat.strength_cross_layer / tens, np.inf)
            sf_cross = float(np.min(cross)) if len(cross) else float("inf")
            # exceeds weak-direction strength but not strong -> needs test
            pstatus[(cross < ps.target_sf) & (pstatus == STATUS_OK)] = STATUS_TEST
        sf[rows] = np.minimum(sf[rows], psf)
        status[rows] = np.maximum(status[rows], pstatus)
        imax = int(np.argmax(pvm))
        pr = PartResult(
            part_tag=ps.part_tag, name=ps.name, material=ps.material, target_sf=ps.target_sf,
            max_vm=float(pvm.max()), max_s1=float(ps1.max()), min_s3=float(ps3.min()),
            max_disp=float(disp_mag[rows].max()), sf=float(psf.min()), sf_cross=sf_cross,
            status=int(pstatus.max()) if len(pstatus) else STATUS_OK,
            n_test_nodes=int(np.sum(pstatus == STATUS_TEST)), n_fail_nodes=int(np.sum(pstatus == STATUS_FAIL)),
            node_max_vm=int(nodes[imax]), loc_max_vm=mesh.coords[rows[imax]],
        )
        parts.append(pr)

    return Results(load_case=load_case, node_ids=mesh.node_ids, coords=mesh.coords,
                   disp=disp, disp_mag=disp_mag, stress=stress, vm=vm, s_principal=sp,
                   sf=sf, status=status, parts=parts, disconnected=disconnected)


def _combined_sf(axial: float, shear: float, allow_t: float, allow_s: float) -> float:
    """Interaction: (T/Ta)^2 + (S/Sa)^2 <= 1  ->  SF = 1 / sqrt(...). Compression is not a tension demand."""
    t = max(axial, 0.0) / allow_t if allow_t > 0 else 0.0
    s = abs(shear) / allow_s if allow_s > 0 else 0.0
    u = np.hypot(t, s)
    return float(1.0 / u) if u > 0 else float("inf")


def evaluate_fasteners(model: Model, mesh: Mesh, frd: FrdResults, res: Results, info: dict,
                       geom=None) -> list[FastenerResult]:
    out: list[FastenerResult] = []
    U = frd.displacement
    for f in model.fasteners:
        fi = info.get(f.name)
        if fi is None:
            continue
        test_note = "TEST" in (f.preset or "").upper() or "test" in (f.notes or "").lower()
        if fi["kind"] == "discrete":
            pairs = np.asarray(fi["pairs"], dtype=np.int64)
            ia = np.searchsorted(frd.node_ids, pairs[:, 0])
            ib = np.searchsorted(frd.node_ids, pairs[:, 1])
            du = np.nan_to_num(U[ib, :3] - U[ia, :3])              # (n,3) stretch of each pair (b - a)
            kvec = np.array([fi["k"][1], fi["k"][2], fi["k"][3]])
            F = (du * kvec).sum(axis=0)                            # total force transmitted
            axis = np.asarray(fi["axis"])
            n = fi["count"]
            # faces moving apart along the axis stretch the connector: positive = tension
            axial = float(np.dot(F, axis)) / n
            shear = float(np.linalg.norm(F - np.dot(F, axis) * axis)) / n
            sf = _combined_sf(axial, shear, f.allow_tension, f.allow_shear)
            status = STATUS_FAIL if sf < f.target_sf else (STATUS_TEST if test_note else STATUS_OK)
            out.append(FastenerResult(f.name, f.kind, n, axial, shear, sf, status,
                                      note=f.notes if test_note else ""))
        else:
            # integrate on the smaller face: that is the glued area
            Fa, area_a = interface_force(mesh, res, fi["face_a"])
            Fb, area_b = interface_force(mesh, res, fi["face_b"])
            if area_a <= 0 or area_b <= 0:
                continue
            face = fi["face_a"] if area_a <= area_b else fi["face_b"]
            Fv, area = (Fa, area_a) if area_a <= area_b else (Fb, area_b)
            fi = dict(fi, face_a=face)
            tris = mesh.face_tris[fi["face_a"]]
            c = mesh.index_of(tris[:, :3])
            p0, p1, p2 = mesh.coords[c[:, 0]], mesh.coords[c[:, 1]], mesh.coords[c[:, 2]]
            nvec = np.cross(p1 - p0, p2 - p0).sum(axis=0)
            nrm = nvec / (np.linalg.norm(nvec) or 1.0)
            if geom is not None:
                fa = geom.faces[fi["face_a"]]
                outward = fa.centroid - geom.part_by_tag[fa.part_tag].centroid
                if np.dot(nrm, outward) < 0:
                    nrm = -nrm
            fn = float(np.dot(Fv, nrm))
            ft = float(np.linalg.norm(Fv - fn * nrm))
            sn, st = fn / area, ft / area
            sf = _combined_sf(sn, st, f.allow_tension_stress, f.allow_shear_stress)
            status = STATUS_FAIL if sf < f.target_sf else (STATUS_TEST if test_note else STATUS_OK)
            out.append(FastenerResult(f.name, f.kind, 1, fn, ft, sf, status, area=area, sigma_n=sn, tau=st,
                                      note=f.notes if test_note else ""))
    return out


def interface_force(mesh: Mesh, res: Results, face_tag: int) -> tuple[np.ndarray, float]:
    """Resultant traction force (N) transmitted through a face, from nodal stresses,
    and the face area. Integrates sigma . n over the TRI6 surface (corner nodes,
    linear). Sign convention: force exerted on the owning part by the other side."""
    tris = mesh.face_tris.get(face_tag)
    if tris is None or len(tris) == 0:
        return np.zeros(3), 0.0
    c = mesh.index_of(tris[:, :3])
    p0, p1, p2 = mesh.coords[c[:, 0]], mesh.coords[c[:, 1]], mesh.coords[c[:, 2]]
    nvec = np.cross(p1 - p0, p2 - p0)
    area2 = np.linalg.norm(nvec, axis=1)
    normal = nvec / np.maximum(area2, 1e-30)[:, None]
    area = 0.5 * area2
    s = res.stress[c].mean(axis=1)           # (k,6) average over corners
    t = np.zeros((len(s), 3))
    t[:, 0] = s[:, 0] * normal[:, 0] + s[:, 3] * normal[:, 1] + s[:, 5] * normal[:, 2]
    t[:, 1] = s[:, 3] * normal[:, 0] + s[:, 1] * normal[:, 1] + s[:, 4] * normal[:, 2]
    t[:, 2] = s[:, 5] * normal[:, 0] + s[:, 4] * normal[:, 1] + s[:, 2] * normal[:, 2]
    F = (t * area[:, None]).sum(axis=0)
    return F, float(area.sum())
