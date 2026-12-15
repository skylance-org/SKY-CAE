"""Write a CalculiX .inp for one load case."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .fasteners import connector_stiffness, fastener_axis
from .materials import MaterialLibrary, Material
from .mesh import Mesh
from .model import Model, LoadCase, Interface, Fastener, Constraint

GROUND_MATERIAL = "MGND"


def _chunks(seq, n=12):
    seq = list(seq)
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _without_inactive_faces(mesh: Mesh, active: set[int]) -> Mesh:
    """Shallow copy of the mesh whose face surfaces, nodes and triangles are empty for
    faces of parts outside `active` (node and element arrays are shared)."""
    from dataclasses import replace
    inactive = [t for t in mesh.part_elements if t not in active]
    if not inactive:
        return mesh
    eids = np.concatenate([mesh.part_elements[t][0] for t in inactive]) if inactive else np.zeros(0, np.int64)
    eset = set(int(e) for e in eids)
    empty_s, empty_n, empty_t = np.zeros((0, 2), np.int64), np.zeros(0, np.int64), np.zeros((0, 6), np.int64)
    surfaces, nodes, tris = dict(mesh.face_surfaces), dict(mesh.face_nodes), dict(mesh.face_tris)
    for ftag, surf in mesh.face_surfaces.items():
        if len(surf) and int(surf[0, 0]) in eset:
            surfaces[ftag], nodes[ftag], tris[ftag] = empty_s, empty_n, empty_t
    return replace(mesh, face_surfaces=surfaces, face_nodes=nodes, face_tris=tris)


def grounded_parts(model: Model, face_part, links, kinds=("fixed", "resting")) -> set[int]:
    """Tags of the active parts that reach a constraint of one of `kinds` through
    `links`, pairs of part tags (one per bonded interface, fastener, ...). `face_part`
    maps a face tag to its part tag (-1 if unknown); the constrained faces seed the
    search. Shared by the writer (stabilising springs: only fixed constraints count,
    a part on a resting support is held by contact and still needs them) and the
    pre-solve free-body check (any constraint holds a part)."""
    adj: dict[int, set[int]] = {p.part_tag: set() for p in model.active_parts()}
    for a, b in links:
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    seeds = {face_part(f) for c in model.constraints if c.kind in kinds for f in c.face_tags}
    seen: set[int] = set()
    stack = [s for s in seeds if s in adj]
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        stack.extend(adj[p] - seen)
    return seen


TIE_TOL_PER_SIZE = 0.05     # search tolerance beyond the gap as a fraction of the element size (the free-gap
                            # rule, 2 x free gap, usually governs); 0.35 moved nodes by up to 1.6 mm on DH06
TIE_EXTRA_TOL: float | None = None   # experiments: fixed extra tolerance beyond the gap (m) instead of the rules
TIE_ADJUST = False          # experiments: write ADJUST=YES
GAP_CLOSED_TOL = 0.02e-3    # tie tolerance once the gaps are closed: only nodes that reached the master
BONDS_AS_EQUATIONS = True   # bonded interfaces as explicit *EQUATION (see _build_equations) instead of *TIE


class InpWriter:
    def __init__(self, model: Model, mesh: Mesh, library: MaterialLibrary):
        self.model = model
        # faces of unticked (or unmeshable) parts must not appear in surfaces, ties, couplings or
        # fasteners: their elements are not written, and CalculiX dies in the tie generation
        # ("dsort: 0 values") on a surface without elements. Blank them in a shallow copy.
        self.mesh = _without_inactive_faces(mesh, {p.part_tag for p in model.active_parts()})
        self.lib = library
        # list index -> (node ids, area weights, resultant location) of point masses and face loads
        # (by index, not by name: names are user-edited and may repeat)
        self.pm_dist: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.load_dist: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._fixed_nodes: set[int] = set()      # nodes held by a fixed constraint (filled by _node_sets)
        self._deck_coords: np.ndarray | None = None   # node coordinates with bonded gaps closed (_close_gaps)
        self._gaps_closed = False
        self.gap_stats: dict = {}
        self._use_equations = False
        self._ties_cache: list = []
        self._eq_lines: list[str] = []
        self.tie_stats: dict[int, tuple[int, int]] = {}   # bond index -> (tied slave nodes, slave nodes)
        self.warnings: list[str] = []
        self.fastener_info: dict[str, dict] = {}
        # flow study name -> {(element, ccx face no): Pa}, filled by the pipeline for loads of kind cfd
        self.cfd_pressures: dict[str, dict[tuple[int, int], float]] = {}
        self._next_node = mesh.max_node_id + 1000
        self._next_elem = mesh.max_element_id + 100000
        self._coupling_no = 0
        self._tied_pairs: set[tuple[int, int]] = set()
        self._fix_counts: dict[int, int] = {}        # constraint index -> nodes in its FIX set
        self._elem_row: dict[int, dict[int, int]] = {}   # part -> element id -> row in part_elements

    # ----------------------------------------------------------- resting
    def resting_constraints(self) -> list[tuple[int, Constraint]]:
        """(index, constraint) of the resting supports with at least one meshed face."""
        return [(i, c) for i, c in enumerate(self.model.constraints)
                if c.is_resting and any(len(self.mesh.face_surfaces.get(f, ())) for f in c.face_tags)]

    def contact_level(self, lc: LoadCase) -> int:
        """Type 2 whenever the case asks for it or a resting support makes it necessary."""
        return 2 if (lc.level >= 2 or self.resting_constraints()) else 1

    # ----------------------------------------------------------------- main
    def write(self, lc: LoadCase, path: str | Path) -> Path:
        path = Path(path)
        L: list[str] = []
        w = L.append
        w("** C-FEM generated CalculiX input")
        w(f"** load case: {lc.name}")
        w("** units: m, kg, s, N, Pa")
        self._close_gaps(lc)
        self._nodes(w)
        self._elements(w)
        self._node_sets(w)
        if self._use_equations:
            self._build_equations(self._ties_cache)
        self._surfaces(w, lc)
        self._materials(w)
        self._point_masses(w)
        self._loads_setup(w, lc)
        self._interfaces(w, lc)
        self._fasteners(w)
        if self._eq_lines:
            w("** bonded interfaces as equations (gaps closed, cfem/gapclose.py)")
            w("*EQUATION")
            L.extend(self._eq_lines)
        self._step(w, lc)
        path.write_text("\n".join(L) + "\n", encoding="ascii")
        return path

    # -------------------------------------------------------------- helpers
    def _new_node(self, w, xyz, nset: str) -> int:
        self._next_node += 1
        nid = self._next_node
        xyz = np.asarray(xyz, float)
        w(f"*NODE, NSET={nset}")
        w(f"{nid}, {xyz[0]:.9e}, {xyz[1]:.9e}, {xyz[2]:.9e}")
        return nid

    def _coupling(self, w, ref: int, faces, dofs="1, 3") -> int:
        """Distributing coupling of a reference node to one or more faces; returns how many
        faces actually had a mesh surface (a face of an unticked or unmeshable part has none).
        No longer used for point masses and loads (see _nodal_weights): CalculiX builds the
        coupling as one MPC per direction whose dependent term is the first surface node, so
        eliminating it couples every node of the surface to every other. On DH06 the bore
        surfaces (2500 element faces each) turned a 15 GB factorisation into a 57 GB one."""
        n = 0
        for ftag in faces:
            if len(self.mesh.face_surfaces.get(ftag, ())) == 0:
                continue
            self._coupling_no += 1
            n += 1
            w(f"*COUPLING, REF NODE={ref}, SURFACE=F{ftag}, CONSTRAINT NAME=CPL{self._coupling_no}")
            w("*DISTRIBUTING")
            w(dofs)
        return n

    def _nodal_weights(self, faces) -> tuple[np.ndarray, np.ndarray]:
        """Area weights of the mesh nodes of one or more faces: the consistent nodal areas of
        a TRI6 (each triangle's area on its three mid-edge nodes, the corners carrying
        nothing), which is what CalculiX integrates for a distributing coupling and what
        makes the nodal forces a uniform traction. Empty for faces of unticked or
        unmeshable parts; a face listed twice counts once."""
        active = {p.part_tag for p in self.model.active_parts()}
        ids, ws = [], []
        for ftag in dict.fromkeys(faces):
            tris = self.mesh.face_tris.get(ftag)
            if (tris is None or len(tris) == 0 or len(self.mesh.face_surfaces.get(ftag, ())) == 0
                    or self.mesh_face_part(ftag) not in active):
                continue
            p = self.mesh.coords[self.mesh.index_of(tris[:, :3])]
            area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
            wt = np.zeros(tris.shape, float)
            wt[:, 3:] = area[:, None] / 3.0
            ids.append(tris.ravel())
            ws.append(wt.ravel())
        if not ids:
            return np.zeros(0, np.int64), np.zeros(0)
        ids, ws = np.concatenate(ids), np.concatenate(ws)
        uniq, inv = np.unique(ids, return_inverse=True)
        w = np.zeros(len(uniq))
        np.add.at(w, inv, ws)
        keep = w > 0
        return uniq[keep], w[keep]

    def _free_weights(self, faces, what: str) -> tuple[np.ndarray, np.ndarray]:
        """_nodal_weights without the nodes held by a fixed constraint: CalculiX drops a
        *CLOAD on a fixed dof from the solution and from the reaction total, so a share
        placed there would reach neither the part nor the reported reaction."""
        nids, wts = self._nodal_weights(faces)
        if len(nids) == 0 or not self._fixed_nodes:
            return nids, wts
        free = ~np.isin(nids, np.fromiter(self._fixed_nodes, np.int64, len(self._fixed_nodes)))
        if free.all():
            return nids, wts
        if not free.any():
            self.warnings.append(f"{what} sits entirely on fixed nodes: its load goes straight into the "
                                 f"support and is missing from the reaction total")
            return nids, wts
        return nids[free], wts[free]

    def _face_centroid(self, ftag: int) -> np.ndarray:
        tris = self.mesh.face_tris.get(ftag)
        if tris is None or len(tris) == 0:
            return np.zeros(3)
        c = self.mesh.index_of(tris[:, :3])
        p = self.mesh.coords[c]
        area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        cen = p.mean(axis=1)
        return (cen * area[:, None]).sum(0) / max(area.sum(), 1e-30)

    def _faces_centroid(self, faces) -> np.ndarray:
        """Area-weighted centroid of the faces' mesh nodes, consistent with the nodal weights
        of distribute_force (so a load through it is a pure uniform traction)."""
        nids, w = self._nodal_weights(faces)
        if len(nids) and w.sum() > 0:
            return (w[:, None] * self.mesh.coords[self.mesh.index_of(nids)]).sum(0) / w.sum()
        cs = [self._face_centroid(f) for f in faces if len(self.mesh.face_tris.get(f, ())) > 0]
        return np.mean(cs, axis=0) if cs else np.zeros(3)

    def _face_area(self, ftag: int) -> float:
        tris = self.mesh.face_tris.get(ftag)
        if tris is None or len(tris) == 0:
            return 0.0
        c = self.mesh.index_of(tris[:, :3])
        p0, p1, p2 = self.mesh.coords[c[:, 0]], self.mesh.coords[c[:, 1]], self.mesh.coords[c[:, 2]]
        return float(0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1).sum())

    def _part_E(self, ptag: int) -> float:
        ps = self.model.part(ptag)
        try:
            return float(self.lib[ps.material].E) if ps else 0.0
        except Exception:
            return 0.0

    def _face_edge(self, ftag: int) -> float:
        """Mean corner-edge length of the face's triangles (m): the local element size."""
        tris = self.mesh.face_tris.get(ftag)
        if tris is None or len(tris) == 0:
            return 0.0
        p = self.mesh.coords[self.mesh.index_of(tris[:, :3])]
        return float(np.linalg.norm(p[:, [1, 2, 0]] - p, axis=2).mean())

    def mesh_face_part(self, ftag: int) -> int:
        surf = self.mesh.face_surfaces.get(ftag)
        if surf is None or len(surf) == 0:
            return -1
        for ptag, (eids, _) in self.mesh.part_elements.items():
            if np.isin(surf[0, 0], eids):
                return ptag
        return -1

    # ------------------------------------------------------------- sections
    def _nodes(self, w):
        m = self.mesh
        w("*NODE, NSET=NALL")
        xyz = self._deck_coords if getattr(self, "_deck_coords", None) is not None else m.coords
        for nid, (x, y, z) in zip(m.node_ids, xyz):
            w(f"{nid}, {x:.9e}, {y:.9e}, {z:.9e}")

    def _elements(self, w):
        m = self.mesh
        active = {p.part_tag for p in self.model.active_parts()}
        sets = []
        for ptag, (eids, conn) in m.part_elements.items():
            if ptag not in active:
                continue
            w(f"*ELEMENT, TYPE=C3D10, ELSET=P{ptag}")
            for e, c in zip(eids, conn):
                w(f"{e}, " + ", ".join(str(int(n)) for n in c))
            sets.append(f"P{ptag}")
        w("*ELSET, ELSET=EALL")
        for ch in _chunks(sets, 8):
            w(", ".join(ch))

    def _node_sets(self, w):
        """FIX{i}: the nodes of a fixed constraint's faces. A resting support's FIX set
        holds the nodes of its ground instead and is written with the ground."""
        m = self.mesh
        # nodes of bonded faces (either side of a tie) other than the constraint's own faces: a
        # fixed node that is also in a tie lets the tied part hand its load straight to the ground
        # through the tie equations, bypassing the part, and CalculiX leaves that share out of the
        # reaction totals (on DH06 a lug's fixed end faces shared their edge with its bonded face:
        # 29 % of the load vanished from the reactions). Such nodes are left out of the fixed set.
        tied = [f for itf in self.model.interfaces if itf.kind != "ignore" for f in (itf.face_a, itf.face_b)]
        tied += [x for fz in self.model.fasteners if fz.is_area for x in (fz.face_a, fz.face_b)]
        for i, c in enumerate(self.model.constraints):
            if c.is_resting:
                continue
            arrays = [m.face_nodes[f] for f in c.face_tags if len(m.face_nodes.get(f, ()))]
            nodes = np.unique(np.concatenate(arrays)) if arrays else np.zeros(0, int)
            own = set(c.face_tags)
            shared = [m.face_nodes[f] for f in dict.fromkeys(tied) if f not in own and len(m.face_nodes.get(f, ()))]
            if shared and len(nodes):
                keep = ~np.isin(nodes, np.concatenate(shared))
                if not keep.all():
                    self.warnings.append(f"constraint '{c.name}': {int((~keep).sum())} node(s) on the edge to a bonded "
                                         f"face left free so that no node is both fixed and tied")
                    nodes = nodes[keep]
            self._fix_counts[i] = len(nodes)
            if any(c.dofs):
                self._fixed_nodes.update(nodes.tolist())
            w(f"*NSET, NSET=FIX{i}")
            for ch in _chunks(nodes.tolist(), 12):
                w(", ".join(str(n) for n in ch))

    def _surfaces(self, w, lc: LoadCase):
        m = self.mesh
        needed = set()
        for itf in self.model.interfaces:
            if itf.kind != "ignore":
                needed.update((itf.face_a, itf.face_b))
        for f in self.model.fasteners:
            needed.update((f.face_a, f.face_b))
        for _, c in self.resting_constraints():
            needed.update(c.face_tags)
        active = {p.part_tag for p in self.model.active_parts()}
        for ftag in sorted(needed):
            surf = m.face_surfaces.get(ftag)
            if surf is None or len(surf) == 0 or self.mesh_face_part(ftag) not in active:
                continue
            w(f"*SURFACE, NAME=F{ftag}, TYPE=ELEMENT")
            for e, s in surf:
                w(f"{e}, S{s}")

    def _materials(self, w):
        used: dict[str, Material] = {}
        for p in self.model.active_parts():
            used[p.material] = self.lib[p.material]
        names = {}
        for i, (name, mat) in enumerate(used.items()):
            names[name] = f"M{i}"
            w(f"*MATERIAL, NAME=M{i}")
            w(f"** {name}")
            w("*ELASTIC")
            w(f"{mat.E:.6e}, {mat.nu:.4f}")
            w("*DENSITY")
            w(f"{mat.rho:.4f}")
        for p in self.model.active_parts():
            w(f"*SOLID SECTION, ELSET=P{p.part_tag}, MATERIAL={names[p.material]}")
        if self.resting_constraints():
            # the ground under resting supports: every node is fixed, so its stiffness never
            # enters the system; it only has to be a valid solid section without gravity
            w(f"*MATERIAL, NAME={GROUND_MATERIAL}")
            w("** rigid ground of the resting supports")
            w("*ELASTIC")
            w("2.100000e+11, 0.3000")
            w("*DENSITY")
            w("1.0000")

    def _point_masses(self, w):
        """Point masses: the inertial load m * a (exact for statics) is spread over the nodes
        of the attached faces as the statically equivalent nodal forces of a distributing
        coupling (distribute_force, written in the step); nothing is written here."""
        for i, pm in enumerate(self.model.point_masses):
            nids, wts = self._free_weights(pm.face_tags, f"point mass '{pm.name}'")
            region = getattr(pm, "region", None)
            if region and len(nids):
                # contents of a tube (a parachute, a payload) press on the wall where they sit, not
                # along the whole length of a long wall face
                lo, hi = np.asarray(region[0], float), np.asarray(region[1], float)
                x = self.mesh.coords[self.mesh.index_of(nids)]
                inside = np.all((x >= lo) & (x <= hi), axis=1)
                if inside.any():
                    nids, wts = nids[inside], wts[inside]
                else:
                    self.warnings.append(f"point mass '{pm.name}': no face node inside its region, spread over the whole faces")
            if len(nids) == 0:
                # no attached face is meshed (part unticked or unmeshable): the mass is skipped
                self.warnings.append(f"point mass '{pm.name}' skipped: "
                                     + ("no faces selected" if not pm.face_tags else "none of its faces is part of the mesh"))
                continue
            self.pm_dist[i] = (nids, wts, np.asarray(pm.location, float))

    def _loads_setup(self, w, lc: LoadCase):
        """Force, mass and directional-pressure loads become nodal forces on their faces with
        the resultant at the load's location (default: the faces' centroid), like the point
        masses; a normal pressure acts on the element faces directly."""
        for i, ld in enumerate(lc.loads):
            if ld.kind in ("force", "mass") or ld.is_directional_pressure:
                nids, wts = self._free_weights(ld.face_tags, f"load '{ld.name}'")
                if len(nids) == 0:
                    self.warnings.append(f"load '{ld.name}' skipped: "
                                         + ("no faces selected" if not ld.face_tags else "none of its faces is part of the mesh"))
                    continue
                loc = ld.location if ld.location else self._faces_centroid(ld.face_tags)
                self.load_dist[i] = (nids, wts, np.asarray(loc, float))
            elif ld.kind == "pressure" and not ld.face_tags:
                self.warnings.append(f"load '{ld.name}' skipped: no faces selected")
            elif ld.kind == "cfd" and not self.cfd_pressures.get(ld.cfd_study):
                self.warnings.append(f"load '{ld.name}' skipped: no mapped pressures of flow study '{ld.cfd_study}'")

    # ----------------------------------------------------------- interfaces
    def _tie(self, w, name: str, fa: int, fb: int, tol: float) -> bool:
        m = self.mesh
        key = (min(fa, fb), max(fa, fb))
        if key in self._tied_pairs:
            return False
        if len(m.face_surfaces.get(fa, ())) == 0 or len(m.face_surfaces.get(fb, ())) == 0:
            return False
        if self._use_equations:          # written as *EQUATION (_build_equations)
            self._tied_pairs.add(key)
            return True
        slave, master = self._tie_sides(fa, fb)
        if self._gaps_closed:
            # the slave nodes facing the master were moved onto it (cfem/gapclose.py): a tight
            # tolerance keeps the few nodes that could not be moved, or lie beside the master,
            # from being tied across an offset (every offset adds rotational stiffness to ground)
            tol = min(tol, GAP_CLOSED_TOL)
        # ADJUST=NO: keep slave nodes where they are. CalculiX would otherwise move
        # them onto the master surface, which folds small elements next to press fits
        # (the careful version of that move is done beforehand, see _close_gaps).
        w(f"*TIE, NAME={name}, POSITION TOLERANCE={tol:.6e}, ADJUST={'YES' if TIE_ADJUST else 'NO'}")
        w(f"F{slave}, F{master}")
        self._tied_pairs.add(key)
        return True

    def _tie_sides(self, fa: int, fb: int) -> tuple[int, int]:
        """(slave, master) of a tie. Ties chain through shared edge nodes (a node can be master in
        one tie and slave in another); with a global order the dependency graph between parts is
        acyclic, otherwise CalculiX's MPC cascade can loop forever ("zero coefficient on the
        dependent side") on assemblies with many ties. The order is (modulus, part tag): the
        softer part is the slave. A stiff part made dependent on a soft one routes its own
        load-carrying forces through the tie equations (on DH06 a tube tied as slave to a 50 MPa
        payload dummy lost 12 % of the support moment)."""
        pa, pb = self.mesh_face_part(fa), self.mesh_face_part(fb)
        if pa != pb:
            ka, kb = (self._part_E(pa), pa), (self._part_E(pb), pb)
            return (fa, fb) if ka < kb else (fb, fa)
        return (fa, fb) if self._face_area(fa) <= self._face_area(fb) else (fb, fa)

    def _bonded_ties(self, lc: LoadCase) -> list[tuple[int, int, int, float]]:
        """(interface index, slave face, master face, position tolerance) of every tie the deck
        will get, in the order _interfaces writes them."""
        m = self.mesh
        tol = max(self.model.free_gap * 2, 1e-5)
        level = self.contact_level(lc)
        active = {p.part_tag for p in self.model.active_parts()}
        out, seen = [], set()
        for i, itf in enumerate(self.model.interfaces):
            if itf.kind == "ignore" or (itf.kind == "contact" and level >= 2):
                continue
            fa, fb = itf.face_a, itf.face_b
            if len(m.face_surfaces.get(fa, ())) == 0 or len(m.face_surfaces.get(fb, ())) == 0:
                continue
            if self.mesh_face_part(fa) not in active or self.mesh_face_part(fb) not in active:
                continue
            key = (min(fa, fb), max(fa, fb))
            if key in seen:
                continue
            seen.add(key)
            # a coarse mesh facets curved faces: with 10 mm elements on a 20 mm radius the chord
            # sits 0.6 mm inside the surface (8 nodes per circle put it 7.6 % of the radius
            # inside), so the slave nodes of one face miss the other by up to a millimetre and
            # CalculiX skips them ("no tied MPC generated ... too far away"). The search
            # tolerance therefore grows with the element size of the pair.
            h = max(self._face_edge(fa), self._face_edge(fb))
            extra = TIE_EXTRA_TOL if TIE_EXTRA_TOL is not None else max(tol, TIE_TOL_PER_SIZE * h)
            slave, master = self._tie_sides(fa, fb)
            out.append((i, slave, master, abs(itf.gap) + extra))
        # glue / weld fasteners bond their two faces the same way (index -1 - fastener number)
        for k, f in enumerate(self.model.fasteners):
            if not f.is_area:
                continue
            fa, fb = f.face_a, f.face_b
            if len(m.face_surfaces.get(fa, ())) == 0 or len(m.face_surfaces.get(fb, ())) == 0:
                continue
            key = (min(fa, fb), max(fa, fb))
            if key in seen:
                continue
            seen.add(key)
            slave, master = self._tie_sides(fa, fb)
            out.append((-1 - k, slave, master, tol + 1e-3))
        return out

    def _build_equations(self, ties: list[tuple[int, int, int, float]]) -> None:
        """Bonded interfaces as explicit *EQUATION constraints, u_slave = sum N_i u_master_i per
        direction, N_i the quadratic shape functions of the master face at the slave node's
        projection. CalculiX's own *TIE generation was not rotation-consistent on curved
        quadratic faces: on the DH06 nose joint the same geometry lost 5-20 % of the moment
        through *TIE and 0.005 % through these equations. Each slave node is dependent once
        (the closest master wins); with the gaps closed only nodes that reached their master
        (within GAP_CLOSED_TOL) are tied, any other offset would add rotational stiffness to
        the ground."""
        from scipy.spatial import cKDTree
        from .gapclose import _project_tri6, tri6_shape
        m = self.mesh
        xyz = self._deck_coords if self._deck_coords is not None else m.coords
        fixed = self._fixed_nodes
        best: dict[int, tuple[float, list[int], np.ndarray, int]] = {}
        slave_count: dict[int, int] = {}
        for i, fs, fm, tol in ties:
            tol_eq = GAP_CLOSED_TOL if self._gaps_closed else tol
            sn = m.face_nodes.get(fs)
            tri = m.face_tris.get(fm)
            if sn is None or tri is None or len(sn) == 0 or len(tri) == 0:
                continue
            slave_count[i] = slave_count.get(i, 0) + len(sn)
            X6 = xyz[m.index_of(tri)]
            tree = cKDTree(X6[:, :3].mean(1))
            P = xyz[m.index_of(sn)]
            _, idx = tree.query(P, k=min(8, len(X6)))
            idx = idx.reshape(len(P), -1)
            for j in range(idx.shape[1]):
                Q, inside, u, v = _project_tri6(P, X6[idx[:, j]], return_uv=True)
                d = np.linalg.norm(Q - P, axis=1)
                ok = np.where(inside & (d <= tol_eq))[0]
                if len(ok) == 0:
                    continue
                N = tri6_shape(u[ok], v[ok])
                for kk, k in enumerate(ok):
                    s = int(sn[k])
                    if s in fixed:
                        continue
                    if s not in best or d[k] < best[s][0]:
                        best[s] = (float(d[k]), [int(x) for x in tri[idx[k, j]]], N[kk], i)
        lines = []
        tied_per: dict[int, int] = {}
        for s, (d, ms, N, i) in best.items():
            terms = [(s, 1.0)] + [(mn, -float(c)) for mn, c in zip(ms, N) if abs(c) > 1e-12 and mn != s]
            tied_per[i] = tied_per.get(i, 0) + 1
            for dof in (1, 2, 3):
                lines.append(str(len(terms)))
                flat = [f"{n},{dof},{c:.12e}" for n, c in terms]
                for a in range(0, len(flat), 4):
                    lines.append(",".join(flat[a:a + 4]))
        self._eq_lines = lines
        self.tie_stats = {i: (tied_per.get(i, 0), slave_count.get(i, 0)) for i in slave_count}
        for i, (n, tot) in self.tie_stats.items():
            if n == 0:
                name = (self.model.interfaces[i].name if i >= 0 else self.model.fasteners[-1 - i].name) or f"#{i}"
                self.warnings.append(f"bond '{name}': no node reached the other face, the interface is left free")

    def _close_gaps(self, lc: LoadCase, log=None) -> None:
        """Move the slave sides of the bonded interfaces onto their masters for this deck
        (cfem/gapclose.py), unless switched off in the contact settings."""
        self._deck_coords = None
        self._gaps_closed = False
        if not getattr(self.model.contact, "close_gaps", True) or TIE_ADJUST:
            return
        from .gapclose import close_gaps
        ties = self._bonded_ties(lc)
        if not ties:
            return
        pinned = set()
        for c in self.model.constraints:
            pinned.update(c.face_tags)
        msgs = []
        coords, stats = close_gaps(self.mesh, [(s, mf, t) for _, s, mf, t in ties], pinned,
                                   self.mesh_face_part, lambda t: (self._part_E(t), t), log=msgs.append)
        self._deck_coords = coords
        self._gaps_closed = True
        self.gap_stats = stats
        self.warnings.extend(msgs)
        self._ties_cache = ties
        self._use_equations = BONDS_AS_EQUATIONS      # built in write() once the fixed nodes are known

    def _interfaces(self, w, lc: LoadCase):
        m = self.mesh
        cs = self.model.contact
        tol = max(self.model.free_gap * 2, 1e-5)
        n_contact = 0
        self._contact_parts: set[int] = set()
        self._bond_pairs: list[tuple[int, int]] = []
        level = self.contact_level(lc)
        if level > lc.level:
            names = ", ".join(f"'{c.name}'" for _, c in self.resting_constraints())
            self.warnings.append(f"{lc.name}: solved as type 2 (nonlinear static, frictional contact) because "
                                 f"of the resting support(s) {names}; interfaces marked 'contact' are contact too")
        active = {p.part_tag for p in self.model.active_parts()}
        for i, itf in enumerate(self.model.interfaces):
            if itf.kind == "ignore":
                continue
            fa, fb = itf.face_a, itf.face_b
            if len(m.face_surfaces.get(fa, ())) == 0 or len(m.face_surfaces.get(fb, ())) == 0:
                continue
            pa, pb = self.mesh_face_part(fa), self.mesh_face_part(fb)
            if pa not in active or pb not in active:     # an unticked part has mesh faces but no elements in the deck
                continue
            if itf.kind == "contact" and level >= 2:
                slave, master = (fa, fb) if self._face_area(fa) <= self._face_area(fb) else (fb, fa)
                n_contact += 1
                self._contact_parts.update((pa, pb))
                K = self._contact_stiffness(itf)
                w(f"*SURFACE INTERACTION, NAME=SI{i}")
                w("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR")
                w(f"{K:.6e}")
                if itf.friction > 0:
                    w("*FRICTION")
                    w(f"{itf.friction:.4f}, {K * cs.stick_factor:.6e}")
                ctype = "NODE TO SURFACE" if cs.type.upper() == "N2S" else "SURFACE TO SURFACE"
                adj = f", ADJUST={abs(itf.gap) + tol:.6e}" if cs.adjust else ""
                w(f"*CONTACT PAIR, INTERACTION=SI{i}, TYPE={ctype}{adj}")
                w(f"F{slave}, F{master}")
            else:
                # a coarse mesh facets curved faces: with 10 mm elements on a 20 mm radius the
                # chord sits 0.6 mm inside the surface, and the slave nodes of one face then miss
                # the other by up to a millimetre; CalculiX skips such nodes ("no tied MPC
                # generated ... too far away"), which on DH06 left both lug interfaces untied.
                # The tolerance therefore grows with the element size of the pair.
                # (8 nodes per circle put the chord 7.6 % of the radius inside the surface: 0.9 mm
                # on a 12 mm bore meshed with 10 mm elements, so a third of the element size)
                h = max(self._face_edge(fa), self._face_edge(fb))
                extra = TIE_EXTRA_TOL if TIE_EXTRA_TOL is not None else max(tol, TIE_TOL_PER_SIZE * h)
                if self._tie(w, f"T{i}", fa, fb, abs(itf.gap) + extra):
                    self._bond_pairs.append((pa, pb))
        n_contact += self._resting_supports(w, tol)
        self._n_contact = n_contact
        if cs.ground_springs or (n_contact and cs.stabilize):
            self._stabilize(w, lc, everything=cs.ground_springs)

    # ----------------------------------------------------- resting supports
    def _tet_rows(self, ptag: int) -> dict[int, int]:
        rows = self._elem_row.get(ptag)
        if rows is None:
            rows = {int(e): r for r, e in enumerate(self.mesh.part_elements[ptag][0])}
            self._elem_row[ptag] = rows
        return rows

    def _face_outward(self, ftag: int) -> tuple[np.ndarray, np.ndarray]:
        """The face's TRI6 triangles reordered so that their right-hand normal points
        out of the part (the tet behind each triangle has its fourth node inside the
        part, which fixes the orientation without any centroid heuristics), and the
        (k,3) outward unit normals."""
        m = self.mesh
        tris = m.face_tris[ftag].copy()
        surf = m.face_surfaces[ftag]
        ptag = self.mesh_face_part(ftag)
        eids, conn = m.part_elements[ptag]
        rows = self._tet_rows(ptag)
        c = m.index_of(tris[:, :3])
        p0, p1, p2 = m.coords[c[:, 0]], m.coords[c[:, 1]], m.coords[c[:, 2]]
        n = np.cross(p1 - p0, p2 - p0)
        for k, (eid, _) in enumerate(surf):
            tet = conn[rows[int(eid)]][:4]
            opp = [v for v in tet if v not in tris[k, :3]]
            inside = m.coords[m.index_of(opp[0])] if opp else p0[k] + n[k]
            if np.dot(n[k], inside - p0[k]) > 0:            # normal points into the part: flip
                n[k] = -n[k]
                tris[k] = tris[k, [0, 2, 1, 5, 4, 3]]
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
        return tris, n

    def _resting_supports(self, w, tol: float) -> int:
        """A rigid ground under every face of a resting support: the face's own
        triangles extruded outward into one layer of C3D15 wedges whose nodes are
        all fixed (set FIX{i}, so *NODE PRINT reports the contact force on the ground
        as the support reaction), and a frictional contact pair between the face
        (slave) and the ground's coincident face (master). Returns the pairs written."""
        m = self.mesh
        cs = self.model.contact
        n_pairs = 0
        for i, c in self.resting_constraints():
            ptags = {self.mesh_face_part(f) for f in c.face_tags if len(m.face_surfaces.get(f, ()))}
            self._contact_parts.update(ptags)
            E = max((self.lib[self.model.part(pt).material].E for pt in ptags if self.model.part(pt)), default=1e9)
            K = cs.k_factor * E / 1e-3
            w(f"** resting support '{c.name}': rigid ground under faces {c.face_tags}, mu={c.friction:.3f}")
            w(f"*SURFACE INTERACTION, NAME=SR{i}")
            w("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR")
            w(f"{K:.6e}")
            if c.friction > 0:
                w("*FRICTION")
                w(f"{c.friction:.4f}, {K * cs.stick_factor:.6e}")
            fix_nodes: list[int] = []
            for f in c.face_tags:
                if len(m.face_surfaces.get(f, ())) == 0:
                    continue
                tris, normals = self._face_outward(f)
                node_ids = np.unique(tris)
                rows = m.index_of(node_ids)
                xyz = m.coords[rows]
                # per-node outward direction: area-weighted mean of the adjacent triangle normals
                # (constant on a flat face; a curved face gets a conformal mould)
                c3 = m.index_of(tris[:, :3])
                area2 = np.linalg.norm(np.cross(m.coords[c3[:, 1]] - m.coords[c3[:, 0]],
                                                m.coords[c3[:, 2]] - m.coords[c3[:, 0]]), axis=1)
                acc = np.zeros((len(node_ids), 3))
                pos = {int(n): k for k, n in enumerate(node_ids)}
                for k, t in enumerate(tris):
                    for n in t:
                        acc[pos[int(n)]] += normals[k] * area2[k]
                d = acc / np.maximum(np.linalg.norm(acc, axis=1), 1e-30)[:, None]
                # layer thickness: the mean triangle edge, i.e. one element size (well-shaped wedges)
                p = m.coords[c3]
                t = float(np.mean(np.linalg.norm(p[:, [1, 2, 0]] - p, axis=2)))
                corner_ids = np.unique(tris[:, :3])
                bottom, top, mid = {}, {}, {}
                w(f"*NODE, NSET=GN{i}_{f}")
                for k, nid in enumerate(node_ids):
                    for store, frac in ((bottom, 0.0), (top, 1.0)):
                        self._next_node += 1
                        q = xyz[k] + d[k] * t * frac
                        w(f"{self._next_node}, {q[0]:.9e}, {q[1]:.9e}, {q[2]:.9e}")
                        store[int(nid)] = self._next_node
                for nid in corner_ids:
                    k = pos[int(nid)]
                    self._next_node += 1
                    q = xyz[k] + d[k] * t * 0.5
                    w(f"{self._next_node}, {q[0]:.9e}, {q[1]:.9e}, {q[2]:.9e}")
                    mid[int(nid)] = self._next_node
                fix_nodes += sorted(bottom.values()) + sorted(top.values()) + sorted(mid.values())
                # C3D15: 1-2-3 bottom corners, 4-5-6 top, 7-9 bottom mid-edges (1-2, 2-3, 3-1),
                # 10-12 top mid-edges, 13-15 vertical mid-edges; face S1 = 1-2-3 touches the part
                w(f"*ELEMENT, TYPE=C3D15, ELSET=GND{i}_{f}")
                ground_eids = []
                for tri in tris:
                    a, b, cc, ab, bc, ca = (int(v) for v in tri)
                    self._next_elem += 1
                    ground_eids.append(self._next_elem)
                    w(f"{self._next_elem}, {bottom[a]}, {bottom[b]}, {bottom[cc]}, {top[a]}, {top[b]}, {top[cc]}, "
                      f"{bottom[ab]}, {bottom[bc]}, {bottom[ca]}, {top[ab]}, {top[bc]}, {top[ca]}, "
                      f"{mid[a]}, {mid[b]}, {mid[cc]}")
                w(f"*SOLID SECTION, ELSET=GND{i}_{f}, MATERIAL={GROUND_MATERIAL}")
                w(f"*SURFACE, NAME=G{f}, TYPE=ELEMENT")
                for e in ground_eids:
                    w(f"{e}, S1")
                ctype = "NODE TO SURFACE" if cs.type.upper() == "N2S" else "SURFACE TO SURFACE"
                adj = f", ADJUST={tol:.6e}" if cs.adjust else ""
                w(f"*CONTACT PAIR, INTERACTION=SR{i}, TYPE={ctype}{adj}")
                w(f"F{f}, G{f}")
                n_pairs += 1
            self._fix_counts[i] = len(fix_nodes)
            w(f"*NSET, NSET=FIX{i}")
            for ch in _chunks(fix_nodes, 12):
                w(", ".join(str(n) for n in ch))
        return n_pairs

    def _contact_stiffness(self, itf: Interface) -> float:
        """Linear pressure-overclosure stiffness K = k_factor * E_min per mm,
        i.e. the FreeCAD / CalculiX rule of thumb of 5..50 x E (N/mm^3 with E in MPa)."""
        Es = []
        for pt in (self.mesh_face_part(itf.face_a), self.mesh_face_part(itf.face_b)):
            ps = self.model.part(pt)
            if ps:
                Es.append(self.lib[ps.material].E)
        E = min(Es) if Es else 1e9
        return self.model.contact.k_factor * E / 1e-3

    # ------------------------------------------------------------ fasteners
    def _fasteners(self, w):
        """Discrete fasteners: every node of the smaller face is joined to its
        nearest node on the other face by SPRING2 elements (one per global dof);
        the connector stiffness is shared over the pairs. The pairs spread over the
        face footprint, which also restrains rotation. The transmitted force is the
        sum of the spring forces, recovered from the nodal displacements.
        Glue / weld: a tie between the faces."""
        from scipy.spatial import cKDTree
        tol = max(self.model.free_gap * 2, 1e-5)
        m = self.mesh
        for i, f in enumerate(self.model.fasteners):
            if len(m.face_surfaces.get(f.face_a, ())) == 0 or len(m.face_surfaces.get(f.face_b, ())) == 0:
                continue
            if f.is_area:
                self._tie(w, f"FT{i}", f.face_a, f.face_b, tol + 1e-3)
                self.fastener_info[f.name] = dict(kind="area", face_a=f.face_a, face_b=f.face_b)
                continue
            ca, cb = self._face_centroid(f.face_a), self._face_centroid(f.face_b)
            axis, dist = fastener_axis(ca, cb)
            L = f.length if f.length else max(dist, f.diameter)
            k_ax, k_sh, _ = connector_stiffness(f.E, f.diameter, L, max(1, f.count))
            small, big = (f.face_a, f.face_b) if self._face_area(f.face_a) <= self._face_area(f.face_b) else (f.face_b, f.face_a)
            na_ids = m.face_nodes[small]
            nb_ids = m.face_nodes[big]
            tree = cKDTree(m.coords[m.index_of(nb_ids)])
            _, j = tree.query(m.coords[m.index_of(na_ids)], k=1)
            pairs = sorted({(int(a), int(nb_ids[jj])) for a, jj in zip(na_ids, j)})
            n = len(pairs)
            ax_dof = int(np.argmax(np.abs(axis))) + 1
            k = {dof: (k_ax if dof == ax_dof else k_sh) / n for dof in (1, 2, 3)}
            for dof in (1, 2, 3):
                w(f"*ELEMENT, TYPE=SPRING2, ELSET=FS{i}_{dof}")
                for a, b in pairs:
                    self._next_elem += 1
                    w(f"{self._next_elem}, {a}, {b}")
                w(f"*SPRING, ELSET=FS{i}_{dof}")
                w(f"{dof}, {dof}")
                w(f"{k[dof]:.6e}")
            # axis points from face a to face b: tension = faces moving apart
            if small != f.face_a:
                axis = -axis
            self.fastener_info[f.name] = dict(kind="discrete", pairs=pairs, k=k, axis=axis.tolist(),
                                              axis_dof=ax_dof, length=L, count=max(1, f.count))

    # ---------------------------------------------------------- stabilising
    def _part_volume(self, ptag: int) -> float:
        eids, conn = self.mesh.part_elements[ptag]
        c = self.mesh.index_of(conn[:, :4])
        p = self.mesh.coords[c]
        v = np.abs(np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])) / 6
        return float(v.sum())

    def _grounded_parts(self) -> set[int]:
        """Parts reaching a constraint through bonded interfaces or fasteners.
        Contact does not count here: a part held by contact only still needs
        stabilising springs. Valid after _interfaces() has collected the ties."""
        links = list(self._bond_pairs)
        for f in self.model.fasteners:
            links.append((self.mesh_face_part(f.face_a), self.mesh_face_part(f.face_b)))
        return grounded_parts(self.model, self.mesh_face_part, links, kinds=("fixed",))

    def _stabilize(self, w, lc: LoadCase, everything: bool = False):
        """Soft SPRING1 elements to ground on every part that is held by contact
        only (or on every part when `everything`), so it has no rigid-body mode.
        Stiffness is chosen so the springs would carry the part's inertial load
        only at a displacement of 10 % of the part size, i.e. they are negligible
        once contact or ties carry the load, and a part that lost its connection
        moves by about 10 % of its size, which the post-processor flags."""
        grounded = self._grounded_parts()
        a = float(np.linalg.norm(lc.acceleration())) or 9.81
        k = 0
        for ps in self.model.active_parts():
            pt = ps.part_tag
            if not everything and (pt in grounded or pt not in self._contact_parts):
                continue
            if pt not in self.mesh.part_elements:
                continue
            nodes = self.mesh.part_nodes(pt)
            rows = self.mesh.index_of(nodes)
            size = float(np.linalg.norm(self.mesh.coords[rows].max(0) - self.mesh.coords[rows].min(0)))
            mass = self._part_volume(pt) * self.lib[ps.material].rho
            xyz = self.mesh.coords[rows]
            picks = set()
            for d in ([1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]):
                proj = xyz @ np.asarray(d, float)
                picks.add(int(nodes[np.argmax(proj)]))
                picks.add(int(nodes[np.argmin(proj)]))
            picks = sorted(picks)
            # contact-held parts: carry the inertial load at 10 % of the part size (stabilises chatter);
            # all other parts: at 10x the part size, i.e. 1000x softer, invisible in the results
            # (verified: < 0.01 % on the cantilever benchmark) yet enough to remove rigid-body modes
            reach = 0.1 * size if (pt in self._contact_parts and pt not in grounded) else 10.0 * size
            k_node = mass * a / reach / len(picks)
            w(f"** stabilising springs for part P{pt}: {len(picks)} nodes, k={k_node:.3e} N/m each")
            for dof in (1, 2, 3):
                w(f"*ELEMENT, TYPE=SPRING1, ELSET=STAB{pt}_{dof}")
                for n in picks:
                    self._next_elem += 1
                    w(f"{self._next_elem}, {n}")
                w(f"*SPRING, ELSET=STAB{pt}_{dof}")
                w(f"{dof}")
                w(f"{k_node:.6e}")
            k += 1
        self._n_stabilized = k

    # ----------------------------------------------------------------- step
    def _step(self, w, lc: LoadCase):
        a = lc.acceleration()
        amag = float(np.linalg.norm(a))
        adir = a / amag if amag > 0 else np.array([0.0, 0.0, -1.0])
        cs = self.model.contact
        nl = getattr(self, "_n_contact", 0) > 0 or lc.nlgeom
        w("*STEP" + (", NLGEOM" if lc.nlgeom else "") + (f", INC={cs.max_increments}" if nl else ""))
        # direct (PaStiX): fastest, but stores the full LU factor ("Matrix type: General", ~40 GB per
        # million equations on this kind of assembly); spooles: symmetric storage, about half the
        # memory, slower; iterative: small memory, needs a symmetric system (not with frictional contact)
        choice = getattr(self.model, "solver", "direct")
        if choice == "iterative" and getattr(self, "_n_contact", 0) == 0:
            solver = "ITERATIVE CHOLESKY"
        elif choice == "spooles":
            solver = "SPOOLES"
        else:
            solver = "PASTIX"
        if nl:
            w(f"*STATIC, SOLVER={solver}")
            w(f"{cs.initial_increment}, 1.0, {cs.min_increment:g}, 0.5")
        else:
            w(f"*STATIC, SOLVER={solver}")
        for i, c in enumerate(self.model.constraints):
            if not self._fix_counts.get(i):
                continue
            w("*BOUNDARY")
            if c.is_resting:                     # the ground is rigid: every node held in all directions
                w(f"FIX{i}, 1, 3, 0.0")
                continue
            for d, fixed in enumerate(c.dofs):
                if fixed:
                    w(f"FIX{i}, {d+1}, {d+1}, 0.0")
        # gravity + pressures
        dl = []
        if amag > 0:
            dl.append(f"EALL, GRAV, {amag:.6e}, {adir[0]:.6f}, {adir[1]:.6f}, {adir[2]:.6f}")
        for ld in lc.loads:
            if ld.kind == "pressure" and not ld.is_directional_pressure:
                for ftag in ld.face_tags:
                    for e, s in self.mesh.face_surfaces.get(ftag, ()):
                        dl.append(f"{e}, P{s}, {ld.pressure:.6e}")
            elif ld.kind == "cfd":
                # one line per element face; the scale was applied by the mapping
                for (e, s), p in self.cfd_pressures.get(ld.cfd_study, {}).items():
                    if p != 0.0:
                        dl.append(f"{e}, P{s}, {p:.6e}")
        if dl:
            w("*DLOAD")
            for line in dl:
                w(line)
        # concentrated loads: point masses and force/mass loads as nodal forces, summed per
        # node and direction so that a node under two masses gets a single *CLOAD line
        cl: dict[tuple[int, int], float] = {}

        def add(nids, wts, ref, F):
            f = distribute_force(self.mesh.coords[self.mesh.index_of(nids)], wts, ref, F)
            for nid, fi in zip(nids.tolist(), f):
                for d in range(3):
                    if fi[d] != 0.0:
                        cl[(nid, d + 1)] = cl.get((nid, d + 1), 0.0) + float(fi[d])

        for i, pm in enumerate(self.model.point_masses):
            if i in self.pm_dist:
                nids, wts, ref = self.pm_dist[i]
                add(nids, wts, ref, pm.force(a))
        for i, ld in enumerate(lc.loads):
            if i not in self.load_dist:
                continue
            area = sum(self._face_area(f) for f in dict.fromkeys(ld.face_tags))
            F = ld.force(a, area)
            if F is not None:
                nids, wts, ref = self.load_dist[i]
                add(nids, wts, ref, F)
        if cl:
            w("*CLOAD")
            for (nid, dof), val in cl.items():
                w(f"{nid}, {dof}, {val:.6e}")
        w("*NODE FILE")
        w("U, RF")
        w("*EL FILE")
        w("S")
        if getattr(self, "_n_contact", 0) > 0:
            w("*CONTACT FILE")
            w("CDIS, CSTR")
        # reaction totals per constraint; for a resting support FIX{i} is its ground, whose
        # nodes carry nothing but the contact force, so the total is the support reaction
        for i, c in enumerate(self.model.constraints):
            if not self._fix_counts.get(i):
                continue
            w(f"*NODE PRINT, NSET=FIX{i}, TOTALS=ONLY")
            w("RF")
        w("*END STEP")


def distribute_force(xyz: np.ndarray, weights: np.ndarray, ref, F) -> np.ndarray:
    """Nodal forces f_i = w_i (a + c x r_i), r_i = x_i - ref, with a and c chosen so that the
    forces sum to F and have no moment about `ref`: the force distribution of a distributing
    coupling (Abaqus; CalculiX DCOUP3D) written out as plain loads, so no multi-point
    constraint is needed. The least-squares solve covers degenerate patches (one node,
    collinear nodes), where only the resultant force can be matched."""
    x = np.asarray(xyz, float).reshape(-1, 3)
    w = np.asarray(weights, float)
    F = np.asarray(F, float)
    r = x - np.asarray(ref, float)
    W = float(w.sum())
    s = (w[:, None] * r).sum(axis=0)
    rr = np.einsum("i,ij,ik->jk", w, r, r)
    J = np.trace(rr) * np.eye(3) - rr

    def skew(v):
        return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])

    if W <= 0.0:
        raise ValueError("distribute_force: the node weights must have a positive sum")
    # a = (F + s x c) / W makes the resultant exact for any patch; the moment equation then
    # reduces to the inertia about the weighted centroid, singular only for collinear nodes,
    # where the least squares matches what moment it can and the resultant stays exact
    Jc = J + skew(s) @ skew(s) / W
    c = np.linalg.lstsq(Jc, -np.cross(s, F) / W, rcond=None)[0]
    a = (F + np.cross(s, c)) / W
    return w[:, None] * (a + np.cross(c, r))
