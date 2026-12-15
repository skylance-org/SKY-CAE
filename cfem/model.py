"""The analysis model: everything the user defines on top of the geometry.
Serialises to JSON so a set-up can be saved and re-run.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from .units import G0


@dataclass
class PartSetup:
    part_tag: int
    material: str                        # library name
    name: str = ""
    target_sf: float = 1.5               # required safety factor
    mesh_size: float | None = None       # m, overrides global
    mesh_size_min: float | None = None   # m, per-part minimum size; such parts are meshed separately
    printed_direction: list[float] | None = None   # layer normal (unit vector), optional
    include: bool = True


CONSTRAINT_KINDS = ("fixed", "resting")


@dataclass
class Constraint:
    """Faces held by the outside world.
    kind = fixed   : displacement constraint, bilateral. The chosen global directions of every
                     node on the faces are held: the face can neither sink nor lift.
           resting : compression-only support. A rigid ground is generated under the faces and
                     joined to them by frictional contact, so the part can press on it, lift off
                     and rock, but not sink into it. The load case is then solved as type 2."""
    name: str
    face_tags: list[int]
    dofs: list[bool] = field(default_factory=lambda: [True, True, True])   # fix x, y, z (fixed only)
    kind: str = "fixed"                  # fixed | resting
    friction: float = 0.3                # Coulomb coefficient against the ground (resting only)

    @property
    def is_resting(self) -> bool:
        return self.kind == "resting"


def unit(v) -> np.ndarray | None:
    """Unit vector of v, or None when v is missing or zero."""
    if v is None:
        return None
    a = np.asarray(v, float)
    n = float(np.linalg.norm(a))
    return a / n if n > 0 else None


@dataclass
class PointMass:
    name: str
    mass: float                          # kg
    location: list[float]                # m, where the mass sits
    face_tags: list[int]                 # faces it is attached to
    direction: list[float] | None = None  # None: force = m * case acceleration; else m * |a| along this direction
    region: list[list[float]] | None = None  # optional box [[x0,y0,z0],[x1,y1,z1]] (m): only face nodes inside carry the mass

    def force(self, a: np.ndarray) -> np.ndarray:
        d = unit(self.direction)
        a = np.asarray(a, float)
        return self.mass * float(np.linalg.norm(a)) * d if d is not None else self.mass * a


@dataclass
class Interface:
    face_a: int
    face_b: int
    kind: str = "bonded"                 # bonded | contact | ignore
    gap: float = 0.0                     # measured gap (m), negative = interference
    overlap: float = 0.0                 # fraction of the smaller face within tolerance
    friction: float = 0.3
    name: str = ""

    @property
    def key(self) -> tuple[int, int]:
        return (min(self.face_a, self.face_b), max(self.face_a, self.face_b))


@dataclass
class Load:
    """A load applied to faces within one load case.
    kind = force    : `vector` is the total force in N, spread over the faces
           mass     : `mass` kg attached to the faces; force = mass * case acceleration
           pressure : `pressure` Pa normal to the faces (positive = pushing on the face)
           cfd      : the surface pressures of flow study `cfd_study`, mapped onto every exterior
                      element face of the active parts (no faces to pick), times `cfd_scale`
    `location` (m) is where the resultant acts for force/mass; default face centre.
    `direction` (optional unit vector) overrides the natural direction: for a mass the
    case acceleration, for a pressure the face normal (it then becomes a uniform
    traction, force = pressure x face area along the direction)."""
    name: str
    kind: str = "force"
    face_tags: list[int] = field(default_factory=list)
    vector: list[float] = field(default_factory=lambda: [0.0, 0.0, -100.0])
    mass: float = 1.0
    pressure: float = 1e5
    location: list[float] | None = None
    direction: list[float] | None = None
    cfd_study: str = ""                  # kind = cfd: name of the flow study whose surface pressures act
    cfd_scale: float = 1.0               # multiplier on those pressures (margin, or a different speed: q scales with V^2)

    @property
    def is_directional_pressure(self) -> bool:
        return self.kind == "pressure" and unit(self.direction) is not None

    @property
    def is_cfd(self) -> bool:
        return self.kind == "cfd"

    def force(self, a: np.ndarray, area: float = 0.0) -> np.ndarray | None:
        """Resultant force in N for force, mass and directional-pressure loads;
        None for a normal pressure (that one acts on the element faces directly)."""
        a = np.asarray(a, float)
        if self.kind == "force":
            return np.asarray(self.vector, float)
        d = unit(self.direction)
        if self.kind == "mass":
            return self.mass * float(np.linalg.norm(a)) * d if d is not None else self.mass * a
        if d is not None:
            return self.pressure * area * d
        return None


@dataclass
class Fastener:
    """A joint between face_a (on one part) and face_b (on another).
    Discrete kinds (screw, bolt, wood_screw, rivet, pin) are modelled as a stiff
    connector between the two faces, and the transmitted axial and shear force is
    compared with the allowables. Area kinds (glue, weld) tie the faces and compare
    the mean interface stresses with the allowable stresses."""
    name: str
    kind: str = "screw"                  # screw | bolt | wood_screw | rivet | pin | glue | weld
    preset: str = ""
    face_a: int = 0
    face_b: int = 0
    count: int = 1                       # identical fasteners represented by this one
    diameter: float = 4e-3               # m (discrete kinds)
    length: float | None = None          # m, auto = distance between the face centres
    E: float = 210e9                     # fastener material modulus
    allow_tension: float = 0.0           # N per fastener (discrete) ...
    allow_shear: float = 0.0             # N per fastener
    allow_tension_stress: float = 0.0    # Pa (glue/weld)
    allow_shear_stress: float = 0.0      # Pa (glue/weld)
    target_sf: float = 1.5
    notes: str = ""

    @property
    def is_area(self) -> bool:
        return self.kind in ("glue", "weld")


# Analysis types. The integer stays the stored value; these are the names shown to the user.
LEVEL_NAMES = {
    1: "Linear static, tied interfaces",
    2: "Nonlinear static, frictional contact",
}
LEVEL_SHORT = {1: "1 · linear, tied", 2: "2 · nonlinear, contact"}

LEVEL_EXPLANATION = (
    "1 · Linear static, tied interfaces\n"
    "Small-strain linear elasticity, solved once with a direct sparse solver. Every recognised interface, "
    "whether you marked it bonded or contact, is a tie constraint: the nodes of one face are bound to the "
    "opposite face by multi-point constraints, so joints can neither open nor slide and transmit tension, "
    "compression and shear alike. Always solvable, seconds to minutes, deterministic. It overestimates joint "
    "stiffness and cannot show separation. Use it for the first sweep of all load cases, for stresses inside "
    "the parts and for the load paths.\n\n"
    "2 · Nonlinear static, frictional contact\n"
    "The interfaces marked 'contact' become surface-to-surface penalty contact with Coulomb friction: a normal "
    "stiffness resists penetration (pressure-overclosure), a stick stiffness and the friction coefficient govern "
    "sliding. The load is applied in increments and each increment is iterated to equilibrium "
    "(Newton-Raphson), because which faces touch depends on the solution. Joints can open and slide and carry "
    "load only in compression; bonded interfaces stay tied. Minutes to hours, and convergence is not guaranteed "
    "(Solve > Contact settings). Use it for press fits, bayonets, parts held by friction, and for fastener "
    "forces when the clamped faces may gap."
)


def level_name(level: int) -> str:
    return LEVEL_NAMES.get(int(level), f"Level {level}")


@dataclass
class LoadCase:
    name: str
    g_direction: list[float] = field(default_factory=lambda: [0.0, 0.0, -1.0])
    g_amplitude: float = 1.0             # in multiples of g0
    add_1g_down: bool = True
    down_direction: list[float] = field(default_factory=lambda: [0.0, 0.0, -1.0])
    level: int = 1                       # 1 bonded-only, 2 with contact
    nlgeom: bool = False
    loads: list[Load] = field(default_factory=list)

    def g_vector(self) -> np.ndarray:
        return self.acceleration() / G0

    def acceleration(self) -> np.ndarray:
        """Total acceleration vector in m/s^2 (applied as body force)."""
        d = np.asarray(self.g_direction, float)
        n = np.linalg.norm(d)
        a = (d / n) * self.g_amplitude * G0 if n > 0 else np.zeros(3)
        if self.add_1g_down:
            dd = np.asarray(self.down_direction, float)
            nd = np.linalg.norm(dd)
            if nd > 0:
                a = a + dd / nd * G0
        return a


@dataclass
class ContactSettings:
    """Solver parameters for Level 2 contact. Exposed because contact
    convergence sometimes needs a hand."""
    type: str = "S2S"                    # S2S surface-to-surface | N2S node-to-surface
    k_factor: float = 10.0               # normal stiffness K = k_factor * E_min / element size
    stick_factor: float = 0.1            # friction stick slope = stick_factor * K (CalculiX manual: ~K/10)
    initial_increment: float = 0.1       # fraction of the load in the first increment
    min_increment: float = 1e-5
    max_increments: int = 200
    adjust: bool = True                  # snap slave nodes within the gap onto the master
    stabilize: bool = True               # soft springs to ground on parts held only by contact
    close_gaps: bool = True              # move bonded slave faces onto their masters before tying (cfem/gapclose.py)
    ground_springs: bool = False         # the same soft springs on every part. Off: they made a 2.2 M DOF
                                         # solve take 3 h instead of 3 min (conditioning); a part whose
                                         # ties found no master is still flagged from its displacement


@dataclass
class Model:
    step_path: str = ""
    contact: ContactSettings = field(default_factory=ContactSettings)
    parts: list[PartSetup] = field(default_factory=list)
    constraints: list[Constraint] = field(default_factory=list)
    point_masses: list[PointMass] = field(default_factory=list)
    interfaces: list[Interface] = field(default_factory=list)
    fasteners: list[Fastener] = field(default_factory=list)
    load_cases: list[LoadCase] = field(default_factory=list)
    mesh_size_max: float = 5e-3
    mesh_size_min: float = 0.2e-3
    curvature_nodes: int = 16
    free_gap: float = 0.3e-3             # gaps below this are interfaces
    threads: int = 0
    solver: str = "direct"               # direct (PaStiX, ~10 GB per million DOF) | iterative (small memory, slower)
    notes: str = ""
    cfd_studies: list[dict] = field(default_factory=list)   # flow studies (cfd.study.CFDStudy.to_dict), same project

    def cfd_study(self, name: str) -> dict | None:
        for s in self.cfd_studies:
            if s.get("name") == name:
                return s
        return None

    # --------------------------------------------------------------- lookups
    def part(self, tag: int) -> PartSetup | None:
        for p in self.parts:
            if p.part_tag == tag:
                return p
        return None

    def active_parts(self) -> list[PartSetup]:
        return [p for p in self.parts if p.include]

    def resting_constraints(self) -> list[Constraint]:
        return [c for c in self.constraints if c.is_resting and c.face_tags]

    def effective_level(self, lc: "LoadCase") -> int:
        """The analysis type a load case actually runs as: a resting support is contact,
        so any case is solved as type 2 (nonlinear static, frictional contact) once
        the model has one."""
        return 2 if self.resting_constraints() else int(lc.level)

    # ------------------------------------------------------------ serialise
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Model":
        m = cls()
        m.step_path = d.get("step_path", "")
        m.parts = [PartSetup(**p) for p in d.get("parts", [])]
        m.constraints = [Constraint(**c) for c in d.get("constraints", [])]
        m.point_masses = [PointMass(**p) for p in d.get("point_masses", [])]
        m.interfaces = [Interface(**i) for i in d.get("interfaces", [])]
        m.fasteners = [Fastener(**f) for f in d.get("fasteners", [])]
        m.load_cases = []
        for l in d.get("load_cases", []):
            l = dict(l)
            loads = [Load(**x) for x in l.pop("loads", [])]
            lc = LoadCase(**l)
            lc.loads = loads
            m.load_cases.append(lc)
        if "contact" in d:
            m.contact = ContactSettings(**d["contact"])
        for k in ("mesh_size_max", "mesh_size_min", "curvature_nodes", "free_gap", "threads", "solver", "notes",
                  "cfd_studies"):
            if k in d:
                setattr(m, k, d[k])
        return m

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Model":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
