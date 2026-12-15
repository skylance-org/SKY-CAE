"""A CFD study: the flow case the user defines, plus the numbers derived from it
(Reynolds number, regime, wall cell size, expected y+). Serialises to a dict so
it can live inside the project file next to the structural model."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np

from .atmosphere import isa, Air

AXES = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0), "+Z": (0, 0, 1), "-Z": (0, 0, -1)}
FIRST_NODE = 1.2       # wall distance of the first interior node in wall-cell edge lengths (SU2 is vertex-centred;
                       # measured y+ on the flat plate: 1.2 to 1.3 edge lengths, the wall tets are stretched by growth)

# fidelity presets: wall cell size as a fraction of the reference length, far-field
# size, wake size (the larger of wake_factor x wall cell and wake_fraction x length: the wake
# box must not follow the wall cells down to sub-millimetre at high speed), iteration budget
PRESETS = {
    "coarse": dict(wall_fraction=1 / 50, far_fraction=1.0, wake_factor=4.0, wake_fraction=1 / 25, iterations=800),
    "medium": dict(wall_fraction=1 / 100, far_fraction=0.7, wake_factor=3.0, wake_fraction=1 / 40, iterations=1500),
    "fine": dict(wall_fraction=1 / 200, far_fraction=0.5, wake_factor=2.5, wake_fraction=1 / 60, iterations=2500),
}

REGIMES = {
    "incompressible": (0.0, 0.3),
    "subsonic": (0.3, 0.7),
    "transonic": (0.7, 1.3),
    "supersonic": (1.3, 3.0),
}


def regime_of(mach: float) -> str:
    for name, (lo, hi) in REGIMES.items():
        if mach < hi:
            return name
    return "hypersonic"


@dataclass
class Conditions:
    """Free stream. `speed` is used below Mach 0.3 (the incompressible template);
    above, the Mach number is the input and the speed follows from the altitude."""
    speed: float = 50.0            # m/s
    mach: float = 0.0              # 0 = use speed
    altitude: float = 0.0          # m, ISA
    dT: float = 0.0                # K, temperature offset from ISA
    aoa: float = 0.0               # deg, nose up about the lateral axis
    sideslip: float = 0.0          # deg, nose left about the up axis
    flow_axis: str = "+X"          # body axis the undisturbed flow travels along
    up_axis: str = "+Z"            # body axis that defines lift

    def air(self) -> Air:
        return isa(self.altitude, self.dT)

    def velocity(self) -> float:
        return self.mach * self.air().a if self.mach > 0 else self.speed

    def mach_number(self) -> float:
        return self.mach if self.mach > 0 else self.speed / self.air().a

    def frame(self) -> np.ndarray:
        """Rotation matrix R (3x3): x_flow = R @ x_body. Flow frame: x along the flow
        axis, z along the up axis, y = z cross x (to the right looking downstream)."""
        ex = np.asarray(AXES[self.flow_axis], float)
        ez = np.asarray(AXES[self.up_axis], float)
        if abs(np.dot(ex, ez)) > 0.5:
            raise ValueError("flow axis and up axis must be different")
        ey = np.cross(ez, ex)
        return np.vstack([ex, ey, ez])

    def flow_direction_flow_frame(self) -> np.ndarray:
        """Unit velocity direction in the flow frame (SU2's AoA / sideslip convention)."""
        a, b = math.radians(self.aoa), math.radians(self.sideslip)
        return np.array([math.cos(a) * math.cos(b), math.sin(b), math.sin(a) * math.cos(b)])

    def flow_direction_body(self) -> np.ndarray:
        return self.frame().T @ self.flow_direction_flow_frame()


@dataclass
class Domain:
    upstream: float = 10.0        # multiples of the reference length
    downstream: float = 20.0
    lateral: float = 10.0
    symmetry: str = "auto"        # auto | none | x | y | z  (body axis normal to the plane)


@dataclass
class Numerics:
    turbulence: str = "SST"       # SST | SA | none (Euler)
    wall_functions: bool = True   # False: the boundary layer is resolved with prism layers (y+ about 1 to 3)
    iterations: int = 0           # 0 = preset
    cfl: float = 0.0              # 0 = template default
    cfl_adapt: bool = True        # let SU2 raise and lower the CFL with the residual
    first_order_iters: int = 0    # 0 = template default
    yplus: float = 2.0            # resolved wall: y+ of the first node off the wall (first prism height)
    bl_growth: float = 1.3        # resolved wall: height ratio between prism layers
    bl_layers: int = 0            # resolved wall: number of prism layers, 0 = enough for 1.5 boundary-layer thicknesses
    su2_options: dict = field(default_factory=dict)   # SU2 config overrides, e.g. {"MUSCL_FLOW": "NO"} (power users)

    @property
    def resolved_wall(self) -> bool:
        return self.turbulence != "none" and not self.wall_functions


@dataclass
class CFDStudy:
    name: str = "flow 1"
    body_step: str = ""           # closed outer skin, mm
    conditions: Conditions = field(default_factory=Conditions)
    domain: Domain = field(default_factory=Domain)
    numerics: Numerics = field(default_factory=Numerics)
    fidelity: str = "medium"
    wall_size: float = 0.0        # m, 0 = from preset and y+ band
    edge_refine: int = 1          # curved edges (leading edges, nose tips): the smallest surface cell is the wall
                                  # size / (2 x this). 1 = as before (half the wall size), 2 or 4 = finer edges
    refine_boxes: list = field(default_factory=list)   # [{"lo": [x, y, z], "hi": [x, y, z], "size": s}], m, body
                                  # frame: air cells of size s inside (vortex paths, base wake); the surface mesh stays
    refine_faces: list = field(default_factory=list)   # painted faces: [{"point": [x, y, z], "factor": n}], a point
                                  # on the face (m, body frame); its surface cells are the wall size / n (n = 2, 3, ...)
    ref_area: float = 0.0      # m^2, 0 = projected frontal area
    moment_ref: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])   # m, body frame
    threads: int = 0              # 0 = physical cores
    notes: str = ""
    result_dir: str = ""          # folder of the last run (surface_body.vtp, summary.json)

    @classmethod
    def new(cls, name: str = "flow 1") -> "CFDStudy":
        """What a new study starts with in the program: the settings of the reference solves of November 2026
        (MK06 pitch command, 2026-11-19): SST with the boundary layer resolved by prism layers (y+ 2, growth 1.3,
        layer count automatic), medium fidelity, edge refinement 1/2, adaptive CFL, first-order start, iteration
        budget of the preset. The field defaults above stay as they were: a key that is missing in an older
        project file or in a script must keep meaning what it meant when the file was written."""
        s = cls(name=name)
        s.numerics.wall_functions = False
        s.edge_refine = 2
        return s

    # ------------------------------------------------------------ serialise
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CFDStudy":
        d = dict(d)
        s = cls()
        for k in ("conditions", "domain", "numerics"):
            sub = d.pop(k, None)
            if sub:
                cls_ = {"conditions": Conditions, "domain": Domain, "numerics": Numerics}[k]
                known = {a: b for a, b in sub.items() if a in cls_.__dataclass_fields__}
                setattr(s, k, cls_(**known))
        for k, v in d.items():
            if k in cls.__dataclass_fields__:
                setattr(s, k, v)
        return s

    # -------------------------------------------------------------- derived
    def preset(self) -> dict:
        return PRESETS.get(self.fidelity, PRESETS["medium"])

    def regime(self) -> str:
        return regime_of(self.conditions.mach_number())

    def dynamic_pressure(self) -> float:
        air = self.conditions.air()
        return 0.5 * air.rho * self.conditions.velocity() ** 2

    def reynolds(self, length: float) -> float:
        air = self.conditions.air()
        return air.rho * self.conditions.velocity() * length / air.mu

    def wall_scales(self, length: float) -> dict:
        """Near-wall numbers for a flat-plate boundary layer at the study's Reynolds
        number: friction velocity, the wall distance of y+ = 1, and the tet edge
        lengths that put the first point off the wall at y+ 30 and 300 (the
        wall-function band). SU2 is vertex-centred: its first point is the first
        interior node, about FIRST_NODE edge lengths off the wall (measured on the
        flat plate: 1.2 to 1.3; the y+ map after the run is the truth)."""
        air = self.conditions.air()
        V = self.conditions.velocity()
        Re = max(self.reynolds(length), 1e3)
        cf = 0.074 / Re ** 0.2 if Re > 5e5 else 1.328 / math.sqrt(Re)
        u_tau = V * math.sqrt(cf / 2)
        y1 = air.nu / u_tau
        f = FIRST_NODE
        return dict(Re=Re, cf=cf, u_tau=u_tau, y_plus1=y1, edge_yplus30=30 * y1 / f,
                    edge_yplus300=300 * y1 / f, edge_yplus100=100 * y1 / f)

    def effective_wall_size(self, length: float) -> float:
        """Wall cell edge on the body: the user's value, else the preset fraction of the
        reference length. With wall functions it is clamped into the wall-function band
        (y+ 30 to 300); with a resolved wall the wall distance is set by the prism
        layers and the surface cells are half the preset size (the surface resolution
        is no longer tied to y+)."""
        if self.wall_size > 0:
            return float(self.wall_size)
        ws = self.wall_scales(length)
        a = length * self.preset()["wall_fraction"]
        if self.numerics.resolved_wall:
            return float(0.5 * a)
        if self.numerics.turbulence != "none" and self.numerics.wall_functions:
            a = min(max(a, ws["edge_yplus30"]), ws["edge_yplus300"])
        return float(a)

    def expected_yplus(self, length: float, wall_size: float | None = None) -> float:
        if self.numerics.resolved_wall:
            return float(self.numerics.yplus)
        ws = self.wall_scales(length)
        a = wall_size or self.effective_wall_size(length)
        return FIRST_NODE * a / ws["y_plus1"]

    def boundary_layer_thickness(self, length: float) -> float:
        """Flat-plate boundary-layer thickness at the end of the reference length, m."""
        Re = max(self.reynolds(length), 1e3)
        return 0.37 * length / Re ** 0.2 if Re > 5e5 else 5.0 * length / math.sqrt(Re)

    def layer_spec(self, length: float, surface_size: float | None = None):
        """Prism layers for the resolved wall: first height for the target y+ (SU2 is
        vertex-centred, the first node sits at the first layer height), geometric
        growth, enough layers for 1.5 boundary-layer thicknesses and a last layer at
        least half the surface cell size. None with wall functions or Euler."""
        from .layers import LayerSpec, layers_for
        n = self.numerics
        if not n.resolved_wall:
            return None
        ws = self.wall_scales(length)
        first = max(n.yplus, 0.2) * ws["y_plus1"]
        growth = min(max(n.bl_growth, 1.05), 1.6)
        s = surface_size or self.effective_wall_size(length)
        layers = n.bl_layers or layers_for(first, growth, 1.5 * self.boundary_layer_thickness(length), s)
        return LayerSpec(first, growth, int(layers))

    def iterations(self) -> int:
        return self.numerics.iterations or self.preset()["iterations"]

    def summary(self, length: float | None = None) -> str:
        c = self.conditions
        air = c.air()
        M = c.mach_number()
        s = (f"{c.velocity():.1f} m/s, Mach {M:.2f} ({self.regime()}), altitude {c.altitude:.0f} m: "
             f"rho {air.rho:.3f} kg/m3, T {air.T - 273.15:.1f} C, q {self.dynamic_pressure():.0f} Pa")
        if length:
            ws = self.wall_scales(length)
            if self.numerics.resolved_wall:
                spec = self.layer_spec(length)
                s += (f"; Re {ws['Re']:.3g} on {length * 1e3:.0f} mm, surface cells "
                      f"{self.effective_wall_size(length) * 1e3:.2f} mm, resolved wall: {spec.summary(1e3)} "
                      f"(first node at y+ about {self.numerics.yplus:g})")
            else:
                s += (f"; Re {ws['Re']:.3g} on {length * 1e3:.0f} mm, wall cells {self.effective_wall_size(length) * 1e3:.2f} mm "
                      f"(y+ about {self.expected_yplus(length):.0f})")
            if self.edge_refine > 1:
                s += f", curved edges down to {self.effective_wall_size(length) / (2 * self.edge_refine) * 1e3:.2f} mm"
        if self.refine_boxes:
            s += f"; {len(self.refine_boxes)} refinement box(es), {min(b['size'] for b in self.refine_boxes) * 1e3:.1f} mm cells"
        if self.refine_faces:
            fmax = max(int(e.get("factor", 2)) for e in self.refine_faces)
            s += f"; {len(self.refine_faces)} painted face(s), cells down to 1/{fmax} of the wall size"
        return s


def safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name) or "flow"
