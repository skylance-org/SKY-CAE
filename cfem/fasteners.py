"""Fastener presets and the connector stiffness used to model them.

Allowables are *per fastener* in N for discrete fasteners (tension = axial pull,
shear = across the shank) and in Pa for glue / weld. They are typical catalogue
or handbook values for a first pass. A screw in a 3D-printed or wooden part is
limited by pull-out of the threads in that material, which only a test gives;
those presets carry a deliberately low allowable and a note.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


@dataclass
class Preset:
    name: str
    kind: str
    diameter: float = 0.0           # m
    E: float = 210e9
    allow_tension: float = 0.0      # N per fastener (discrete)
    allow_shear: float = 0.0        # N per fastener
    allow_tension_stress: float = 0.0   # Pa (area kinds)
    allow_shear_stress: float = 0.0     # Pa
    notes: str = ""


def _bolt(name, d_mm, grade_proof_mpa, As_mm2, shear_factor=0.6):
    """Machine screw / bolt: tension allowable = proof stress x stress area,
    shear allowable = 0.6 x that (steel, thread in shear plane)."""
    t = grade_proof_mpa * 1e6 * As_mm2 * 1e-6
    return Preset(name, "bolt", d_mm * 1e-3, 210e9, t, shear_factor * t,
                  notes=f"stress area {As_mm2} mm2, proof stress {grade_proof_mpa} MPa")


PRESETS: list[Preset] = [
    # ---- machine screws / bolts, property class 8.8 (proof stress 600 MPa)
    _bolt("M3 8.8", 3, 600, 5.03), _bolt("M4 8.8", 4, 600, 8.78), _bolt("M5 8.8", 5, 600, 14.2),
    _bolt("M6 8.8", 6, 600, 20.1), _bolt("M8 8.8", 8, 600, 36.6), _bolt("M10 8.8", 10, 600, 58.0),
    _bolt("M12 8.8", 12, 600, 84.3),
    # ---- stainless A2-70 (proof 450 MPa)
    _bolt("M3 A2-70", 3, 450, 5.03), _bolt("M4 A2-70", 4, 450, 8.78), _bolt("M5 A2-70", 5, 450, 14.2),
    _bolt("M6 A2-70", 6, 450, 20.1), _bolt("M8 A2-70", 8, 450, 36.6),
    # ---- screws into plastic / wood: pull-out governs, test required
    Preset("Wood screw 3.0 in printed plastic (TEST)", "wood_screw", 3.0e-3, 210e9, 150.0, 300.0,
           notes="Pull-out from printed ABS/PETG with ~10 mm engagement is typically 100-400 N. Confirm by test."),
    Preset("Wood screw 4.0 in printed plastic (TEST)", "wood_screw", 4.0e-3, 210e9, 250.0, 500.0,
           notes="Pull-out typically 200-600 N for ~12 mm engagement. Confirm by test."),
    Preset("Wood screw 5.0 in printed plastic (TEST)", "wood_screw", 5.0e-3, 210e9, 350.0, 700.0,
           notes="Confirm by test."),
    Preset("Wood screw 4.0 in softwood", "wood_screw", 4.0e-3, 210e9, 600.0, 800.0,
           notes="EN 1995 order of magnitude for 30 mm penetration; depends on density and grain direction."),
    Preset("Wood screw 5.0 in softwood", "wood_screw", 5.0e-3, 210e9, 900.0, 1100.0),
    Preset("Heat-set insert M3 in printed plastic (TEST)", "screw", 3.0e-3, 210e9, 400.0, 1200.0,
           notes="Insert pull-out 300-600 N typical in ABS/PETG. Confirm by test."),
    Preset("Heat-set insert M4 in printed plastic (TEST)", "screw", 4.0e-3, 210e9, 600.0, 1800.0,
           notes="Confirm by test."),
    # ---- rivets (aluminium blind rivets, catalogue shear/tensile)
    Preset("Blind rivet 3.2 Al", "rivet", 3.2e-3, 70e9, 700.0, 900.0),
    Preset("Blind rivet 4.0 Al", "rivet", 4.0e-3, 70e9, 1100.0, 1400.0),
    Preset("Blind rivet 4.8 Al", "rivet", 4.8e-3, 70e9, 1700.0, 2100.0),
    Preset("Blind rivet 4.8 steel", "rivet", 4.8e-3, 210e9, 3000.0, 3800.0),
    # ---- pins (shear only, tension nominal)
    Preset("Dowel pin 3 steel", "pin", 3.0e-3, 210e9, 50.0, 2500.0, notes="Shear = 2 planes x 0.6 x 600 MPa x area."),
    Preset("Dowel pin 4 steel", "pin", 4.0e-3, 210e9, 50.0, 4500.0),
    Preset("Dowel pin 6 steel", "pin", 6.0e-3, 210e9, 50.0, 10000.0),
    Preset("Carbon rod 6 bonded in socket", "pin", 6.0e-3, 130e9, 500.0, 1500.0,
           notes="Rod pull-out from a glued socket. Confirm by test."),
    # ---- adhesives (lap-shear and tensile, Pa)
    Preset("Epoxy 2K (structural)", "glue", 0, 3e9, 0, 0, 25e6, 15e6,
           notes="Lap-shear 10-25 MPa on prepared metal; much less on untreated plastics."),
    Preset("Cyanoacrylate on plastic", "glue", 0, 2e9, 0, 0, 10e6, 6e6, notes="Brittle, poor peel strength."),
    Preset("Polyurethane / MS polymer", "glue", 0, 0.1e9, 0, 0, 3e6, 2e6, notes="Flexible adhesive."),
    Preset("Hot glue", "glue", 0, 0.05e9, 0, 0, 1.5e6, 1.0e6),
    Preset("Acetone-welded ABS", "weld", 0, 1.8e9, 0, 0, 15e6, 10e6, notes="Solvent weld, roughly parent material."),
    Preset("TIG weld steel (fillet, nominal)", "weld", 0, 210e9, 0, 0, 200e6, 120e6,
           notes="Throat stress allowable; check with the applicable weld code."),
]

PRESET_BY_NAME = {p.name: p for p in PRESETS}
KINDS = ["screw", "bolt", "wood_screw", "rivet", "pin", "glue", "weld"]


def connector_stiffness(E: float, d: float, L: float, count: int = 1) -> tuple[float, float, float]:
    """(axial, shear, rotational) stiffness of `count` parallel round connectors.
    axial  = E A / L
    shear  = 12 E I / L^3  (clamped-clamped beam) bounded by G A / L
    rot    = E I / L"""
    L = max(L, 1e-4)
    A = math.pi * d**2 / 4
    I = math.pi * d**4 / 64
    G = E / 2.6
    k_ax = E * A / L
    k_sh = min(12 * E * I / L**3, G * A / L)
    k_rot = E * I / L
    return k_ax * count, k_sh * count, k_rot * count


def fastener_axis(ca: np.ndarray, cb: np.ndarray) -> tuple[np.ndarray, float]:
    v = np.asarray(cb, float) - np.asarray(ca, float)
    n = float(np.linalg.norm(v))
    return (v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])), n
