"""International Standard Atmosphere (ISA) up to 32 km, and air properties."""
from __future__ import annotations

from dataclasses import dataclass
import math

R_AIR = 287.05287          # J/(kg K)
GAMMA = 1.4
G0 = 9.80665
T0, P0 = 288.15, 101325.0

# (base altitude m, lapse rate K/m) of the ISA layers used here
_LAYERS = [(0.0, -0.0065), (11000.0, 0.0), (20000.0, 0.001), (32000.0, 0.0028)]


@dataclass
class Air:
    altitude: float      # m
    T: float             # K
    p: float             # Pa
    rho: float           # kg/m^3
    mu: float            # Pa s, Sutherland
    a: float             # m/s, speed of sound

    @property
    def nu(self) -> float:
        return self.mu / self.rho


def sutherland(T: float) -> float:
    """Dynamic viscosity of air by Sutherland's law (same constants SU2 uses)."""
    mu_ref, T_ref, S = 1.716e-5, 273.15, 110.4
    return mu_ref * (T / T_ref) ** 1.5 * (T_ref + S) / (T + S)


def isa(altitude: float = 0.0, dT: float = 0.0) -> Air:
    """ISA state at a geopotential altitude in metres. `dT` is a temperature
    offset (hot day), applied after the pressure of the standard day."""
    h = max(-2000.0, min(float(altitude), 32000.0))
    T, p, hb = T0, P0, 0.0
    for i, (base, lapse) in enumerate(_LAYERS):
        top = _LAYERS[i + 1][0] if i + 1 < len(_LAYERS) else 1e9
        hi = min(h, top)
        dh = hi - base
        if dh <= 0 and i > 0:
            break
        if lapse == 0.0:
            p = p * math.exp(-G0 * dh / (R_AIR * T))
        else:
            T_new = T + lapse * dh
            p = p * (T_new / T) ** (-G0 / (lapse * R_AIR))
            T = T_new
        if h <= top:
            break
    T = T + dT
    rho = p / (R_AIR * T)
    return Air(h, T, p, rho, sutherland(T), math.sqrt(GAMMA * R_AIR * T))
