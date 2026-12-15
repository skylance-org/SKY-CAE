"""Unit helpers. Everything inside C-FEM is SI (m, kg, s, N, Pa).

STEP files from Inventor / Fusion 360 are in millimetres; gmsh keeps the
geometry in the file's units, so geometry coordinates coming out of gmsh are
multiplied by MM to become metres.
"""

MM = 1e-3          # metre per millimetre
G0 = 9.80665       # m/s^2, standard gravity
MPA = 1e6          # Pa per MPa


def to_mm(x):
    return x / MM


def to_mpa(x):
    return x / MPA
