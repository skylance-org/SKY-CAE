"""Reference bodies written as STEP files (millimetres) for the validation runs."""
from __future__ import annotations

from pathlib import Path

import gmsh

from cfem.geometry import ensure_gmsh


def _write(path: Path, build) -> Path:
    ensure_gmsh()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gmsh.model.add("skycae_shape")
    gmsh.model.setCurrent("skycae_shape")
    try:
        build()
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.model.remove()
    return path


def cube(path: Path, size_mm: float = 100.0, half: bool = False) -> Path:
    """Cube centred on the origin; `half` cuts it at y = 0 (symmetry test)."""
    s = size_mm

    def build():
        if half:
            gmsh.model.occ.addBox(-s / 2, 0.0, -s / 2, s, s / 2, s)
        else:
            gmsh.model.occ.addBox(-s / 2, -s / 2, -s / 2, s, s, s)
    return _write(path, build)


def sphere(path: Path, d_mm: float = 100.0) -> Path:
    return _write(path, lambda: gmsh.model.occ.addSphere(0, 0, 0, d_mm / 2))


def cylinder_x(path: Path, d_mm: float = 50.0, l_mm: float = 500.0) -> Path:
    """Cylinder along x (a rocket-body-like shape)."""
    return _write(path, lambda: gmsh.model.occ.addCylinder(-l_mm / 2, 0, 0, l_mm, 0, 0, d_mm / 2))


def plate(path: Path, l_mm: float = 500.0, w_mm: float = 200.0, t_mm: float = 2.0) -> Path:
    """Thin flat plate along x (length), y (width), thickness in z, centred on the origin:
    skin-friction check against the flat-plate formula. Square edges: the blunt leading
    edge separates and thickens the boundary layer (momentum thickness 1.7 x the
    flat-plate value at mid-length, Cf 60 % of Prandtl-Schlichting, 2026-11-10); use
    `plate_elliptic` for a friction check."""
    return _write(path, lambda: gmsh.model.occ.addBox(-l_mm / 2, -w_mm / 2, -t_mm / 2, l_mm, w_mm, t_mm))


def plate_elliptic(path: Path, l_mm: float = 500.0, w_mm: float = 200.0, t_mm: float = 2.0,
                   nose_ratio: float = 1.0) -> Path:
    """Flat plate like `plate` but with rounded leading and trailing edges (semi-axis
    nose_ratio x thickness along x; 1 = semicircular): attached flow, so the skin
    friction can be compared with the flat-plate formulas. A 4:1 ellipse has a tip radius
    of t/16: a knife edge for the prism extrusion at 2.5 mm surface cells (2026-11-10)."""
    import math

    def build():
        occ = gmsh.model.occ
        a = nose_ratio * t_mm
        rect = occ.addRectangle(-l_mm / 2 + a, -t_mm / 2, 0.0, l_mm - 2 * a, t_mm)
        d1 = occ.addDisk(-l_mm / 2 + a, 0.0, 0.0, a, t_mm / 2)
        d2 = occ.addDisk(l_mm / 2 - a, 0.0, 0.0, a, t_mm / 2)
        prof, _ = occ.fuse([(2, rect)], [(2, d1), (2, d2)], removeObject=True, removeTool=True)
        ext = occ.extrude(prof, 0.0, 0.0, w_mm)
        vols = [e for e in ext if e[0] == 3]
        occ.rotate(vols, 0, 0, 0, 1, 0, 0, math.pi / 2)        # thickness to z, width to -y
        occ.translate(vols, 0.0, w_mm / 2, 0.0)
    return _write(path, build)
