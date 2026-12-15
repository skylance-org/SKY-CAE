"""SU2 configuration files for the study templates.

incompressible (Mach < 0.3): INC_RANS, constant density, velocity inlet, pressure
outlet, far field on the lateral faces, SST or SA, with wall functions on a plain
tet mesh or a resolved wall (no wall model) on a mesh with prism layers.
subsonic / transonic (0.3 to 1.3): compressible RANS, far-field everywhere, Roe
upwind flux of second order with the Venkatakrishnan limiter (COMPRESSIBLE_SCHEME),
implicit Euler, Sutherland viscosity.
Euler (turbulence "none"): same without viscosity, slip wall on the body.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .domain import FluidMesh
from .study import CFDStudy


# Compressible flow (Mach 0.3 and above), since 1.1.9. Until 1.1.8 the template wrote the central JST scheme, which had
# never been run. The check of 2026-12-13 (rocket MK07-MACH, clean, 6 deg, inviscid half model, 103 m/s = Mach 0.303
# against three incompressible solves at 100 m/s, CN 1.71 to 1.86): JST gave CN 1.530 (13 % low) and a negative axial
# force; this Roe setting gave CN 1.828 and the centre of pressure within 3 mm. 18 solves at 103 / 150 / 210 m/s ran
# with it without a failure (CFL 4 adapting, mostly the full 1500 iterations).
COMPRESSIBLE_SCHEME = {"CONV_NUM_METHOD_FLOW": "ROE", "MUSCL_FLOW": "YES", "SLOPE_LIMITER_FLOW": "VENKATAKRISHNAN",
                       "VENKAT_LIMITER_COEFF": 0.05}
# first-order start of a resolved-wall solve (pipeline.run_study, stage 1): FDS exists only in the incompressible solver
FIRST_ORDER = {True: {"CONV_NUM_METHOD_FLOW": "FDS", "MUSCL_FLOW": "NO"},
               False: {"CONV_NUM_METHOD_FLOW": "ROE", "MUSCL_FLOW": "NO"}}
# second attempt of stage 2 when the first one diverges
FALLBACK = {True: {"CONV_NUM_METHOD_FLOW": "FDS", "MUSCL_FLOW": "YES", "SLOPE_LIMITER_FLOW": "VENKATAKRISHNAN_WANG"},
            False: {"CONV_NUM_METHOD_FLOW": "ROE", "MUSCL_FLOW": "YES", "SLOPE_LIMITER_FLOW": "VENKATAKRISHNAN_WANG",
                    "VENKAT_LIMITER_COEFF": 0.05}}


def incompressible(study: CFDStudy) -> bool:
    """True below Mach 0.3: the incompressible solver. From 0.3 on the compressible one."""
    return study.conditions.mach_number() < 0.3


def _markers(fm: FluidMesh) -> dict[str, bool]:
    return {k: len(v) > 0 for k, v in fm.markers.items()}


def write(study: CFDStudy, fm: FluidMesh, workdir: Path, mesh_file: str = "fluid.su2",
          restart: bool = False, iterations: int = 0, extra: dict | None = None) -> Path:
    """Write <workdir>/flow.cfg for the study and mesh. Returns the path. `iterations`
    overrides the study's budget (staged runs), `extra` holds SU2 options applied last."""
    workdir = Path(workdir)
    c, n = study.conditions, study.numerics
    air = c.air()
    V = c.velocity()
    M = c.mach_number()
    inc = M < 0.3
    euler = n.turbulence == "none"
    has = _markers(fm)
    d = c.flow_direction_flow_frame()
    ref_area = study.ref_area or fm.frontal_area
    if fm.half and not study.ref_area:
        ref_area = fm.frontal_area           # the half body's area: coefficients doubled in results
    R = c.frame()
    mref = R @ np.asarray(study.moment_ref, float)
    iters = iterations or study.iterations()
    lines: list[str] = []
    w = lines.append
    w(f"% SKY-CAE flow study '{study.name}'")
    w(f"% {study.summary(fm.ref_length)}")
    # ---------------------------------------------------------------- physics
    resolved = n.resolved_wall and fm.layered
    if inc:
        w("SOLVER= INC_EULER" if euler else "SOLVER= INC_RANS")
        if not euler:
            w(f"KIND_TURB_MODEL= {n.turbulence}")
            # NO sustaining terms for SST (SST_OPTIONS= SUSTAINING, tried 2026-11-10): SU2's default inflow
            # (Tu 5 %, mut/mu 10) means omega 64,000 1/s at 50 m/s, and held up to the body that is far above
            # the boundary layer's own omega. The eddy viscosity in the layer is then capped at the free-stream
            # 10 mu (a turbulent layer needs about 40 at y+ 100): shape factor 1.67 instead of 1.4, plate shear
            # 62 to 69 % of turbulent (2026-11-11). Without them omega decays to a few hundred 1/s at the body.
        w("INC_DENSITY_MODEL= CONSTANT")
        w("INC_ENERGY_EQUATION= NO")
        w(f"INC_DENSITY_INIT= {air.rho:.6g}")
        w(f"INC_VELOCITY_INIT= ( {V * d[0]:.6g}, {V * d[1]:.6g}, {V * d[2]:.6g} )")
        w(f"INC_TEMPERATURE_INIT= {air.T:.4f}")
        w("INC_NONDIM= INITIAL_VALUES")
        w("VISCOSITY_MODEL= CONSTANT_VISCOSITY")
        w(f"MU_CONSTANT= {air.mu:.6g}")
        w("INC_INLET_TYPE= VELOCITY_INLET")
        w("INC_OUTLET_TYPE= PRESSURE_OUTLET")
        w("INC_INLET_DAMPING= 0.1")
        w("INC_OUTLET_DAMPING= 0.1")
    else:
        w("SOLVER= EULER" if euler else "SOLVER= RANS")
        if not euler:
            w(f"KIND_TURB_MODEL= {n.turbulence}")
        w(f"MACH_NUMBER= {M:.6g}")
        w(f"FREESTREAM_PRESSURE= {air.p:.6g}")
        w(f"FREESTREAM_TEMPERATURE= {air.T:.4f}")
        w("INIT_OPTION= TD_CONDITIONS")
        w("FREESTREAM_OPTION= TEMPERATURE_FS")
        w("REF_DIMENSIONALIZATION= DIMENSIONAL")
        w("FLUID_MODEL= STANDARD_AIR")
        w("GAMMA_VALUE= 1.4")
        w("GAS_CONSTANT= 287.058")
        if not euler:
            w("VISCOSITY_MODEL= SUTHERLAND")
            w("MU_REF= 1.716E-5")
            w("MU_T_REF= 273.15")
            w("SUTHERLAND_CONSTANT= 110.4")
            w("CONDUCTIVITY_MODEL= CONSTANT_PRANDTL")
            w("PRANDTL_LAM= 0.72")
            w("PRANDTL_TURB= 0.90")
    w(f"AOA= {c.aoa:.4f}")
    w(f"SIDESLIP_ANGLE= {c.sideslip:.4f}")
    w(f"REF_ORIGIN_MOMENT_X= {mref[0]:.6g}")
    w(f"REF_ORIGIN_MOMENT_Y= {mref[1]:.6g}")
    w(f"REF_ORIGIN_MOMENT_Z= {mref[2]:.6g}")
    w(f"REF_LENGTH= {fm.ref_length:.6g}")
    w(f"REF_AREA= {ref_area:.6g}")
    # ------------------------------------------------------------- boundaries
    if euler:
        w("MARKER_EULER= ( body )")
    else:
        w("MARKER_HEATFLUX= ( body, 0.0 )")
        # resolved wall (prism layers, first node at y+ 1 to 3): plain no-slip, no wall model
        if n.wall_functions:
            w("MARKER_WALL_FUNCTIONS= ( body, STANDARD_WALL_FUNCTION )")
            w("WALLMODEL_KAPPA= 0.41")
            w("WALLMODEL_B= 5.5")
            w("WALLMODEL_MINYPLUS= 5.0")
            w("WALLMODEL_MAXITER= 200")
            w("WALLMODEL_RELFAC= 0.5")
    far = [m for m in ("farfield",) if has.get(m)]
    if inc:
        if has.get("inlet"):
            w(f"MARKER_INLET= ( inlet, {air.T:.4f}, {V:.6g}, {d[0]:.6g}, {d[1]:.6g}, {d[2]:.6g} )")
        if has.get("outlet"):
            w("MARKER_OUTLET= ( outlet, 0.0 )")
    else:
        far = [m for m in ("inlet", "outlet", "farfield") if has.get(m)]
    if far:
        w(f"MARKER_FAR= ( {', '.join(far)} )")
    if has.get("symmetry"):
        w("MARKER_SYM= ( symmetry )")
    w("MARKER_MONITORING= ( body )")
    w("MARKER_PLOTTING= ( body )")
    # --------------------------------------------------------------- numerics
    w("NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES")
    if resolved:
        # prism layers with cells of aspect ratio 1000 at the wall: a start at CFL 10 adapting upwards blew up
        # within 17 iterations on the flat plate (2026-11-10); start low and let the adaptation ramp. JST from
        # a developed field ran at CFL 200 to machine precision on the plate; the ceiling is 100 (the wall
        # cells' pseudo-time is tiny, at CFL 30 the 1.5 m plate had not developed after 800 iterations)
        cfl = n.cfl or 2.0
        cfl_max = cfl * 50
    else:
        cfl = n.cfl or (10.0 if inc else 4.0)
        cfl_max = cfl * 10
    w(f"CFL_NUMBER= {cfl:.4g}")
    if n.cfl_adapt:
        w("CFL_ADAPT= YES")
        w(f"CFL_ADAPT_PARAM= ( 0.5, 1.2, {cfl / 4:.4g}, {cfl_max:.4g} )")
    else:
        w("CFL_ADAPT= NO")
    w("LINEAR_SOLVER= FGMRES")
    w("LINEAR_SOLVER_PREC= ILU")
    w("LINEAR_SOLVER_ERROR= 1E-6")
    w(f"LINEAR_SOLVER_ITER= {20 if resolved else 10}")
    w("TIME_DISCRE_FLOW= EULER_IMPLICIT")
    if inc and resolved:
        # on the prism layers the limited FDS upwind flux dumps momentum into the boundary layer (plate shear
        # 56 % of turbulent, the limiter in a CFL limit cycle); the JST central scheme gives 69 % on the same
        # short plate and converges 11 orders from the first-order start (2026-11-10). JST takes no MUSCL.
        w("CONV_NUM_METHOD_FLOW= JST")
        w("MUSCL_FLOW= NO")
        w("JST_SENSOR_COEFF= ( 0.5, 0.02 )")
    elif inc:
        w("CONV_NUM_METHOD_FLOW= FDS")
        w("MUSCL_FLOW= YES")
        w("SLOPE_LIMITER_FLOW= NONE")
    else:
        for key, val in COMPRESSIBLE_SCHEME.items():
            w(f"{key}= {val}")
    if not euler:
        w("CONV_NUM_METHOD_TURB= SCALAR_UPWIND")
        w("MUSCL_TURB= NO")
        w("TIME_DISCRE_TURB= EULER_IMPLICIT")
        w("CFL_REDUCTION_TURB= 0.5")
    w(f"ITER= {iters}")
    # convergence: the force must be flat (Cauchy criterion); residual used only as a floor
    w("CONV_FIELD= ( DRAG )")
    w("CONV_CAUCHY_ELEMS= 200")
    w("CONV_CAUCHY_EPS= 1E-5")
    w(f"CONV_STARTITER= {min(300, iters // 2)}")
    # ----------------------------------------------------------------- output
    w(f"MESH_FILENAME= {mesh_file}")
    w("MESH_FORMAT= SU2")
    w("TABULAR_FORMAT= CSV")
    w("OUTPUT_FILES= ( RESTART, PARAVIEW, SURFACE_PARAVIEW )")
    w(f"OUTPUT_WRT_FREQ= {iters + 1}")
    w("HISTORY_WRT_FREQ_INNER= 1")
    w("SCREEN_WRT_FREQ_INNER= 10")
    w("CONV_FILENAME= history")
    w("VOLUME_FILENAME= flow")
    w("SURFACE_FILENAME= surface_flow")
    w("RESTART_FILENAME= restart_flow")
    w("SOLUTION_FILENAME= restart_flow")
    w(f"RESTART_SOL= {'YES' if restart else 'NO'}")
    w("VOLUME_OUTPUT= ( COORDINATES, SOLUTION, PRIMITIVE )")
    if inc:
        w("SCREEN_OUTPUT= ( INNER_ITER, RMS_PRESSURE, RMS_VELOCITY-X, DRAG, LIFT, SIDEFORCE )")
        w("HISTORY_OUTPUT= ( ITER, RMS_RES, AERO_COEFF, CFL_NUMBER )")
    else:
        w("SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY, DRAG, LIFT, SIDEFORCE )")
        w("HISTORY_OUTPUT= ( ITER, RMS_RES, AERO_COEFF, CFL_NUMBER )")
    for key, val in {**(n.su2_options or {}), **(extra or {})}.items():
        key = str(key).strip().upper()
        new = f"{key}= {val}"
        hits = [i for i, l in enumerate(lines) if l.split("=")[0].strip() == key]
        if hits:
            lines[hits[0]] = new
        else:
            lines.append(new)
    path = workdir / "flow.cfg"
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path
