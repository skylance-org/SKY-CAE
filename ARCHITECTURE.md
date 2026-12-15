# SKY-CAE — architecture

Desktop tool with two study types in one project: structure (linear and contact static analysis of
multi-part assemblies under acceleration loads, forces, masses, pressures and flow loads) and flow
(steady RANS around a body, surface pressures handed to the structure). Built on free software only.

| Layer | Component | Role |
|---|---|---|
| Geometry | gmsh (bundles OpenCASCADE) | STEP import with healing, part naming, boundary recognition, TET10 meshing with retries; fluid domain and TET4 mesh |
| Solver | CalculiX `ccx` 2.23 (Windows build from dhondt.de) | Linear static (Level 1, bonded) and nonlinear contact (Level 2) |
| Flow solver | SU2 8.5.0 `SU2_CFD` (win64-mpi) through MS-MPI | Incompressible and compressible RANS (SST / SA, wall functions), Euler |
| Post | numpy / scipy / pyvista | von Mises, principal stresses, safety factors, layer flags, fastener forces; flow forces, Cp, y+, checks, pressure mapping |
| UI | PySide6 + pyvistaqt + matplotlib | Expert desktop UI, English and German, 3D picking and overlays, live convergence monitor |
| Report | Jinja2 HTML, PDF via Qt | Structure: per load case parts, fasteners, interfaces, plots. Flow: conditions, forces, checks, convergence, contours |

## Flow study (package `cfd/`)

* `study.py`: `CFDStudy` (conditions, domain, numerics, fidelity preset) with the derived numbers: ISA air
  (`atmosphere.py`), Reynolds number, flat-plate wall scales, the wall cell size clamped into the y+ 30 to
  300 band, expected y+. The flow frame (x along the flow axis, z along the up axis) is a rotation `R` of the
  body frame; AoA and sideslip are SU2's own angles inside that frame.
* `domain.py`: body STEP into its own gmsh model, solids fused, symmetry plane detected (planar face on a
  global coordinate plane at the edge of the body), box built in body lengths and cut by the body, boundary
  surfaces classified into body / inlet / outlet / farfield / symmetry by their bounding boxes, size fields
  (distance threshold off the body, wake box), TET4 mesh, `FluidMesh` (points in m, body frame; tets; marker
  triangles) saved as npz and written as `.su2` in the flow frame.
* `su2_config.py`: one template per regime (incompressible: INC_RANS, velocity inlet, pressure outlet,
  far field; compressible: RANS with JST, Sutherland, far field everywhere). Convergence by the Cauchy
  criterion on drag; history every iteration.
* `su2_runner.py`: `mpiexec -n <physical cores> SU2_CFD flow.cfg`, output to `su2.log`, `history.csv`
  read every 2 s for the live monitor, process tree killed on cancel, verdict (converged / stalled /
  oscillating / diverged) from residual drop and drag flatness over the last 200 iterations.
* `results.py`: SU2's `surface_flow.vtu` back in the body frame; Cp, gauge pressure, shear from the
  coefficients and the dynamic pressure; normals and areas from the fluid mesh (oriented with the owning
  tetrahedron, matched by centroid); force and moment integration, half models doubled; checks; the
  surface written as `surface_body.vtp` with cell data for the structure and the 3D view; `summary.json`.
* `mapping.py`: gauge pressures onto the structural mesh as `(element, ccx face)` values: every exterior
  element face of the active parts (interfaces excluded) takes the area-weighted mean of the flow cells whose
  nearest face it is, else the nearest flow cell, within a tolerance of a few flow cells and with aligned
  normals; half models mirrored. The writer emits one `*DLOAD` line per face (`Load.kind == "cfd"`).
* `report.py`: HTML with convergence plot (matplotlib) and off-screen pyvista contours.

The UI side: `cfem/ui/cfd_panels.py` (set-up with domain preview, solve with live plot, results with
checks, cut planes, hand-over as a load case), the Study switch and `cfd_*` state in `main.py`, flow
scene actors in `view3d.py`, jobs in `workers.py` (progress dicts travel as `@@PROGRESS` log lines).

## Units

Internally everything is SI: metre, kilogram, second, newton, pascal. STEP files from Inventor and
Fusion 360 are in millimetres and are converted on import. The UI and reports show mm, MPa, kg, g.

## Analysis types (stored as `level` 1 / 2 per load case)

* **1 · Linear static, tied interfaces** — every recognised interface is tied (`*TIE, ADJUST=NO`),
  small-strain linear elasticity, one direct solve (`*STATIC`, PaStiX).
* **2 · Nonlinear static, frictional contact** — interfaces marked "contact" become surface-to-surface
  penalty contact with Coulomb friction (`*CONTACT PAIR`, `*SURFACE BEHAVIOR` linear pressure-overclosure,
  `*FRICTION`), incremental `*STATIC` with Newton-Raphson iterations; parts held by contact only get soft
  stabilising springs. Bonded interfaces stay tied.

## Boundary recognition

For every pair of solids with overlapping bounding boxes, candidate face pairs are compared: sample
points on the interior of one face are projected onto the exact BRep surface of the other, kept only
when the projection lies inside the trimmed face and the normals are (anti)parallel. A pair is an
interface when the distance is below the user's free gap; points inside the other solid make it a
press fit with a negative gap. A 0.1 mm CAD clearance can be a press fit after 3D printing.

## Joints

* **Interfaces**: bonded / contact / ignore, per pair.
* **Fasteners** (screw, bolt, wood screw, rivet, pin): node-to-node `SPRING2` connectors between the two
  faces, stiffness from diameter, modulus and length; force recovered from the displacement jump and
  checked against per-fastener allowables. Glue and weld: tie plus mean normal/shear stress check.
  Distributing couplings with a spring on the reference node are silently ignored by CalculiX, hence
  the node-pair approach.

## Loads and constraints

* Acceleration field per load case (direction, amplitude in g, optional 1 g down).
* Per-case loads on faces: force vector (coupling + `*CLOAD`), mass (force = m·a), pressure (`*DLOAD`).
* Point masses: reference node coupled to faces, inertial force m·a in every case.
* Constraints: user-picked faces. `fixed`: per-DOF `*BOUNDARY`, bilateral. `resting`: compression-only; the
  writer extrudes the face's TRI6 triangles away from the part into one layer of C3D15 wedges with all nodes
  fixed (set `FIX{i}`, so its `*NODE PRINT` total is the support reaction) and writes a `*CONTACT PAIR` between
  face (slave) and ground (master) with the constraint's friction; the case then runs as type 2 and the part keeps
  its stabilising springs, since only fixed constraints count as grounding for them.
* Before solving, parts with no path to a constraint (fixed or resting) are reported as free bodies.

## Materials

`cfem/materials/library.yaml`: E, nu, rho, yield/ultimate, and for printed, fibre and wood materials
the strong- and weak-direction strengths. Printed parts are effective isotropic solids; the
post-processor flags regions exceeding the weak-direction strength (TEST) or the strong one (FAIL).

## Package layout

```
cfem/
  app.py            entry point (python -m cfem.app [file] [--batch] [--screenshot png])
  paths.py          source-tree vs frozen-app locations
  units.py          SI helpers
  geometry.py       gmsh STEP import, healing, names (step_names.py fallback), per-part data
  interfaces.py     boundary recognition
  mesh.py           TET10 meshing, element repair, retries for unmeshable parts, CalculiX bookkeeping
  materials/        library.yaml + loader
  fasteners.py      fastener presets and connector stiffness
  model.py          analysis model: parts, constraints, point masses, interfaces, fasteners, load cases; JSON
  ccx_writer.py     CalculiX .inp writer
  ccx_runner.py     ccx subprocess, log capping, cancel
  frd_reader.py     .frd results reader
  postprocess.py    stresses, safety factors, flags, fastener and interface forces
  pipeline.py       mesh settings, free-body check, run one load case
  viewer.py         pyvista data builders and off-screen plots
  report.py         HTML / PDF report
  ui/               PySide6 application: main window, panels (panels_text.py: long explainers), 3D view, overlays,
                    workers, translations
cfd/
  atmosphere.py     ISA air
  study.py          CFDStudy, presets, regimes, derived wall scales
  domain.py         fluid domain, symmetry detection, gmsh mesh, FluidMesh, .su2 writer
  su2_config.py     SU2 configuration templates
  su2_runner.py     SU2 subprocess, history, convergence verdict, cancel
  results.py        forces, Cp, y+, checks, surface_body.vtp, summary.json
  mapping.py        flow pressures -> structural element faces
  pipeline.py       mesh cache, run a study, time estimate
  report.py         flow report
  validation/       reference shapes (cube, sphere, cylinder) as STEP
solver/ccx/         ccx executables
solver/su2/         SU2_CFD.exe, SU2_SOL.exe (MS-MPI must be installed on the machine)
benchmarks/         validation cases with analytic answers
tests/              GUI smoke tests (structure: ui_smoke.py, flow: cfd_ui_smoke.py), free-body test
tools/              simplify_step.py (reduce big assemblies), project_from_report.py (project from the reduction),
                    cfd_cube_run.py (cube drag), cfd_fem_cube_test.py (pressure mapping into CalculiX)
```
