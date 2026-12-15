# SKY-CAE 1.1

New to flow studies: start the program, switch to **Flow (CFD)** and press **F1** (*Help > Flow guide*).

Licence-free analysis tool with two kinds of study in one project, Fusion-style:

- **Structure (FEM)**: multi-part assemblies under acceleration (g) loads, forces, pressures and flow loads.
  gmsh (STEP import, meshing) + CalculiX 2.23. This is the former C-FEM, unchanged; the C-FEM tree in
  `C:\C-FEM` is kept as it was.
- **Flow (CFD)**: steady external aerodynamics around a body, incompressible to transonic.
  gmsh (fluid mesh) + SU2 8.5.0 (RANS, SST, boundary layer resolved with prism layers) through MS-MPI. The surface pressures become a
  load of the structural study with one click.

pyvista (3D) and PySide6 (UI). Windows only. Internal use.

## Run

One click: the shortcut **SKY-CAE** in this folder starts the standalone app in `dist\SKY-CAE` (copy the shortcut
to the desktop or pin it). The executable takes the same arguments as the source tree:

```powershell
dist\SKY-CAE\SKY-CAE.exe project.skycae.json --batch
```

Sharing with colleagues: `build.ps1` refreshes `dist\SKY-CAE`, then `package.ps1` writes
`share\SKY-CAE_<version>_win64.zip`. The zip holds one folder `SKY-CAE` that runs on any 64-bit Windows 10/11
PC without installing anything: Python, gmsh, CalculiX, SU2 and the MS-MPI runtime (`mpiexec.exe`, `smpd.exe`,
`msmpi.dll`, `msmpires.dll` next to `SU2_CFD.exe`, used in preference to an installed MS-MPI) are inside. The
program's own `runs` folder is left out of the package. Unpack to a writable short path, start `SKY-CAE.exe`;
`START HERE - LIES MICH.txt` in the folder says the rest (SmartScreen, firewall question at the first flow solve).

From the source tree (after a code change, until `build.ps1` has refreshed `dist`):

```powershell
.\run.cmd                      # start the UI
.\run.cmd part.step            # start and open a STEP
.\run.cmd project.skycae.json  # start and open a saved project (.cfem.json projects open too)
```

## Flow (CFD) studies

The **Study** switch above the side pages selects Structure or Flow. A flow study is one body, one free
stream and one mesh; a project holds any number of them (`cfd_studies` in the project file), next to the
structural model.

1. **Flow set-up**: load the body STEP (one closed solid of the outer skin, mm, same coordinates as the
   assembly), set speed or Mach, altitude (ISA), angle of attack and sideslip, the flow and up axes, the domain
   size in body lengths, symmetry, fidelity (coarse / medium / fine), turbulence model and iteration budget.
   *Preview domain* meshes the body surface in seconds and shows the domain box, the expected cell count and
   the expected run time. *Generate fluid mesh* makes the tetrahedral mesh (cached as `<study>.fluid.npz`).
   A planar body face on a global coordinate plane at the edge of the body is taken as a symmetry plane
   (half model, forces doubled, pressures mirrored for the structure).
   A new study starts with the settings of the reference solves (since 1.1.8): SST, wall functions off (the
   boundary layer is resolved with prism layers, first node at y+ about 2, growth 1.3, layer count automatic),
   medium fidelity, edge refinement 1/2, iteration budget of the preset. On a 0.7 m rocket half model at
   100 m/s this is about 1.4 million cells and 2 to 2.5 hours on 8 cores. A second study in the same project
   starts as a copy of the current one, and saved projects keep the settings they were saved with.
   Two controls put smaller surface cells where the flow turns sharply (edge refinement is 1/2 in a new
   study, painted faces are off), and the
   preview then colours the body by surface cell size, so the effect is visible before the volume mesh:
   *Edge refinement* (off, 1/2, 1/3, 1/4 of the wall cell size) finds the edges itself: sharp convex edges
   (fin leading and trailing edges, fin tips, the base rim; drawn red in the preview) and curved ones (rounded
   leading edges, nose tip). *Painted faces*: set the factor (1/2 to 1/8), press *Paint faces* and click faces
   on the body; a second click takes the paint off, *Done painting* shows the refined surface mesh, *Clear*
   removes all paint. Painted faces are saved with the study (as a point on each face, so they survive a
   re-import of the same STEP). On the MK06 rocket at 100 m/s and 6 degrees, edge refinement 1/2 changed the
   normal force by 7 % and the fin loads by 9 to 19 % (fin tips and trailing edges) for 1.7 times the solve time (61 to 104 minutes on 8 cores);
   only 1/2 has been checked with a solve, and painted faces with a mesh only.
2. **Flow solve**: runs SU2 on the physical cores and plots residual and drag while it runs; Cancel stops it.
   The run folder is `runs\<project>\cfd\<study>` with `flow.cfg`, `fluid.su2`, `history.csv`, `su2.log`,
   `surface_flow.vtu`, `flow.vtu`, and the evaluated `surface_body.vtp` + `summary.json`.
3. **Flow results**: drag, lift, side force, moments and coefficients in body coordinates; the normal force
   (across the body axis) and the **centre of pressure** as distance behind the nose (the point on the axis where
   the normal force acts; none at zero incidence); automatic checks
   (iterative convergence, y+ band, stagnation Cp, force balance between the integrated surface pressure and
   SU2's own monitor); Cp, pressure, y+ and wall shear on the body; report (HTML + PDF).
   The **3D flow** group shows the air around the body from the volume result (read once per study): *Cut
   planes* (speed, Cp or vorticity on the vertical and horizontal planes through the axis and on a cross
   plane), *Streamlines* (seeded ahead of the nose and behind the base), *Vortex cores* (Q criterion, weak /
   medium / strong) and *Swirl* (in-plane velocity arrows on a cross section). The **station slider** (0 %
   nose to 100 % base) moves the cross plane and the swirl section: all 101 stations are computed once
   (about 10 s each kind) and sliding then updates at once. Two more sliders move the planes along the flow
   away from the body axis: *Vertical plane, sideways* and *Horizontal plane, up / down* (middle = through
   the axis, the label shows the distance in mm, reach a little beyond the fin tips). These planes are cut
   from the volume while you slide; on a half model the side that was not meshed shows the mirror image. *Arrow size* (x0.25 to x4) and *Arrow spacing*
   set the swirl arrows; *Detail fine* resamples planes on a fine grid with isolines (smoother, not more
   accurate than the CFD mesh). Half models are mirrored for display.
   *Load saved results* reads the result of the selected study from its run folder. When that folder has none
   (a new, untitled project) or its result is already shown, it asks for a folder: one run folder, or a
   results folder with one run per flow model inside (`inviscid`, `resolved`, `wallfunction`, as the batch
   runner writes them). Every run comes in as a study of its own with its settings (`study.json` in the run
   folder), so contours, cut planes, streamlines and swirl work without the original project.
   A project file can hold any number of finished runs: `Solve Sweep 2026-11-13.skycae.json` (made by
   `sweep_2026-11-13\make_sweep_project.py`) opens all solves of the November sweep at once.
   *Add as structural load case* creates a load case whose load is this study's pressure field: when the case
   is solved, every exterior element face of the active parts takes the gauge pressure of the nearest flow
   surface cells (area-weighted, mirrored for half models, interfaces and faces farther than a few flow cells
   excluded), and the log prints the mapped force against the flow's pressure force. Add the acceleration
   and other loads to that case under Structure > Load cases; a *Scale* on the load covers margins or another
   speed (pressure scales with speed squared).

**Help for users without an aerodynamics or CFD background (since 1.1.9).** *Help > Flow guide* (F1) opens ten
plain-language pages: start here (which flow model for which question), speed and compressibility, inviscid or
with friction, y+ and the boundary layer, wall functions, angle of attack, mesh, domain and half model, running
and convergence, reading the results. The ⓘ lines in the set-up and results pages open the page that belongs to
the controls next to them. The box on top of every page holds the notices for the study that is selected: how it
will be calculated (blue), what is worth knowing (grey) and what may mislead (amber, for example wall functions,
an inviscid solve beyond 12°, a target y+ above 3). The same notices stand under the set-up page, in the window
*How this study will be calculated* that opens before every run (untick it there, switch it back on under
*Help > Explain every flow run before it starts*), and in the run log, also of batch runs.
**Compressible flow**: from Mach 0.3 on (about 102 m/s at sea level, whether entered as speed or as Mach number)
the flow is calculated as compressible. The line under the Mach field says which one applies, and the result
checks of a compressible solve carry a *local speed* line: the largest local Mach number on the body and the
area that is faster than sound. *Target y+* and *Layer growth* of the resolved boundary layer are in the set-up
page (2 and 1.3 as before; 1 and 1.2 for a look at the boundary layer itself).

Templates: Mach < 0.3 incompressible (velocity inlet, pressure outlet, far field), 0.3 to 0.7 compressible
(Roe upwind flux, second order, Venkatakrishnan limiter 0.05, Sutherland viscosity; since 1.1.9), 0.7 to 1.3
the same scheme with the usual transonic caveats (treat results as an envelope over several Mach points),
above that not checked. Until 1.1.8 the compressible template wrote the central JST scheme, which had never
been run: on the rocket MK07-MACH at Mach 0.303 it gave 13 % less normal force than the incompressible solves
of the same case, the Roe setting agrees with them within the scatter of repeats (2026-12-13, 18 inviscid
solves at 103 / 150 / 210 m/s). **Results above Mach 0.3 from 1.1.8 or older should be solved again.** The
resolved-wall start above Mach 0.3 asked for the incompressible FDS flux and could not run; it is a
first-order Roe stage now (`tests\cfd_compressible_smoke.py`). Compressible solves with a resolved wall run
but are not checked against a reference yet. Wall functions keep the wall cells in the
y+ 30 to 300 band; the presets refine the wake and far field, since the wall size is pinned by y+ at low
Reynolds numbers. The wake box is sized from the body length (coarse L/25, medium L/40, fine L/60), never
below a few wall cells: at 100 m/s the wall cells are under a millimetre, and a wake box at that size made
58 million cells out of an 8 million estimate. The cell estimate shown by the preview now includes the wake
box, and a volume mesh that fails is retried with the Delaunay mesher and otherwise reported with gmsh's
reason. Micron-size STEP edges (tangent fillets, Inventor leftovers) give sliver tets that make SU2 produce
NaN at the first iteration: mesh edges shorter than 5 % of the wall cell are collapsed after meshing, the
remaining sliver count is logged, and a mesh with a cell below quality 1e-4 is refused with the spot to
fix in the CAD. The flow axis must be the body's long axis for a slender body (the preview warns), and a
half model is only taken as one when the cut face is on a global plane with nothing beyond it. A body with
thin internal gaps (a hollow skin open at the back, with parts inside) shows up as cells with all four nodes
on the wall; the mesher refuses it, because SU2's wall functions divide by zero in such gaps (NaN at the
first iteration, seen on the MK06 skin: 100,915 such cells) and the mesh is wasted inside. Validation: `tools\cfd_cube_run.py` (cube, handbook Cd 1.05 on the frontal area; the coarse
preset converges to 0.99 on three different meshes, with and without wall functions), `tools\cfd_cube_variants.py`
(numerics experiments), `tools\cfd_plate_run.py` (skin friction against the flat-plate formula),
`tools\cfd_fem_cube_test.py` (pressure mapping and CalculiX reaction), `tests\cfd_ui_smoke.py` (the whole flow
UI without a mouse).

Skin friction: on a 250 x 100 x 2 mm plate at 50 m/s (Re 8.6e5) the integrated wall shear was 0.350 N against
0.352 to 0.369 N from the flat-plate formulas (medium preset, 800 iterations). The same run's pressure field was
not converged (the sharp 2 mm leading edge makes the steady solution unstable), so a thin plate is a friction
check only, not a drag case. SU2 is vertex-centred: the first point off the wall is the first interior node,
about 1.2 wall-cell edge lengths out, which the wall-size rule uses.

Trust only runs whose convergence check passes. One cube mesh out of four made SU2 stall at a plateau
(residual down 1.7 orders instead of 4, the adaptive CFL bouncing between its floor and ceiling, drag drifting
to 1.5): the check reports "not converged" and the number is meaningless. Re-mesh (a slightly different mesh
converged) or lower the CFL in the study's numerics. A fixed CFL without adaptation diverged on the cube;
leave the adaptation on.

The body must be one filled solid of the outer skin. Loading an assembly STEP (a hollow tube with its internals)
lets the air be meshed inside the rocket around every part: the DH06 assembly gave 79 million cells, 120 GB, and
SU2 died before the first iteration. The preview now warns when the solids fuse into several bodies, when the body
has hundreds of faces, or when it is a thin shell, and the mesher refuses a mesh that would not fit the machine's
memory (1.5 GB per million cells, 80 % of the RAM; about 17 million cells on 32 GB). Higher speed means smaller
wall cells (y+ 300 at 100 m/s on a 0.7 m body is 0.75 mm wall cells, about 15 million cells for the full body):
use a half model, and set the wall cell size by hand (2 mm gives about 3 million cells; the y+ check will say the
friction is extrapolated, the windward pressures stay good).

What it cannot do: unsteady flow (shedding loads), rotor wakes, propeller slipstream, internal flow (no inlet /
outlet markers on the body yet), prism boundary layers (y+ 1), heating, two-way fluid-structure coupling.
Note that SU2's incompressible solver writes non-dimensional volume fields; the app scales them back.

Long runs without a window (same run folders, the app loads the results afterwards):

```powershell
.venv\Scripts\python -m cfd.batch project.skycae.json "flow 1" --ranks 8
```

Batch (no clicks: mesh, solve every load case, write the report, exit; exit code 0 on success):

```powershell
.\run.cmd project.cfem.json --batch
```

For large models use the headless runner instead, which has no window at all (the 3D window has crashed
in Windows' graphics driver next to a solver using most of the memory) and keeps the solver to the thread
count you give it:

```powershell
.venv\Scripts\python -m cfem.batch project.cfem.json --threads 8 --timeout 1500
```

Meshes are cached next to the STEP as `<name>.mesh.npz`; the app, the batch mode and the runner all reuse the
cache while the STEP file and the mesh settings are unchanged, so a saved project of a big assembly opens in
seconds. Results of a run are kept as `.frd`/`.dat` in `runs\<name>`; **Results > Load saved results** reads
them back into the 3D view for the current mesh, e.g. after a headless run or in a later session.

The solver runner stops CalculiX as soon as its committed memory exceeds what was available when the solve
started (at most 90 % of the machine) and says how much it asked for, instead of letting it swap for hours. Its
full output goes to `<case>.ccx.log` in the run folder while it runs.

Nodes of a fixed constraint that also lie on a bonded face (the edge between a lug's fixed end face and its
bonded base) are left out of the fixed set: a node that is both fixed and tied hands the tied part's load
straight to the ground, bypassing the part, and CalculiX leaves that share out of the reaction totals.

Check every big assembly against statics: the reaction totals must equal mass x acceleration, and the moment
of the reactions must balance the load (tools\compare_statics.py for two supports). Bodies that only stand for a
mass (a parachute pack, a payload, an electronics block) are best unticked and replaced by their mass on the walls
they touch (tools\dummies_to_masses.py): a soft dummy bonded into a tube adds dozens of joints and no strength.

Interface detection compares faces on a coarse surface sampling. The quick distance pre-filter uses all
sample points; only the exact projection test uses at most 150 per face. (Before, a small face lying flat on
a big one, such as a lug on a tube, could be missed because the big face's 150 points were too sparse.)

Bonded interfaces (and glue/weld fasteners) are written as explicit `*EQUATION` constraints, not as CalculiX
`*TIE`, after the gaps between the faces are closed:

1. Every slave node that faces its master (projection inside a master element face, within the free-gap search
   tolerance) is moved onto the curved master surface, parts in dependency order (masters first); the move fades
   out over a few millimetres inside the part, nodes on fixed faces stay, and the move is halved where an element
   would fold (`cfem/gapclose.py`). The moved coordinates are used for the deck only.
2. Each moved node gets u_slave = sum N_i u_master_i per direction with the quadratic shape functions of the master
   face at its projection; only nodes within 0.02 mm of their master are tied.

Why: a tie across an offset (a design clearance, or a slave node against the chords of a curved master) cannot
rotate with the parts it joins, so it acts like a rotational spring to the ground. On DH06 a 10 N load at the nose
tip reached the supports as if it acted 340 mm further aft and the two lug reactions came out swapped; CalculiX's
own `*TIE` kept doing it on the curved nose faces even with the gaps closed. With the equations the support
moment balances to 0.5 % and the lug reactions match the hand statics. Untick Solve > Contact settings > "Close
bonded gaps" (`contact.close_gaps`) to get the plain `*TIE` back. The slave side is the softer part, then the lower tag.

Every mesh, generated or loaded from the cache, passes through an element repair before it is used: tets that
have no volume are dropped and curved elements folded by their mid-edge nodes (small cylinders meshed coarsely;
CalculiX would stop with "nonpositive jacobian") get straight edges, the log says how many. A cache saved before
the repair existed is repaired on loading and saved again.

Solver memory (Solve > Solver): PaStiX stores the complete LU factor, and on the DH06 assembly that was 40 GB
per million degrees of freedom (a single chunky part needs far less), so on a 32 GB machine it is for models
below about 0.7 million DOF. "Direct, less memory (SPOOLES)" uses symmetric storage, about half of that, and
is slower; "Iterative" needs a few GB regardless of size but may stagnate on badly conditioned assemblies.
Close other heavy programs for big solves and prefer a coarser global mesh with per-part refinement over a
globally fine one. Point masses and face loads are applied as statically equivalent nodal forces (the force
distribution of a distributing coupling, resultant force and moment preserved), not as CalculiX couplings:
those make one surface node depend on every other node of the surface and inflate the factorisation.

Rebuild the standalone app after code changes with `.\build.ps1` (about 3 minutes; intermediate files go to the
temp folder). Analyses are written to a `runs\<step name>` folder next to the executable (or `runs\` in the source
tree); `runs\` also keeps the geometry caches (`*.cfem-cache`) that make reopening a big STEP fast.

The app writes `runs\cfem.log` (next to the executable, or in the source tree) with everything the log pane shows
plus any Python traceback. For a build that also opens a console window, set `$env:CFEM_CONSOLE = "1"` before
running `build.ps1`.

## Workflow

1. **File > Open STEP** — every solid becomes a part, a coarse mesh is generated so faces can be picked.
2. **Parts** — assign a material to every part (library button edits or extends the library), target safety factor,
   optional per-part mesh size, untick parts that should be ignored. "Guess materials from names" matches CAD part names.
3. **Mesh** — global max/min element size, nodes per curvature circle, Generate. Quadratic tetrahedra always.
4. **Interfaces** — set the free gap (parts closer than this are treated as touching; a 0.1 mm CAD gap is often a
   press fit after printing), Detect. Each detected pair shows gap (negative = interference) and overlap.
   Classify each as bonded, contact or ignore. Selecting a row highlights both faces in the 3D view.
5. **Constraints** — add, choose the type (fixed or resting), fixed DOF or friction, Pick faces, click faces in the
   3D view (click again to remove). See "Fixed constraints and resting supports" below.
6. **Point masses** — mass, location, attached faces. Represent batteries, motors, electronics.
7. **Fasteners** — a joint between face A of one part and face B of another. Screws, bolts, wood screws, rivets and
   pins are stiff connectors (node-to-node springs over the face footprint); the tool reports axial and shear force
   per fastener against allowables (presets for M3 to M12, inserts, wood screws, rivets, pins). Glue and weld tie the
   faces and report mean normal and shear stress against allowable stresses. Set the interface between the same faces
   to "ignore" (analysis 1) or "contact" (analysis 2) so the fastener, not a tie, carries the load.
8. **Load cases** — acceleration field (direction, amplitude in g, optional +1 g down; the Total column shows the
   resulting g vector), the analysis type, plus per-case loads on faces: a force (magnitude in N and a direction),
   a mass in kg (force = mass x case acceleration, or mass x |acceleration| along a direction you set) or a pressure
   in MPa (normal to the face, or a uniform traction along a direction you set, force = pressure x face area).
   Point masses can likewise follow the case acceleration or a fixed direction. Force and mass loads act through
   the face centre unless you give a location; the distributing coupling spreads them as a uniform traction, with
   a linearly varying part when the location is off-centre.

   The analysis type is chosen per load case (Help > Analysis types has the same text as the tooltips):
   * **1 · Linear static, tied interfaces** — small-strain linear elasticity, one direct solve. Every recognised
     interface, bonded or contact, is a tie constraint (multi-point constraints binding one face to the other), so
     joints cannot open or slide. Always solvable, seconds to minutes; overestimates joint stiffness. First sweep,
     part stresses, load paths.
   * **2 · Nonlinear static, frictional contact** — interfaces marked "contact" become surface-to-surface penalty
     contact with Coulomb friction; the load is applied in increments, each iterated to equilibrium
     (Newton-Raphson). Joints can open and slide and carry load only in compression; bonded interfaces stay tied.
     Minutes to hours, convergence not guaranteed (Solve > Contact settings). Press fits, bayonets, parts held by
     friction, fastener forces when flanges may gap.
9. **Solve** — threads, contact settings (defaults validated), Run all. A progress window shows the solver log and
   elapsed time and can cancel the run.
10. **Results** — every solve is kept as a run, so change a parameter, solve again and compare. Pick run, load case and
    scalar, deformation scale, per-part and per-fastener tables with OK / TEST / FAIL, toggle the 3D results off to go
    back to the setup view, Create report.

Every control shows an explainer when the cursor has been on it for 3 seconds (small hand movements do not reset
the timer), or at once as a small window at the cursor on a right-click. Help > Tooltips lists all of them, searchable. A new project starts with one load case, plain 1 g gravity along the down direction. Fixed constraints
(blue faces), resting supports (cyan faces), point masses (orange), loads (red arrows, green masses, pink pressure
faces) and the acceleration vector (magenta arrow) are drawn in the 3D view in both the setup and the results view;
View > Show constraints and loads, or the checkbox of the same name in Results, toggles them.

## Fixed constraints and resting supports

A **fixed** constraint is a displacement constraint and bilateral: a face fixed in Z can neither lift nor sink, and
it transmits tension as well as compression, like glue in that direction. Use it where the part is bolted, glued or
clamped.

A **resting** support is compression-only, for a part that merely stands or lies on a table, floor or fixture. The
writer generates a rigid ground under each picked face (the face's own triangles, extruded away from the part into
one layer of quadratic wedge elements with every node fixed) and joins face and ground by surface-to-surface
penalty contact with Coulomb friction (the Friction field; the stiffness and the other settings are the Contact
settings in Solve). The part can press on the ground, lift off and rock, but not sink into it, and it is held in
the plane of the support by friction alone: a part that would slide away shows up as "moved like a free body".
Any load case with a resting support is solved as analysis type 2 (nonlinear static, frictional contact), whatever
type the case is set to; interfaces marked "contact" then act as contact too, and the log says so. The reaction of
a resting support is the contact force on its ground, listed by constraint name in Results and in the report's
reactions row; a lifted face reports zero. Expect a contact pressure that is not uniform even under a centred load
when friction is on: the ground restrains the Poisson expansion of the part, so the pressure dips below the mean in
the middle of the face and peaks at its edges (16 % dip on the benchmark block with μ 0.3); the integral is exact.
Such a solve takes minutes rather than seconds (six increments on the benchmark, the first one needing most of the
iterations while the contact state settles).

Save the set-up with **File > Save project** (`*.cfem.json`, next to the STEP). It stores everything except the mesh.

## Big assemblies: simplify first

Full product assemblies with hundreds of screws, cables and vendor models (a 124 MB Inventor export with 1083
solids imports in 4 to 7 minutes and is not meshable as a whole) are reduced with a standalone tool that leaves the
app untouched:

```bash
.venv\Scripts\python tools\simplify_step.py "runs\DH06-00133-V1.stp"
```

It writes `<name>_simplified.stp` next to the input with only the structural bodies (names preserved) and a
`<name>_simplified.report.json` listing every removed body with class, centroid and volume, plus point-mass
candidates grouped by sub-assembly. Rules: fasteners (ISO, DIN, ruthex, GE-M studs ...), cables (Kabelbaum),
electronics (PCB, CM5, cameras, Matek, Molex ...), motors, bare vendor codes and bodies below `--min-volume` (50 mm³)
are dropped, as are connectors, pyrotechnics, foam and bodies without any name (in Inventor exports those are the
cable-harness segments). In-house drawing numbers (DH..-.....) are never dropped as tiny or as vendor codes.
Override with `--keep REGEX` / `--drop REGEX` over the assembly path, `--keep-motor`, `--keep-electronics`,
`--keep-unnamed`, and preview with `--dry-run`. `--box REGEX` replaces matching bodies by their bounding box, a
crude stand-in for parts whose CAD export cannot be meshed at all (duplicate face patches). It only helps when the
neighbours touch the part's outer faces; parts seated in its holes or pockets end up inside the box and stay
unconnected. Fixing the part in CAD and re-exporting is the real remedy; the report marks boxed parts. The 124 MB example reduces to 46 solids and 24 MB in about 4.5 min,
nearly all of it the import of the original.

Then turn the report into a ready project:

```bash
.venv\Scripts\python tools\project_from_report.py "runs\DH06-00133-V1_simplified.stp" --detect
```

It writes `<name>_simplified.cfem.json` with every part, point masses for the removed items (mass = volume x a
typical density, named "est.": correct them in the Point masses panel), small unnamed bodies lumped per 50 mm
height slice, detected interfaces (bonded), a 1 g and a 5 g load case, and parts that touch nothing unticked.
Constraints are yours to pick.

Parts whose surface is not clean enough for the mesher (sliver faces, 0.1 mm features) are re-meshed automatically
on their own, in a second gmsh model built from the same file, with a 0.05 mm minimum element size, then the
Frontal algorithm, then half their element size; the rest of the assembly keeps its mesh. A part can also be given
its own minimum size up front (`mesh_size_min` on the part in the project file, in metres; no UI field yet), which
sends it down the same separate path, e.g. 2 mm elements with a 0.05 mm minimum for a housing with a 0.08 mm sliver.
If a part still fails after all passes it is left out of the mesh and unticked, with a warning in the log and a
message box, so the rest of the assembly can still be analysed; point masses or loads attached only to such a part
are skipped with a warning. Remove the sliver feature in CAD and re-export to bring the part back.
Imports heal degenerate and tiny faces at 1 µm but deliberately not small edges, which breaks some Inventor parts.

## Many-part assemblies: ties and safety nets

Bonded interfaces are CalculiX ties. With hundreds of ties the dependent side is always the part with the lower
number, which keeps the chain of tie equations free of cycles (otherwise CalculiX's MPC cascade can loop forever).
Parts that nothing connects to a constraint are refused before the solve with their names. A part whose ties found
no partner nodes in the mesh (too small, or outside the position tolerance) cannot be seen in advance; after the
solve it shows up with an absurd displacement and the run reports it as "moved like a free body": untick it, raise
the free gap or add a fastener. Soft grounding springs on every part (`ground_springs` in the project's contact
settings) would make such a part move a controlled ten times its size instead, but they slow the direct solver
dramatically on big models (3 h instead of 3 min at 2.2 M DOF), so they are off by default.

## What the status means

* **SF** = strength / demand. Ductile materials: yield / von Mises. Brittle materials (printed plastics, resins,
  composites, wood): tensile strength / max principal stress.
* **FAIL**: SF below the part's target.
* **TEST**: the stress exceeds the weak-direction (cross-layer, transverse, across-grain) strength but not the
  strong-direction strength. The part only survives if the layers or fibres are favourably oriented at that spot.
  Do a destructive test there, or re-orient the print.
* Interface forces in the report give the normal (tension positive) and shear force transmitted through each
  interface. For screws, compare with pull-out and shear allowables from tests.

## Validation (benchmarks/)

| Case | Check | Error |
|---|---|---|
| Cantilever, self weight 50 g | tip deflection vs beam theory | -0.7 % |
| | bending stress at 0.1 L | -0.3 % |
| Cantilever + 1 kg tip mass | tip deflection | -0.5 % |
| | bending stress at 0.1 L | -0.2 % |
| Two-part beam, touching / 0.1 mm gap / 0.1 mm press fit, bonded | tip deflection | -0.7 % each |
| Stacked blocks, friction contact, 10 g down + 2 g lateral | converges, no slip, reaction balance | pass |
| Cantilever, 100 N face force at tip | tip deflection | -0.5 % |
| Cantilever, pressure on top face | tip deflection | -0.7 % |
| Block hanging on 4 bolts, 10 g up + 3 g lateral | axial and shear force per bolt | 0.0 % |
| Block glued, same load | mean normal and shear stress | +4 % |
| Block on a frictionless resting support, centred 100 N + 1 g | ground reaction vs load; contact pressure uniform | 0.00 %; -0.02 % mean, 0.3 % max |
| Block on a resting support (μ 0.3), 100 N at 35 of 40 mm | reaction vs load and its line of action; far edge lifts (0.06–0.12 µm gap, zero pressure) | 0.00 %; 34.87 vs 34.87 mm |

Reaction sums are reported by CalculiX net of the gravity lumped on the constrained nodes, so they read 0.2 to 2 %
low. This is a reporting convention, not a load loss.

Run them with:

```powershell
.venv\Scripts\python benchmarks\cantilever.py
.venv\Scripts\python benchmarks\two_part.py
.venv\Scripts\python benchmarks\loads_fasteners.py
.venv\Scripts\python benchmarks\resting_support.py
.venv\Scripts\python benchmarks\real_assembly.py "runs\press entwurf.step" --size 6
.venv\Scripts\python tests\test_free_bodies.py
.venv\Scripts\python tests\ui_smoke.py
```

The contact defaults (surface-to-surface, stiffness factor 10, stick slope 0.1) come from a parameter sweep on the
stacked-block case; they are the only variants that converged within a minute.

## Folder layout

```
C-FEM.lnk          one-click start of the standalone app
run.cmd            start from source; build.ps1 rebuilds dist\; cfem.spec is the PyInstaller recipe
cfem\              the application (see ARCHITECTURE.md)
solver\ccx\        CalculiX 2.23 executables
benchmarks\        validation cases with analytic answers
tests\             GUI smoke test and free-body test
tools\             STEP simplifier and project generator for big assemblies
dist\C-FEM\        the standalone app (built)
runs\              your STEP files, projects, results, caches
.venv\             Python environment
```

## Limits

Linear elastic, small deformation, isotropic effective properties. No plasticity, buckling, fatigue, thermal or
dynamic transient. Printed parts are homogeneous solids; layer orientation is a screening flag only. Screws are
solids without threads or preload. Stress at sharp re-entrant corners and constraint edges is mesh dependent.

## Licences

gmsh (GPL), CalculiX (GPL), pyvista/VTK (BSD), PySide6 (LGPL), numpy/scipy (BSD). Fine for internal use;
distributing the tool outside the company would have to respect the GPL.
