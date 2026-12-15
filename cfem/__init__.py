"""C-FEM: licence-free assembly FEM built on gmsh and CalculiX."""

__version__ = "1.1.9"      # 2026-12-13: compressible flow (Mach 0.3 and above) with the Roe upwind setting that passed
                           # the check (JST gave 13 % too little normal force), also for the resolved-wall start; the
                           # program says when a study is calculated as compressible; flow guide (Help, F1) with
                           # plain-language pages, notices per study, a window before every run; target y+ and
                           # layer growth in the set-up; 'local speed' check of compressible results
# 1.1.8, 2026-11-19: a new flow study starts with the settings of the reference solves: SST with the boundary layer
#                    resolved by prism layers (wall functions off) and edge refinement 1/2
# 1.1.7, 2026-11-18: flow mesh refinement in the flow set-up: "Edge refinement" (sharp and curved edges, automatic)
#                    and "Painted faces" (click faces, cells at 1/n of the wall size); the flow verdict names force swings
# 1.1.6, 2026-11-16: flow colour scale with two band handles (everything outside the band is hidden),
#                    streamline count slider
# 1.1.5, 2026-11-16: flow-only projects open with the body in view, "Load saved results" follows a folder
#                    of copied json files to the full result
# 1.1.4, 2026-11-16: centre of pressure and normal force in the flow results table and report
# 1.1.3, 2026-11-16: "Load saved results" of the flow study opens any results folder (runs of the batch runner or of
#                    another project), study.json saved next to every flow result, sliders for the two long cut planes
# 1.1.2, 2026-11-12: multi-solid body join that failed silently, message boxes that stayed empty,
#                    leak guards (closed body surface at preview, volume balance after meshing)
