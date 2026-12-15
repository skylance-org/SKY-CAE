"""Writes C:\\SKY-CAE\\SKY-CAE_report_index.xlsx: every study report in the CAE folder, why it matters, what it compares, its
main result and where it lies (user, 2026-12-13: "There are many reports now. Make an Excel in the CAE folder").

    python tools\\report_index.py

Add a report: one R(...) line below, then run again. The script stops if a listed file does not exist and lists PDFs of the
study folders that are not in the table."""
import datetime as dt
import re
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "SKY-CAE_report_index.xlsx"
ROWS = []


def R(topic, name, date, status, why, what, result, path, note=""):
    ROWS.append(dict(topic=topic, name=name, date=date, status=status, why=why, what=what, result=result, path=path, note=note))


D = dt.date
A, B, C, E, M = "MK07-MACH (the design to be flown)", "MK07 concept selection, MK07 against MK06", "MK06", "Method", "New motor: MK06"

# ------------------------------------------------------------------------------------------------ MK07-MACH
R(A, "MK07-MACH with the new motor: launch and top speed, issue 2", D(2026, 12, 13), "current",
  "The report on the new motor (214 N s, top speed 210 m/s): says whether the launch from the 1.3 m ramp is safe and what Mach 0.62 changes for "
  "stability, control and loads.",
  "Launch simulation with the thrust curve (900 g, ramp at 45°): wind, thrust line off the axis, centre of gravity tolerance, ramp length. "
  "18 compressible solves at 103, 150 and 210 m/s against the solves at 100 m/s.",
  "Stable from the ramp end on; wind up to 8 m/s is harmless. The risk is the thrust line: 0.5° off flattens the flight path from 35° to 7-16°. "
  "The speed leaves the centre of pressure within ±0.2 D; inviscid margin at top speed +1.0 to +1.2 D. Command moments grow with the dynamic "
  "pressure (4.4 times that at 100 m/s).",
  r"MK07\MK07-MACH_new_motor_launch_and_top_speed_2026-12-13_issue2.pdf",
  "Replaces the two issues below. Its unfavourable aerodynamic curve is too cautious at small angles: see 'New motor: MK06 against MK07-MACH' "
  "of 14 December (solves with friction at 3 and 6°).")
R(A, "MK07-MACH with the new motor: launch and top speed, first issue", D(2026, 12, 13), "superseded",
  "Same content as issue 2.", "As issue 2.", "As issue 2. Figure 4 was hard to read; issue 2 redraws it and explains the point at 3°.",
  r"MK07\MK07-MACH_new_motor_launch_and_top_speed_2026-12-13.pdf", "Use issue 2.")
R(A, "MK07-MACH with the new motor: launch (before the top-speed solves)", D(2026, 12, 13), "superseded",
  "First answer on the launch with the new motor, written before any solve above 100 m/s.",
  "The launch simulation only; the top-speed part is an estimate.", "Launch part as in issue 2. The top-speed estimates were replaced by solves.",
  r"MK07\MK07-MACH_launch_new_motor_2026-12-13.pdf", "Use issue 2.")
R(A, "MK07-MACH rolled 45° about its axis", D(2026, 12, 12), "current",
  "The rocket does not always fly with two fins in the plane of the wind. The attitude with the wind between two fins is the less stable one, and "
  "its curve is the 'unfavourable' one of the launch simulation.",
  "Ten inviscid solves at 45° roll (clean at 6, 12, 20°; four flaps at 10 and 20°) against all solves at 0° roll, and one pair with friction at 20°. "
  "Normal force, centre of pressure, control moment, roll moment the rocket makes by itself.",
  "Rolled, the rocket carries 4 / 16 / 23 % less normal force at 6 / 12 / 20° and its centre of pressure lies 7 to 12 mm further forward; it stays "
  "stable with 0.30 to 0.53 D at launch. A four-flap command gives 1.26 to 1.55 times the two-flap command. Between the attitudes the rocket rolls "
  "towards 0° roll (73 N mm at 12° with 5° sideslip).",
  r"MK07\MK07-MACH_roll45_2026-12-12.pdf", "Replaces the version of 9 December.")
R(A, "MK07-MACH rolled 45° about its axis, first version", D(2026, 12, 9), "superseded",
  "As the version of 12 December, without the solves with friction.", "The ten inviscid solves only.", "As the version of 12 December.",
  r"MK07\MK07-MACH_roll45_2026-12-09.pdf", "Use the version of 12 December.")
R(A, "MK07-MACH as printed: strakes 6 mm thick all the way", D(2026, 12, 4), "current",
  "Decides whether the printed rocket has to be drawn and printed again: the print is 6 mm thick everywhere, the solved design narrows the strakes "
  "to 3 mm.",
  "8 inviscid solves of the printed shape against 12 solves of the design: stability, control moment, hinge moment, axial force.",
  "Keep the print. Stability and control are the same within the scatter of the solves. The blunt front edges of the strakes cost 0.4 to 0.8 N of "
  "drag at 100 m/s (sand a chamfer). 40 cm³ more material, centred at the centre of gravity.",
  r"MK07\MK07-MACH_print_6mm_vs_design_2026-12-04.pdf")
R(A, "Tip fences A and C on MK07-MACH", D(2026, 11, 25), "current",
  "Records why MK07-MACH flies without fences on its flaps.",
  "Ten inviscid solves at 100 m/s: no fence, fence A, fence C; clean at 6°, 10° pitch command at 0° and 6°.",
  "The solves do not separate A from C. Both add control moment and stability alike, so the angle a command can hold does not grow.",
  r"MK07\fences\MK07-MACH_tip_fence_A_vs_C.pdf", "Replaces the interim issue.")
R(A, "Flap fence 10 mm inboard of the tip on MK07-MACH", D(2026, 11, 25), "current",
  "The fence had to move inboard for space reasons: does it still do anything?",
  "Inviscid solves at 100 m/s: inboard fence against tip fence A and no fence; clean at 6°, 10° command at 6° and 0°.",
  "Moved inboard, the fence has no effect (margin 0.51 D with and without it; 0.65 D with tip fence A). Decision: no fences.",
  r"MK07\fences\MK07-MACH_inboard_fence_vs_tip_fence_A.pdf")
R(A, "Tip fences A and C on MK07-MACH, interim", D(2026, 11, 25), "superseded",
  "Interim state with six of nine solves.", "As the final comparison.", "As the final comparison.",
  r"MK07\fences\MK07-MACH_tip_fence_A_vs_C_interim.pdf", "Use the final comparison.")

# ------------------------------------------------------------------------------------------------ concept selection
R(B, "MK07 design paper: selection of the airframe concept and expected limits of MK07-MACH (final)", D(2026, 11, 26), "current",
  "The reference document of the design freeze: how the airframe was selected, what MK07-MACH is expected to do, and what an analysis with friction "
  "still has to deliver. It fixes the centres of gravity used since: 396 mm at ignition, 368 mm at burnout, 0.8 kg.",
  "86 solves of nine variants of MK06 and MK07 at 100 m/s (82 inviscid, 4 with friction), all judged against MK06 with the same settings.",
  "Selected: MK07-MACH without fences. A 10° pitch command gives a moment of 3.11 against 1.99 on MK06, with 1.1 N on a control surface instead of "
  "4.1 N. Margin at 6°: 0.36 to 0.57 D at launch, 1.01 D at burnout (MK06: -0.33 to -0.24 and 0.28). MK07-MACH turns with 72 to 80 % of the "
  "normal force of MK06 for the same command.",
  r"MK07\MK07_design_paper_final_2026-11-26.pdf", "Replaces the two drafts.")
R(B, "MK07 design paper (copy without date in the name)", D(2026, 11, 26), "duplicate",
  "Same file content as the final design paper.", "-", "-", r"MK07\MK07_design_paper.pdf", "Identical text to the final paper.")
R(B, "MK07 design paper, draft 2", D(2026, 11, 25), "superseded", "Draft of the design paper (64 solves).", "-", "-",
  r"MK07\MK07_design_paper_draft2_2026-11-25.pdf", "Use the final paper.")
R(B, "MK07 design paper, draft 1", D(2026, 11, 25), "superseded", "Draft of the design paper (63 solves).", "-", "-",
  r"MK07\MK07_design_paper_draft_2026-11-25.pdf", "Use the final paper.")
R(B, "MK07 against MK06: update after the MK06 solves of 1 and 2 December", D(2026, 12, 2), "current",
  "Says which numbers of the November comparisons still stand after MK06 was solved again on a finer mesh and with friction.",
  "28 new MK06 solves (23 inviscid, 5 with friction) set against the comparison reports of November. No new MK07 solve.",
  "The stability result stands: MK06 is unstable at launch below about 10°, MK07-MACH is the more stable airframe at every angle. Two numbers are no "
  "longer like for like (MK07's 12 % more normal force and 56 % more control moment). Solves with friction end with a lopsided wake behind the "
  "base; whether MK07-MACH keeps its margin with friction is open.",
  r"MK07\MK07_vs_MK06_update_2026-12-02.pdf")
R(B, "MK07 against MK06: update (file dated 8 December)", D(2026, 12, 8), "duplicate",
  "Same text as the update of 2 December; only the date on the front page differs.", "-", "-", r"MK07\MK07_vs_MK06_update_2026-12-08.pdf",
  "Same text as the file of 2 December.")
R(B, "MK07-MACH: inviscid comparison with MK07 draft 1 and MK06 (corrected centre of gravity)", D(2026, 11, 24), "background",
  "The first look at the MK07-MACH body. Its forces, centres of pressure and hinge moments are still the basis of later reports.",
  "Eleven inviscid solves of MK07-MACH (clean at 0, 6, 12°; pitch commands 10 and 20°; roll command 10°) against MK07 draft 1 and MK06.",
  "Centre of pressure of MK07-MACH at 6°: 414 mm; MK06: 384 mm. The margins in this report use centres of gravity of 399 and 372 mm, which the "
  "design paper replaced (396 / 368 mm for both rockets): read forces and centres of pressure here, margins in the design paper.",
  r"MK07\MK07-MACH_inviscid_comparison_corrected_CG.pdf", "Margins replaced by the design paper.")
R(B, "MK07 draft 1: inviscid solves of the seven-case sweep (corrected centre of gravity)", D(2026, 11, 24), "background",
  "The first MK07 body with four trailing-edge flaps. Draft 1 is not the design any more.",
  "14 inviscid solves at 100 and 50 m/s: clean, pitch command, roll command.",
  "Centre of pressure 414 mm at 6° and 431 mm at 12°. Margins use a centre of gravity of 399 mm.",
  r"MK07\MK07_inviscid_report_corrected_CG.pdf", "Margins replaced by the design paper.")
R(B, "MK07 draft 1 against MK06: like-for-like comparison (corrected centres of gravity)", D(2026, 11, 24), "background",
  "The first like-for-like comparison of the two concepts.",
  "The same seven states, mesh and solver settings for MK07 draft 1 and MK06, inviscid, 100 m/s.",
  "The centre of pressure of MK07 lies 30 mm further aft than that of MK06 (414 against 384 mm at 6°). Margins use 399 and 372 mm.",
  r"MK07\MK07_vs_MK06_comparison_corrected_CG.pdf", "Margins replaced by the design paper.")
for f, n in (("MK07-MACH_inviscid_comparison.pdf", "MK07-MACH: inviscid comparison"), ("MK07_inviscid_report_corrected_CG.pdf", "MK07 draft 1: inviscid solves"),
             ("MK07_vs_MK06_comparison_corrected_CG.pdf", "MK07 draft 1 against MK06")):
    R(B, n + " (issue of the morning of 24 November)", D(2026, 11, 24), "superseded",
      "Issue with the centres of gravity 400 and 396 mm, corrected the same afternoon.", "-", "-", "MK07\\superseded_CG_400_396\\" + f,
      "Use the corrected_CG file in MK07.")
R(B, "MK07 draft 1: inviscid solves of the seven-case sweep, first issue", D(2026, 11, 19), "superseded",
  "First issue with an assumed centre of gravity of 325 mm.", "-", "-", r"MK07\MK07_inviscid_report.pdf", "Use the corrected_CG file.")
R(B, "MK07 draft 1 against MK06, first issue", D(2026, 11, 19), "superseded",
  "First issue with an assumed centre of gravity of 325 mm.", "-", "-", r"MK07\MK07_vs_MK06_comparison.pdf", "Use the corrected_CG file.")

# ------------------------------------------------------------------------------------------------ MK06
R(C, "Why MK06 is statically unstable at launch, how it would fly, and what would cure it", D(2026, 12, 2), "current",
  "The basis for every decision on flying MK06: it shows that the rocket is unstable in the first part of the burn, explains why, and lists cures.",
  "54 flow solves at 100 m/s (inviscid and with friction), a free-flight estimate with neutral fins, and design remedies.",
  "At launch the centre of pressure lies 15 to 27 mm ahead of the centre of gravity at 4°; the moment changes sign only at 9 to 12°. A disturbance "
  "doubles in 0.05 to 0.07 s at 100 m/s; the free rocket flies a curve with 4.6 to 6.7 g. At burnout it is stable with 0.01 to 0.32 D. Cures: 34 to "
  "67 g of nose ballast, larger base fins, or control fins out of the downwash. The control loop needs 2 to 4° of fin.",
  r"MK06\MK06_stability_paper_2026-12-02.pdf", "Old motor (100 m/s). New motor: see 'MK06 with the new motor: launch and stability'.")
R(C, "MK06 with base fins 24 mm high: inviscid report", D(2026, 12, 2), "current",
  "Tests one cure of the stability paper: base fins twice as high.",
  "MK06 with base fins of 24 mm against the rocket as drawn (12 mm): inviscid solves at 50 m/s, 6° and 21°, pitch command and roll command.",
  "The margin at launch at 6° rises from -0.34 D to -0.05 D (neutral), +0.51 D at burnout. Price: 24 % less roll moment and 28 % less pitch "
  "command moment.",
  r"MK06\base_fins_24\MK06_base_fins_24mm_inviscid_report_2026-12-02.pdf", "Read with its addendum.")
R(C, "MK06 with base fins 24 mm high: the solve with friction at 6° (addendum)", D(2026, 12, 2), "current",
  "Checks the inviscid result of the base-fin report with friction, boundary layer and base wake.",
  "One solve with the boundary layer resolved (first mesh point at y+ about 1) at 50 m/s and 6°.",
  "Normal force +4 % against inviscid, centre of pressure 391 mm (inviscid 393 mm): margin -0.11 D at launch, +0.45 D at burnout. Axial force "
  "coefficient 0.564, 1.70 N at 50 m/s.",
  r"MK06\base_fins_24\MK06_base_fins_24mm_resolved_addendum_2026-12-02.pdf")
R(C, "MK06 with grid fins V2: inviscid comparison with MK06", D(2026, 11, 25), "background",
  "Records why grid fins were dropped (decision of 25 November).",
  "MK06 with four grid fins in place of the plate control fins: clean at 0, 6, 12°, pitch commands 10 and 20°, against MK06, inviscid, 100 m/s.",
  "With grid fins the rocket loses its margin (-0.08 D against +0.24 D, centre of gravity 372 mm as given then) and the fins give about half the "
  "pitching moment. Only 28 % of the air that approaches a grid fin passes through it.",
  r"MK06\grid_v2\MK06-GRID-V2_inviscid_comparison.pdf", "Idea dropped. Uses the old centre of gravity of 372 mm.")
R(C, "MK05 and MK06 fin configurations: static stability, control-fin loads and axial force (solve sweep)", D(2026, 11, 19), "background",
  "The first large study and the reference for the method: it shows which flow model can be trusted (boundary layer resolved, not wall functions) "
  "and gives the loads of each control fin.",
  "MK05 against MK06 (and the variants MK06-NACA and MK06-Long) at 50 and 100 m/s: 37 solves in three flow models (inviscid, wall functions, "
  "boundary layer resolved).",
  "MK06 has the larger normal-force slope (0.315 against 0.281 per degree) and its centre of pressure lies further aft (389 against 378 mm). A "
  "deflected fin of MK06 carries the same lift as on MK05, but the base fin behind it works against it: 28 to 48 % less pitch moment. Moments "
  "about an assumed centre of gravity of 325 mm.",
  r"Solve_Sweep_2026-11-19_report.pdf", "Centre of gravity 325 mm assumed: use forces and loads, not margins.")

# ------------------------------------------------------------------------------------------------ method
R(E, "y+ and layer growth: what they are and what we set for the resolved MK06 solves", D(2026, 12, 2), "current",
  "Explains the two numbers that set the mesh of a solve with friction, for readers without CFD background.",
  "y+ (how close the first mesh point sits to the wall) and the layer growth, with the values used for MK06.",
  "y+ about 1 (first point 6.6 µm from the wall at 50 m/s) and growth 1.2 give 36 layers, 32 of them inside the boundary layer.",
  r"MK06\base_fins_24\Resolved_wall_yplus_growth_explainer.pdf", "The program's flow guide (F1, from version 1.1.9) covers the same ground.")

# ------------------------------------------------------------------------------------------------ to come
R(M, "MK06 with the new motor: launch and stability", D(2026, 12, 13), "current",
  "The warning for MK06 on the new motor (214 N s): the margin does not change, but the instability acts about four times harder and twice as "
  "fast. To read before MK06 flies this motor.",
  "Seven compressible solves of MK06 at 210 and 150 m/s against their partners at 100 m/s, and the launch from the 1.3 m ramp flown with the old "
  "motor (measured curve, test 4 of the G43 series) and the new motor, fins neutral, on four aerodynamic curves; MK07-MACH next to it.",
  "210 m/s leaves the centre of pressure within 4 mm of 100 m/s (9 mm forward at 2°). Destabilising moment at 4°: 0.20 to 0.35 N m against 0.05 "
  "to 0.08 N m; a small angle doubles in 55 to 73 ms instead of 112 to 139 ms; side load 6 to 8 g instead of 1.5 to 1.9 g; 1° of flap at top speed "
  "commands 9 to 11 g. Thrust line 0.25° off: ground with either motor, fins neutral; 0.1° is enough on two of four curves with the new motor.",
  r"MK06\MK06_new_motor_launch_and_stability_2026-12-13.pdf",
  "No control loop in the simulation. Old motor: one test of an inconsistent series. Scripts and project file in MK06\\new_motor.")
R(M, "New motor: MK06 against MK07-MACH", D(2026, 12, 14), "current",
  "The two rockets side by side on the new motor (214 N s): which airframe flies it without help from the control loop. Also the first solves of "
  "MK07-MACH with friction at the small angles it flies at.",
  "Stability margin, moment of the air along the flight, wind and thrust line off the axis (fins neutral), response to a pitch command and loads "
  "on the control surfaces at 210 m/s, for three aerodynamic curves of MK06 and four of MK07-MACH. Four new solves of MK07-MACH with friction at "
  "3 and 6°, at 0 and 45° roll, against their partners without friction.",
  "MK07-MACH: +0.7 to +1.0 D at ignition with friction as solved, at least +0.5 D if the lopsided wake of those solves is discounted; no "
  "difference between the roll attitudes. MK06: -0.3 to -0.7 D at 4 to 6°. Cross wind 3 m/s: 6 to 8 g on MK06, 0.3 g on MK07-MACH. Thrust line "
  "0.25° off: MK06 on the ground on two of three curves, MK07-MACH climbs at 25 to 28°. One degree of flap at top speed: 9 to 11 g on MK06, "
  "1.0 to 1.7 g on MK07-MACH.",
  r"MK07\MK06_vs_MK07-MACH_new_motor_2026-12-14.pdf",
  "No control loop in the simulation; mass and centre of gravity of MK06 assumed equal to MK07-MACH. The unfavourable curve of the launch "
  "report is superseded at small angles. The final data table of 14 December takes the lower margin of MK07-MACH (+0.5 D) and the unfavourable "
  "curve of MK06. Scripts in MK07\\vs_mk06_new_motor, solves and project file in MK07\\margin_resolved.")
R(M, "MK06 and MK07-MACH: final data table and centre of gravity, issue 2", D(2026, 12, 14), "current",
  "The one table of final values for both rockets, from the SU2 solves and the OpenFOAM solves of Lars, and the centre of gravity each rocket "
  "should have. Start here for any number of MK06 or MK07-MACH.",
  "Axial and normal force, centre of pressure, stability margin, pitch and roll command, loads and hinge moments of both rockets: final value, "
  "spread and the value of each source. Simulated flights on the new motor with a weight in the nose of MK06 (0 to 250 g) and with the centre of "
  "gravity of MK07-MACH moved (376 to 420 mm).",
  "The OpenFOAM solves carry no lopsided wake and agree with the SU2 values once the wake force is taken out: centre of pressure 363 to 373 mm "
  "(MK06) and 421 to 422 mm (MK07-MACH) at 3 to 6°. With 396 mm: MK06 -0.66 to -0.46 D, MK07-MACH +0.5 D. Recommended centre of gravity at "
  "ignition: MK06 345 mm (340 to 350), about 160 g in the nose cone; MK07-MACH 390 mm (384 to 396), not aft of 402 mm.",
  r"MK07\MK06_MK07-MACH_final_data_and_CG_2026-12-14_issue2.pdf",
  "Mass and centre of gravity of both rockets with the new motor are assumed, not weighed: the recommendation is a position, the weight follows "
  "from the rocket as weighed (Table 6). Below 6° only SU2 has solved. Lars's reports: Mk6_CFD_Bericht.pdf, Mk7_CFD_Bericht.pdf (10 December). "
  "Scripts in MK07\\final_table. Issue 2 adds where the pitch-command force acts (495 mm on MK06, 604 mm on MK07-MACH) and why that is neither "
  "the fin axis nor the centre of pressure; no number changed.")
R(M, "MK06 and MK07-MACH: final data table and centre of gravity, first issue", D(2026, 12, 14), "superseded",
  "Same content as issue 2.", "As issue 2.", "As issue 2, without the explanation of where the command force acts.",
  r"MK07\MK06_MK07-MACH_final_data_and_CG_2026-12-14.pdf", "Use issue 2.")
R(M, "MK06 and MK07-MACH: the short version (final numbers and centre of gravity on two pages)", D(2026, 12, 14), "current",
  "The two-page version of the final data table for a quick read: what to do with each rocket, the numbers that matter, the weight for MK06.",
  "One picture of both rockets with centre of gravity and the point where the air force acts; seven key numbers per rocket; outcome of the "
  "simulated launches per nose weight (MK06) and per centre of gravity (MK07-MACH); three steps to do.",
  "MK06: about 160 g in the nose, centre of gravity 345 mm (150 to 175 g; below 100 g it crashes, above 175 g it only gets slower). "
  "MK07-MACH: stable, build to 390 mm, never behind 402 mm.",
  r"MK07\MK06_MK07-MACH_final_data_and_CG_short_2026-12-14.pdf",
  "Same numbers as the full report, which holds the sources, the comparison of the two flow solutions and the limits. Script: "
  "MK07\\final_table\\short_report.py.")

QUESTIONS = [
    ("Is MK07-MACH safe to launch with the new motor, and what changes at 210 m/s?", "MK07-MACH with the new motor: launch and top speed, issue 2"),
    ("Why MK07-MACH, and why without fences?", "MK07 design paper: selection of the airframe concept and expected limits of MK07-MACH (final)"),
    ("What happens when MK07-MACH rolls?", "MK07-MACH rolled 45° about its axis"),
    ("Does the printed MK07-MACH have to be printed again?", "MK07-MACH as printed: strakes 6 mm thick all the way"),
    ("Is MK06 stable, and what would cure it?", "Why MK06 is statically unstable at launch, how it would fly, and what would cure it"),
    ("What do larger base fins do for MK06?", "MK06 with base fins 24 mm high: inviscid report"),
    ("Which numbers of the MK07 against MK06 comparisons still hold?", "MK07 against MK06: update after the MK06 solves of 1 and 2 December"),
    ("Can MK06 fly the new motor?", "MK06 with the new motor: launch and stability"),
    ("What are the final numbers of MK06 and MK07-MACH, and where should the centre of gravity be?", "MK06 and MK07-MACH: final data table and centre of gravity, issue 2"),
    ("MK06 or MK07-MACH on the new motor?", "New motor: MK06 against MK07-MACH"),
    ("Which flow model can I trust? What are y+ and wall functions?", "MK05 and MK06 fin configurations: static stability, control-fin loads and axial force (solve sweep)"),
    ("Why no grid fins?", "MK06 with grid fins V2: inviscid comparison with MK06"),
]
OTHER = [
    ("MK06 coefficients for the control model (table of all solved MK06 states)", r"MK06\control_model_request\MK06_coefficients_solved_final.csv",
     "Data table, not a report: the answer to the control-model request of 1 December."),
    ("Three-strake concept: results", r"3STRAKES\3STRAKES_results.txt", "There is no report of this study; the numbers are in this text file and in the design paper."),
    ("SKY-CAE manual", r"README.md", "How the program works; shipped with the program as 'Manual (README).md'."),
    ("Reports the program writes for a single solve", r"runs", "Each solved study can write its own report (folder 'report' in its run folder). They are not listed here."),
]

FONT = "Arial"
FILL = {"current": "E2F0D9", "background": "FFF2CC", "superseded": "EDEDED", "duplicate": "EDEDED", "to come": "DDEBF7"}
ORDER = {"current": 0, "to come": 1, "background": 2, "superseded": 3, "duplicate": 4}
thin = Side(style="thin", color="BFBFBF")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)


def lines(text, width) -> int:
    return max(1, sum(-(-len(part) // max(1, int(width * 1.15))) for part in str(text).split("\n")))


def main() -> int:
    missing = [r["path"] for r in ROWS if r["path"] and not (ROOT / r["path"]).exists()] + [p for _, p, _ in OTHER if not (ROOT / p).exists()]
    if missing:
        print("MISSING:", missing)
        return 1
    skip = re.compile(r"\\(\.venv|dist[^\\]*|share|solver|runs|results[^\\]*|_dev_accuracy)\\")
    listed = {str((ROOT / r["path"]).resolve()).lower() for r in ROWS if r["path"]}
    unlisted = [str(f.relative_to(ROOT)) for f in ROOT.rglob("*.pdf") if not skip.search(str(f)) and str(f.resolve()).lower() not in listed]
    if unlisted:
        print("NOT IN THE TABLE:", unlisted)

    wb = Workbook()
    ws = wb.active
    ws.title = "Reports"
    ws["A1"] = "SKY-CAE: index of the study reports"
    ws["A1"].font = Font(name=FONT, size=14, bold=True)
    ws["A2"] = (f"State of {dt.date.today():%d %B %Y}. Folder: {ROOT}. Click a file name to open the report (the links work while this file stays in the CAE folder). "
                "Use the filter arrows in the header row to show one topic or one status.")
    ws["A3"] = ("Status: current = the report to use; to come = announced, not written yet; background = still valid for forces and loads, but an older "
                "state of the design or of the centre of gravity; superseded = replaced by a later issue; duplicate = same content as another file.")
    ws["A4"] = ("Centre of gravity: reports before 26 November 2026 use 325 mm, then 399 mm (MK07) and 372 mm (MK06). Since the design paper both rockets "
                "are judged with 396 mm at ignition and 368 mm at burnout. D = 50 mm body diameter; margin = distance from the centre of gravity to the "
                "centre of pressure in diameters, negative = unstable.")
    for c in ("A2", "A3", "A4"):
        ws[c].font = Font(name=FONT, size=9, color="404040")
        ws[c].alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=int(c[1]), start_column=1, end_row=int(c[1]), end_column=10)
    ws.row_dimensions[2].height, ws.row_dimensions[3].height, ws.row_dimensions[4].height = 26, 26, 38
    head = ["No.", "Topic", "Report", "Date", "Status", "Why it is important", "What it compares and analyses", "Main result", "Where to find it (click)", "Note"]
    widths = [5, 18, 34, 11, 11, 40, 44, 58, 46, 26]
    H = 6
    for j, (h, w) in enumerate(zip(head, widths), 1):
        c = ws.cell(row=H, column=j, value=h)
        c.font = Font(name=FONT, size=10, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F3864")
        c.alignment = Alignment(wrap_text=True, vertical="center")
        c.border = BORDER
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[H].height = 22
    topics = [A, M, B, C, E]
    rows = sorted(ROWS, key=lambda r: (topics.index(r["topic"]), ORDER[r["status"]], -(r["date"] or dt.date(2100, 1, 1)).toordinal()))
    number = {}
    for i, r in enumerate(rows, 1):
        k = H + i
        number[r["name"]] = i
        vals = [i, r["topic"], r["name"], r["date"], r["status"], r["why"], r["what"], r["result"], r["path"], r["note"]]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=k, column=j, value=v)
            c.font = Font(name=FONT, size=9, bold=(j == 3 and r["status"] == "current"),
                          color="7F7F7F" if r["status"] in ("superseded", "duplicate") else "000000")
            c.alignment = Alignment(wrap_text=True, vertical="top", horizontal="center" if j in (1, 4, 5) else "left")
            c.border = BORDER
        ws.cell(row=k, column=4).number_format = "dd mmm yyyy"
        ws.cell(row=k, column=5).fill = PatternFill("solid", fgColor=FILL[r["status"]])
        if r["path"]:
            c = ws.cell(row=k, column=9)
            c.hyperlink = r["path"].replace("\\", "/")
            c.font = Font(name=FONT, size=9, color="0563C1", underline="single")
        ws.row_dimensions[k].height = min(400, 12.0 * max(lines(v, w) for v, w in zip(vals[1:], widths[1:])) + 6)
    ws.freeze_panes = ws.cell(row=H + 1, column=4)
    ws.auto_filter.ref = f"A{H}:{get_column_letter(len(head))}{H + len(rows)}"
    ws.sheet_view.zoomScale = 110
    ws.page_setup.orientation, ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = "landscape", 1, 0
    ws.page_setup.paperSize = 9                     # A4
    from openpyxl.worksheet.properties import PageSetupProperties
    ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)

    wq = wb.create_sheet("Which report for which question")
    wq["A1"] = "Which report answers which question"
    wq["A1"].font = Font(name=FONT, size=14, bold=True)
    for j, (h, w) in enumerate((("Question", 62), ("Report", 80), ("No. in the sheet Reports", 12), ("File (click)", 70)), 1):
        c = wq.cell(row=3, column=j, value=h)
        c.font = Font(name=FONT, size=10, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F3864")
        c.alignment = Alignment(wrap_text=True, vertical="center")
        wq.column_dimensions[get_column_letter(j)].width = w
    by_name = {r["name"]: r for r in ROWS}
    for i, (q, name) in enumerate(QUESTIONS, 4):
        r = by_name[name]
        for j, v in enumerate((q, name + (" (to come)" if r["status"] == "to come" else ""), number[name], r["path"]), 1):
            c = wq.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=10)
            c.alignment = Alignment(wrap_text=True, vertical="top", horizontal="center" if j == 3 else "left")
            c.border = BORDER
        if r["path"]:
            c = wq.cell(row=i, column=4)
            c.hyperlink = r["path"].replace("\\", "/")
            c.font = Font(name=FONT, size=10, color="0563C1", underline="single")
        wq.row_dimensions[i].height = 28

    wo = wb.create_sheet("Other documents")
    wo["A1"] = "Documents that are not study reports"
    wo["A1"].font = Font(name=FONT, size=14, bold=True)
    for j, (h, w) in enumerate((("Document", 60), ("Where to find it (click)", 62), ("What it is", 90)), 1):
        c = wo.cell(row=3, column=j, value=h)
        c.font = Font(name=FONT, size=10, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F3864")
        wo.column_dimensions[get_column_letter(j)].width = w
    for i, (n, p, t) in enumerate(OTHER, 4):
        for j, v in enumerate((n, p, t), 1):
            c = wo.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=10)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = BORDER
        c = wo.cell(row=i, column=2)
        c.hyperlink = p.replace("\\", "/")
        c.font = Font(name=FONT, size=10, color="0563C1", underline="single")
        wo.row_dimensions[i].height = 28
    wb.save(OUT)
    n = {s: sum(r["status"] == s for r in ROWS) for s in ORDER}
    print(f"written {OUT}: {len(ROWS)} rows {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
