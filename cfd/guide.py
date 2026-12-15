"""Plain-language guide to the flow study, and the notices the program gives about a study.

Written for users without an aerodynamics or CFD background: what the settings mean, what a result can be used for
and what not. Two parts:

    TOPICS            the guide pages (key, title, html), shown by the flow guide window (cfem.ui.flow_guide)
    advice(study)     the notices for one study: how it will be calculated (compressible or not, inviscid or with
                      friction, wall treatment) and what may mislead. Shown in the set-up page, before a run and
                      written into the run log.

No Qt in here: the batch runners use advice() too. The numbers quoted are the team's own solves (rockets MK06 and
MK07, November and December 2026)."""
from __future__ import annotations

from dataclasses import dataclass

from .study import CFDStudy

MACH_COMPRESSIBLE = 0.3       # from here on su2_config writes the compressible solver
MACH_CRITICAL = 0.55          # from about here local flow can reach the speed of sound on edges and at angles
MACH_TRANSONIC = 0.7
MACH_SUPERSONIC = 1.3
INVISCID_ANGLE = 12.0         # deg: beyond this an inviscid solve over-reads (no separation on the lee side)
LEVELS = ("info", "note", "warning")


@dataclass
class Advice:
    level: str        # info = how the study is calculated, note = worth knowing, warning = the result may mislead
    topic: str        # key of the guide page that explains it
    text: str


def advice(study: CFDStudy, length: float | None = None) -> list[Advice]:
    """Notices for the study. `length` (m, the body's reference length) adds the ones that need the Reynolds number."""
    c, n = study.conditions, study.numerics
    air = c.air()
    V, M = c.velocity(), c.mach_number()
    out: list[Advice] = []
    add = lambda level, topic, text: out.append(Advice(level, topic, text))
    # ------------------------------------------------------------ speed
    limit = f"Mach {MACH_COMPRESSIBLE:g} ({MACH_COMPRESSIBLE * air.a:.0f} m/s)"
    if M < MACH_COMPRESSIBLE:
        t = f"{V:.0f} m/s is Mach {M:.2f}: calculated as incompressible flow (the air keeps its density)."
        if M >= 0.25:
            t += f" From {limit} on the program switches to compressible flow by itself."
        add("info", "speed", t)
    else:
        add("info", "speed", f"{V:.0f} m/s is Mach {M:.2f}: calculated as COMPRESSIBLE flow (the air is squeezed and "
                             f"its density changes around the body). The program switches by itself from {limit} on; "
                             f"there is nothing to set.")
        if M >= MACH_SUPERSONIC:
            add("warning", "speed", "Supersonic flight speed: this program has not been checked against a reference "
                                    "there. Treat the result as a rough estimate.")
        elif M >= MACH_TRANSONIC:
            add("warning", "speed", "Transonic speed: shock waves stand on the body and move with small changes of "
                                    "speed and angle. Treat the result as an estimate, and solve a neighbouring speed "
                                    "as well.")
        elif M >= MACH_CRITICAL:
            add("note", "speed", "At this flight speed the air can reach the speed of sound locally, at edges, flap "
                                 "gaps and on the lee side at an angle. Look at the 'local speed' line of the result "
                                 "checks.")
    # ------------------------------------------------------- flow model
    angle = max(abs(c.aoa), abs(c.sideslip))
    if n.turbulence == "none":
        add("info", "model", "Inviscid (turbulence 'none'): air without friction. Use it for normal force, centre of "
                             "pressure, control-surface moments and pressure loads. Its drag is not usable and the "
                             "flow cannot separate.")
        if angle > INVISCID_ANGLE:
            add("warning", "model", f"At {angle:g}° the real flow separates from the lee side of the body. An inviscid "
                                    f"solve cannot show that and over-reads the forces (trust it up to about "
                                    f"{INVISCID_ANGLE:g}°). Use SST with wall functions off for this angle.")
    elif n.wall_functions:
        add("warning", "wallfn", f"{n.turbulence} with wall functions: a quick look at pressures and the flow picture. "
                                 f"The friction is far too low with this solver on these meshes; for drag, separation "
                                 f"and numbers you report switch 'Wall functions' off.")
        if length:
            yp = study.expected_yplus(length)
            if not 30.0 <= yp <= 300.0:
                add("warning", "yplus", f"Expected y+ {yp:.0f}: wall functions need the first mesh point at y+ 30 to "
                                        f"300. Change the wall cell size or switch wall functions off.")
    else:
        add("info", "model", f"{n.turbulence} with the boundary layer resolved (prism layers, first mesh point at y+ "
                             f"{n.yplus:g}): friction, separation and pressure forces. The long solve: hours where an "
                             f"inviscid one takes minutes.")
        if n.yplus > 3.0:
            add("warning", "yplus", f"Target y+ {n.yplus:g}: a resolved boundary layer needs the first mesh point at "
                                    f"y+ 1 to 3. Above 5 the friction is wrong.")
        if n.bl_growth > 1.35:
            add("note", "yplus", f"Layer growth {n.bl_growth:g}: above 1.3 the layers get coarse quickly and the "
                                 f"friction loses accuracy. 1.2 to 1.3 is the usual range.")
        if length and study.reynolds(length) < 5e5:
            add("note", "model", f"Reynolds number {study.reynolds(length):.2g}: at this size and speed the real "
                                 f"boundary layer may be laminar. The program computes it as turbulent everywhere, so "
                                 f"the real friction can be lower and the real separation earlier.")
        if M >= MACH_COMPRESSIBLE:
            add("note", "speed", "Compressible flow with a resolved boundary layer has not been checked against a "
                                 "reference in this program yet (the inviscid setting has, December 2026). Solve the "
                                 "same case inviscid as well and compare the pressure forces.")
    # ------------------------------------------------------- the rest
    if abs(c.sideslip) > 1e-9 and study.domain.symmetry != "none":
        add("note", "domain", "Sideslip needs the full body: set Symmetry to 'none' (a half model is refused).")
    if 0.0 < angle < 2.0:
        add("note", "angle", f"At {angle:g}° the forces across the body are small, so the centre of pressure (a ratio "
                             f"of two small numbers) scatters more than at 6° or 12°.")
    if study.fidelity == "coarse":
        add("note", "mesh", "Coarse mesh: a first look (about ±25 % on drag). Use medium for numbers you report.")
    if 0 < n.iterations < 500:
        add("note", "run", f"Only {n.iterations} iterations: enough to see that the case runs, rarely enough for "
                           f"settled forces. 0 takes the preset.")
    if n.su2_options:
        add("note", "run", "This study carries its own SU2 settings (su2_options in the project file): "
                           + ", ".join(f"{k} = {v}" for k, v in n.su2_options.items())
                           + ". They replace the program's settings.")
    return out


def flow_model(study: CFDStudy) -> str:
    """One line for logs and the result: how the study is calculated."""
    c, n = study.conditions, study.numerics
    M = c.mach_number()
    kind = "compressible" if M >= MACH_COMPRESSIBLE else "incompressible"
    if n.turbulence == "none":
        model = "inviscid (no friction, no separation)"
    elif n.wall_functions:
        model = f"{n.turbulence} with wall functions"
    else:
        model = f"{n.turbulence}, boundary layer resolved (y+ {n.yplus:g})"
    return f"{kind} flow at Mach {M:.2f} ({c.velocity():.0f} m/s), {model}"


def advice_lines(study: CFDStudy, length: float | None = None) -> list[str]:
    mark = {"info": "", "note": "note: ", "warning": "CHECK: "}
    return [mark[a.level] + a.text for a in advice(study, length)]


# ====================================================================== guide pages
def _table(head: list[str], rows: list[list[str]]) -> str:
    h = "".join(f"<th align='left' bgcolor='#e8edf3'>{x}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table border='0' cellspacing='0' cellpadding='5' width='100%'><tr>{h}</tr>{b}</table>"


def _ul(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


TOPICS: list[tuple[str, str, str]] = [
    ("start", "Start here", (
        "<p>A flow study answers one question: <b>which forces and pressures does the air put on this body, at this "
        "speed and this angle?</b> You do not need to know the solver. You need to know which of three flow models "
        "fits your question, and how to tell a good result from a doubtful one.</p>"
        "<h3>Five steps</h3>"
        + "<ol><li><b>Body</b>: one closed solid of the outer skin (STEP, millimetres).</li>"
          "<li><b>Free stream</b>: speed, altitude, angle of attack. The flow axis is the direction the air travels "
          "along the body (a rocket: from the nose to the base).</li>"
          "<li><b>Preview domain</b>: look at the picture before every solve. Is the body closed, are the edges "
          "found (red), is the cell count sensible?</li>"
          "<li><b>Run flow study</b>: the window before the run says in plain words how the case will be calculated. "
          "While it runs, the drag curve should go flat.</li>"
          "<li><b>Results</b>: read the checks first (green passed, amber needs a look), then the numbers.</li></ol>"
        "<h3>Which flow model for which question</h3>"
        + _table(["Your question", "Set in 'Mesh and model'", "Time (rocket half model, 8 cores)"], [
            ["Normal force, centre of pressure, stability, effect of a control surface, pressure loads for the "
             "structure; angles up to about 12°", "Turbulence: <b>none</b> (inviscid)", "20 to 40 min"],
            ["Drag, friction, large angles, separated flow, the numbers you report",
             "Turbulence: <b>SST</b>, Wall functions <b>off</b> (a new study starts like this)", "about 3 h"],
            ["A first look at the flow picture only", "SST, Wall functions <b>on</b>, fidelity coarse", "10 to 20 min"]])
        + "<h3>Rules that carry most of the way</h3>"
        + _ul(["<b>Compare like with like.</b> The difference between two solves with the same mesh settings is far "
               "more reliable than one absolute number.",
               "<b>One solve is one number with scatter.</b> Repeats of the same inviscid rocket case differ by about "
               "±4 % in normal force and a few millimetres in centre of pressure.",
               "<b>Never start a long solve without the preview.</b>",
               "<b>An amber check means: look before you use the number.</b> It does not mean the run is lost.",
               "<b>Loads grow with the square of the speed.</b> Twice the speed is four times the force, before any "
               "other effect."])
        + "<p>Every underlined word in the set-up page opens the page of this guide that explains it.</p>")),

    ("speed", "Speed and compressibility", (
        "<p>Air can be squeezed. At low speed it hardly is, and the program treats its density as constant "
        "(<b>incompressible</b> flow). At higher speed the density changes around the body and the program calculates "
        "<b>compressible</b> flow. The measure is the <b>Mach number</b>: speed divided by the speed of sound "
        "(340 m/s at sea level and 15 °C).</p>"
        + _table(["Mach number", "At sea level", "What the air does", "What the program does"], [
            ["below 0.3", "below 102 m/s", "density changes by less than 5 %", "incompressible"],
            ["0.3 to 0.7", "102 to 238 m/s", "density changes; pressure forces grow a little faster than speed²",
             "compressible, by itself"],
            ["0.7 to 1.3", "238 to 442 m/s", "shock waves on the body (transonic)", "compressible; an estimate only"],
            ["above 1.3", "above 442 m/s", "supersonic", "runs, but not checked against a reference"]])
        + "<p><b>You set nothing.</b> Enter the speed (or the Mach number). From Mach 0.3 on the program switches to "
          "compressible flow and tells you: in the set-up page, in the window before the run, in the log and in the "
          "report.</p>"
          "<h3>What changes with speed</h3>"
        + _ul(["<b>The dynamic pressure</b> q = ½ × density × speed². All loads scale with it: 210 m/s against "
               "100 m/s is 4.4 times the force, the hinge moment and the control moment. This is the large effect.",
               "<b>Compressibility comes on top and is small for slender bodies.</b> Rocket MK07-MACH at Mach 0.62 "
               "against 100 m/s: normal force coefficient +1 to +7 %, centre of pressure within ±0.2 calibres. The "
               "textbook rule 1/√(1 − Mach²) (+27 % at Mach 0.62) is for thin wings and over-predicts a rocket.",
               "<b>The air is faster on the body than the flight speed.</b> It speeds up around noses, edges and "
               "deflected flaps. MK07-MACH flying at Mach 0.62 has Mach 0.9 on its edges at small angles and reaches "
               "Mach 1.0 at 12° or with 20° flaps. The flight Mach number at which this first happens is the "
               "<b>critical Mach number</b>. Above it shock waves form: drag rises steeply and control surfaces can "
               "lose effect. The result checks carry a 'local speed' line for this.",
               "<b>The mesh of a resolved boundary layer depends on the speed</b> (the layer gets thinner): it is "
               "built again when the speed changes. An inviscid mesh does not depend on it."])
        + "<h3>How far it is checked</h3>"
        + _ul(["Inviscid, compressible: checked in December 2026. At Mach 0.3 the compressible and the incompressible "
               "solve of the same case agree within the scatter of repeats.",
               "Versions up to 1.1.8 used another numerical scheme above Mach 0.3, which gave 13 % too little normal "
               "force. <b>Solve results from those versions above Mach 0.3 again.</b>",
               "Compressible with a resolved boundary layer: runs, but is not checked against a reference yet. Solve "
               "the case inviscid as well and compare the pressure forces."]))),

    ("model", "Inviscid or with friction (turbulence)", (
        "<p>Real air sticks to the wall. In a thin layer on the surface, the <b>boundary layer</b> (millimetres to a "
        "centimetre thick on a rocket), the speed falls from the flight speed to zero. Two things follow from it: <b>friction "
        "drag</b>, and <b>separation</b>: where the layer runs out of energy it lifts off the surface. That happens "
        "behind a blunt base, on the lee side of a body at a large angle, and behind steps.</p>"
        "<h3>Turbulence 'none': inviscid</h3>"
        "<p>Air without friction and without a boundary layer.</p>"
        + _table(["It gives", "It does not give"], [
            ["The pressure on the body where the flow stays attached: normal force, centre of pressure, stability "
             "margin, the moment of a control surface, pressure loads for the structure.",
             "<b>Friction drag.</b> The drag of an inviscid solve is not usable (wrong base pressure, the rest is "
             "numerical)."],
            ["Fast and robust: the model for sweeps over angles, speeds and flap settings.",
             "<b>Separation.</b> The air follows the surface around corners it would leave in reality. Only at sharp "
             "edges does it leave. So no stall, no lee-side vortices of the body at large angles."]])
        + "<p><b>Trust it up to about 10 to 12° on a slender body with fins.</b> Beyond that it over-reads the forces. "
          "MK07-MACH at 20°: the stability margin with the boundary layer resolved is 0.2 calibres smaller than "
          "inviscid. Hinge moments from inviscid solves scatter by ±15 %.</p>"
          "<h3>SST and SA: with friction</h3>"
        + _ul(["<b>SST</b>: the general choice. Handles separated flow around blunt bodies.",
               "<b>SA</b>: for attached flow on streamlined shapes; a little faster.",
               "Both treat the boundary layer as turbulent everywhere. That is right for a rocket at flight speed "
               "(Reynolds number above about 500 000). Small or slow models can be laminar in reality: less friction, "
               "earlier separation than computed.",
               "With friction the wall needs its own mesh: see 'y+ and the boundary layer'."])
        + "<h3>One frozen picture</h3>"
          "<p>The solver computes a steady state. A real separated wake moves. Two signs of it in a result: the "
          "forces keep swinging (check 'oscillating': take the mean, the amplitude is the uncertainty), or the wake "
          "behind a blunt base settles to one side and adds a small force across the body even at 0° (seen on MK06 "
          "and MK07). Neither is a mistake in your set-up.</p>")),

    ("yplus", "y+ and the boundary layer", (
        "<p><b>y+ is the distance of the first mesh point from the wall, counted in the boundary layer's own unit of "
        "length</b> (a few thousandths of a millimetre at 100 m/s). It says whether the mesh at the wall fits the way "
        "the wall is treated. It is a property of the mesh at this speed, not of the body.</p>"
        + _table(["Wall treatment", "y+ wanted", "Mesh at the wall"], [
            ["<b>Resolved</b> (Wall functions off)", "<b>about 1</b>; up to 3 is fine, above 5 the friction is wrong",
             "prism layers: a first layer of 0.005 to 0.02 mm, each next one 1.2 to 1.3 times thicker, 20 to 30 layers"],
            ["Wall functions on", "30 to 300", "plain tetrahedra of about a millimetre"],
            ["Neither works", "5 to 30", "the 'buffer layer': avoid"]])
        + "<h3>What you do</h3>"
        + _ul(["Nothing, as a rule. The program works out the first layer height from the speed, the body length and "
               "the target y+; the grey text under the set-up shows it ('resolved wall: ... layers from ... µm').",
               "<b>Target y+</b>: 2 is the setting of the reference solves. 1 is finer and wanted when you look at "
               "the boundary layer itself (velocity profiles, separation points).",
               "<b>Layer growth</b>: 1.3 is the setting of the reference solves, 1.2 is finer. Both finer settings "
               "cost layers, cells and time.",
               "<b>After the run</b>: Results, scalar 'y+', and the y+ line of the checks. Most of the body should be "
               "below 3."])
        + "<h3>Reading the y+ picture</h3>"
        + _ul(["Low y+ in separated regions and at the stagnation point is normal: the air is slow there.",
               "Single cells at sharp edges and fin tips are higher. The check judges the share of the area, not the "
               "largest value.",
               "A higher speed gives a higher y+ on the same mesh. That is why a resolved mesh belongs to its speed."]))),

    ("wallfn", "Wall functions", (
        "<p>A shortcut. Instead of thin layers of cells in the boundary layer, a formula (the 'log law') bridges the "
        "gap between the wall and a first mesh point much further out, at y+ 30 to 300. That saves cells and time.</p>"
        "<h3>The price</h3>"
        + _ul(["The formula describes an attached boundary layer on a flat wall. It is wrong where the flow "
               "separates, at the stagnation point and in corners: the places that decide drag and stall.",
               "<b>With this program's solver on its tetrahedral meshes the wall function gave far too little "
               "friction</b> (comparison sweep of November 2026). The pressures are usable, the friction is not."])
        + "<h3>When to use which</h3>"
        + _table(["Wall functions", "Use for"], [
            ["<b>off</b> (a new study starts like this)", "drag, friction, separation, every number you report"],
            ["on", "a first look at pressures and the flow picture; bodies too large for a resolved mesh on this "
                   "machine"]])
        + "<p>With SST and wall functions the body must be a filled solid: cells in thin gaps of a hollow shell stop "
          "the solver at the first iteration (the program refuses the run and says so).</p>")),

    ("angle", "Angle of attack and sideslip", (
        "<p><b>Angle of attack</b>: the air comes from below the body axis by this angle (positive = nose up), in the "
        "plane of the flow axis and the up axis. <b>Sideslip</b>: the air comes from the side. The body in the STEP "
        "file is never turned; the direction of the air is.</p>"
        + _ul(["<b>A half model cannot take sideslip</b>, and it cannot take anything that differs between its two "
               "sides (a roll command, a single deflected fin). Use the full body for those.",
               "<b>A rolled body</b> (fins in × instead of +) is another skin, exported rolled from the CAD.",
               "<b>Small angles scatter.</b> At 1 to 3° the force across the body is small, and the centre of "
               "pressure, a ratio of two small numbers, moves by twice as many millimetres as at 6° for the same "
               "small error. At 0° it does not exist.",
               "<b>Forces on a slender body do not grow in proportion to the angle.</b> Solve the angles you need; do "
               "not scale from one.",
               "<b>Above about 12°</b> the lee side separates: use a solve with friction (see 'Inviscid or with "
               "friction')."]))),

    ("mesh", "Mesh: fidelity, cell size, edges", (
        "<p>The mesh is the set of small cells the air is cut into. Smaller cells resolve more and cost more. The "
        "body surface matters most.</p>"
        + _table(["Setting", "What it does", "Advice"], [
            ["Fidelity", "coarse / medium / fine: surface cells 1/50, 1/100, 1/200 of the body length; 800 / 1500 / "
                         "2500 iterations", "medium for numbers; coarse to see that a case runs; fine to prove that "
                                         "the mesh no longer changes the result"],
            ["Wall cell size", "the surface cell size by hand; 'auto' takes the fidelity", "leave on auto"],
            ["Edge refinement", "smaller cells along sharp and curved edges, found by the program",
             "1 / 2 (the start value). Coarse edges over-read fin loads: rocket MK06 at 6° gave 7 % less normal force "
             "with 1 / 2, for 70 % more solve time"],
            ["Painted faces", "smaller cells on faces you click", "for places the edges do not cover, such as narrow "
                                                                 "leading-edge faces"]])
        + "<h3>Before a solve</h3>"
        + _ul(["<b>Preview domain</b> takes seconds: body surface coloured by cell size, edges in red, cell count and "
               "run time.",
               "The program refuses a mesh that needs more memory than the machine has, and says what to change.",
               "<b>Keep the mesh settings the same within one comparison.</b> A change of edge refinement moves the "
               "result as much as a few degrees of flap.",
               "The mesh is stored with the run and used again while body and settings stay the same."]))),

    ("domain", "Domain and half model", (
        "<p>The body sits in a box of air. The box must be so large that its faces do not press on the flow.</p>"
        + _ul(["<b>Upstream 10, downstream 20, lateral 10 body lengths</b> are safe for subsonic flow. A box that is "
               "too small raises the drag (blockage).",
               "<b>Half model</b>: when body and flow are mirror images about a plane, cut the body on that plane "
               "(x, y or z = 0) in the CAD. 'Symmetry: auto' finds the cut face. Half the cells, half the time; the "
               "program doubles the forces itself.",
               "A half model needs: no sideslip, no roll command, the angle of attack in the cut plane."]))),

    ("run", "Running a solve and convergence", (
        "<p>The solver starts from uniform flow and improves the flow field step by step (iterations) until it stops "
        "changing. Two curves show it while it runs: the <b>residual</b> (how much is still changing, should fall by "
        "three orders or more) and the <b>drag</b> (should go flat).</p>"
        + _table(["Verdict", "Meaning", "What to do"], [
            ["converged", "residual down, forces flat", "use the result"],
            ["stalled", "forces flat, residual stuck", "fine for loads; look at the y+ picture and the wake"],
            ["oscillating", "forces keep swinging: the real flow is unsteady here", "take the mean; the amplitude is "
                                                                                    "the uncertainty"],
            ["not converged", "budget used up before the forces were flat", "raise 'Iterations' or run again"],
            ["diverged", "the calculation blew up", "mesh again (a slightly different mesh usually runs)"]])
        + "<h3>Good to know</h3>"
        + _ul(["The run stops by itself before the budget when the drag is flat.",
               "A resolved-wall solve runs in two stages: 300 robust first-order iterations to start the boundary "
               "layer, then the accurate second-order stage.",
               "One solve at a time on one machine: two at once share the cores and neither gets faster.",
               "The time estimate in 'Flow solve' learns from the last run on this machine."]))),

    ("results", "Reading the results", (
        "<h3>First the checks</h3>"
        + _ul(["<b>convergence</b>: see 'Running a solve and convergence'.",
               "<b>y+</b>: does the mesh at the wall fit the wall treatment (see 'y+ and the boundary layer').",
               "<b>stagnation</b>: the largest pressure coefficient must be close to 1 at low speed. If not, the "
               "free stream is set up wrongly.",
               "<b>force balance</b>: the program's own integration of the surface pressure against the solver's.",
               "<b>local speed</b> (compressible solves): the largest local Mach number on the body and the area "
               "that is faster than sound."])
        + "<h3>Then the numbers</h3>"
        + _ul(["<b>Forces</b> are in the body's coordinates, for the whole body (half models doubled).",
               "<b>Coefficient</b> = force / (dynamic pressure × reference area). The reference area is the frontal "
               "area unless you set one. Moments also divide by the reference length. Coefficients let you compare "
               "speeds and sizes; newtons are what the structure feels.",
               "<b>Centre of pressure</b>: the point on the body axis where the force across the body acts. Behind "
               "the centre of gravity means stable. Stability margin = distance between the two in body diameters "
               "(calibres); the usual rocket rule is one calibre or more.",
               "<b>Moments</b> are about the moment reference point of the study. To move one to another point on the "
               "axis: add the normal force times the distance."])
        + "<h3>How good is a number</h3>"
        + _table(["Quantity", "Typical scatter on the rockets"], [
            ["normal force, inviscid, up to 12°", "±4 % between repeats"],
            ["centre of pressure at 6° and above", "±3 to 5 mm (±0.1 calibre)"],
            ["drag with the boundary layer resolved, medium mesh", "about ±10 %"],
            ["drag, inviscid", "not usable"],
            ["difference between two solves on the same mesh settings", "better than either absolute value"]])),
    ),
]

TOPIC_KEYS = [k for k, _, _ in TOPICS]


def topic(key: str) -> tuple[str, str]:
    """(title, html) of a guide page; the first page for an unknown key."""
    for k, title, html in TOPICS:
        if k == key:
            return title, html
    return TOPICS[0][1], TOPICS[0][2]


def study_box(study: CFDStudy | None, length: float | None = None) -> str:
    """The notices of the current study as html, shown on top of every guide page."""
    if study is None:
        return ""
    colour = {"info": "#1f5fa8", "note": "#6b6b6b", "warning": "#b45309"}
    mark = {"info": "●", "note": "○", "warning": "▲"}
    rows = "".join(f"<tr><td valign='top' width='16'><font color='{colour[a.level]}'>{mark[a.level]}</font></td>"
                   f"<td>{a.text}</td></tr>" for a in advice(study, length))
    return (f"<table border='0' cellspacing='0' cellpadding='4' width='100%' bgcolor='#f3f6fa'>"
            f"<tr><td colspan='2'><b>Your study '{study.name}'</b></td></tr>{rows}</table>")
