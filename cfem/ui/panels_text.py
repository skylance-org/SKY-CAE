"""Longer explainer texts shared by the panels (which show them) and the string
table (which translates them). Kept apart from panels.py so i18n.py can import
them without a circular import."""
from __future__ import annotations

TIP_CONSTRAINT_KIND = (
    "fixed: a displacement constraint, bilateral. The ticked directions of every node on the faces are held, so the "
    "face can neither sink nor lift and transmits tension as well as compression, like a bolted or glued mount. "
    "resting: a compression-only support. A rigid ground is generated under the faces and joined to them by "
    "frictional contact, so the part can press on it, lift off and rock, but not sink into it: a part that merely "
    "stands or lies on a table, floor or fixture. Any load case with a resting support is solved as type 2 "
    "(nonlinear static, frictional contact) with the Contact settings in Solve, and the contact force on the ground "
    "is reported as the support reaction (Results and report).")
TIP_CONSTRAINT_FRICTION = (
    "Coulomb friction coefficient between the faces and the ground (resting supports only). Friction is all that "
    "holds the part in the plane of the support: with 0 it slides freely and only the soft stabilising springs stop "
    "it, which the results then flag. Typical: 0.1 to 0.2 smooth or lubricated metal, 0.3 dry metal on metal or on "
    "plastic, 0.5 to 1 rubber.")
TIP_CONSTRAINT_DOF = (
    "Fix this global direction on the selected faces. Fixed constraints only: a resting support acts normal to its "
    "faces and, through friction, in their plane.")
