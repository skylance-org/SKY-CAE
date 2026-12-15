"""Minimal English / German string table."""
from __future__ import annotations

_LANG = "en"

STRINGS: dict[str, dict[str, str]] = {
    "en": {},
    "de": {
        "File": "Datei", "Open STEP...": "STEP öffnen...", "Open project...": "Projekt öffnen...",
        "Save project": "Projekt speichern", "Save project as...": "Projekt speichern unter...", "Quit": "Beenden",
        "View": "Ansicht", "Language": "Sprache", "Reset camera": "Kamera zurücksetzen",
        "Show mesh edges": "Netzkanten anzeigen", "Transparent parts": "Teile transparent",
        "Help": "Hilfe", "About": "Über",
        "Parts": "Teile", "Mesh": "Netz", "Interfaces": "Schnittstellen", "Constraints": "Lagerungen",
        "Point masses": "Punktmassen", "Load cases": "Lastfälle", "Solve": "Berechnen", "Results": "Ergebnisse",
        "Part": "Teil", "Material": "Werkstoff", "Target SF": "Soll-Sicherheit", "Include": "Aktiv",
        "Mesh size [mm]": "Elementgröße [mm]", "Material library...": "Werkstoffbibliothek...",
        "Max element size [mm]": "Max. Elementgröße [mm]", "Min element size [mm]": "Min. Elementgröße [mm]",
        "Nodes per curvature circle": "Knoten pro Krümmungskreis", "Generate mesh": "Netz erzeugen",
        "Free gap [mm]": "Freier Spalt [mm]", "Detect interfaces": "Schnittstellen erkennen",
        "Interface": "Schnittstelle", "Type": "Typ", "Gap [mm]": "Spalt [mm]", "Overlap": "Überdeckung", "Friction": "Reibung",
        "bonded": "verbunden", "contact": "Kontakt", "ignore": "ignorieren",
        "Set selected to": "Auswahl setzen auf", "All bonded": "Alle verbunden",
        "Add constraint": "Lagerung hinzufügen", "Remove": "Entfernen", "Name": "Name", "Faces": "Flächen",
        "Pick faces": "Flächen wählen", "Done picking": "Auswahl beenden", "Fix X": "X fest", "Fix Y": "Y fest", "Fix Z": "Z fest",
        "fixed": "fest", "resting": "aufliegend", "Reactions": "Auflagerkräfte",
        "Add point mass": "Punktmasse hinzufügen", "Mass [kg]": "Masse [kg]", "Location [mm]": "Position [mm]",
        "Use selected face centre": "Mittelpunkt der gewählten Fläche",
        "Add load case": "Lastfall hinzufügen", "Direction": "Richtung", "Amplitude [g]": "Betrag [g]",
        "+1 g down": "+1 g nach unten", "Level": "Stufe", "Down direction": "Richtung 'unten'",
        "Threads": "Threads", "Run all load cases": "Alle Lastfälle berechnen", "Run selected": "Ausgewählten berechnen",
        "Contact settings": "Kontakteinstellungen", "Log": "Protokoll", "Cancel": "Abbrechen",
        "Load case": "Lastfall", "Scalar": "Größe", "Deformation scale": "Verformungsmaßstab",
        "Create report (HTML + PDF)": "Bericht erstellen (HTML + PDF)", "Open run folder": "Ergebnisordner öffnen",
        "Status": "Status", "Max vM [MPa]": "Max vM [MPa]", "Max disp [mm]": "Max Verschiebung [mm]",
        "SF": "Sicherheit", "SF cross": "Sicherheit quer", "OK": "OK", "TEST": "TEST", "FAIL": "VERSAGEN",
        "Ready": "Bereit", "Meshing...": "Vernetzen...", "Detecting interfaces...": "Schnittstellen erkennen...",
        "Solving...": "Berechnen...", "Done": "Fertig", "Error": "Fehler",
        "No geometry loaded": "Keine Geometrie geladen", "Mesh first": "Zuerst vernetzen",
        "Select a part and a material for every active part": "Jedem aktiven Teil einen Werkstoff zuweisen",
        "At least one constraint is required": "Mindestens eine Lagerung erforderlich",
        "Selected faces": "Gewählte Flächen", "Clear selection": "Auswahl löschen",
        "Hide selected parts": "Gewählte Teile ausblenden", "Show all parts": "Alle Teile einblenden",
        "von Mises [MPa]": "von Mises [MPa]", "Displacement [mm]": "Verschiebung [mm]", "Safety factor": "Sicherheitsfaktor",
        "Status map": "Statuskarte", "Max principal [MPa]": "Max. Hauptspannung [MPa]", "Min principal [MPa]": "Min. Hauptspannung [MPa]",
        "Project saved": "Projekt gespeichert", "Report written": "Bericht erstellt",
        "Interfaces are detected on the geometry; mesh is independent.": "Schnittstellen werden an der Geometrie erkannt; das Netz ist unabhängig.",
        "Level 1 treats contact interfaces as bonded. Level 2 runs them as frictional contact.": "Stufe 1 behandelt Kontaktflächen als verbunden. Stufe 2 rechnet sie als Reibkontakt.",
        "Down": "Unten", "Interference": "Übermaß", "Contact type": "Kontakttyp",
        "Stiffness factor": "Steifigkeitsfaktor", "Stick slope factor": "Haftsteigungsfaktor", "Initial increment": "Startinkrement",
        "Stabilise free parts": "Freie Teile stabilisieren", "Snap slave nodes (ADJUST)": "Slave-Knoten anpassen (ADJUST)",
        "Mesh edges": "Netzkanten", "Load case failed": "Lastfall fehlgeschlagen",
        "Material properties": "Werkstoffkennwerte", "Add material": "Werkstoff hinzufügen", "Save library": "Bibliothek speichern",
        "Open report": "Bericht öffnen", "Highlight": "Hervorheben", "Part visibility": "Sichtbarkeit",
        "Show constraints and loads": "Lagerungen und Lasten anzeigen", "See the Log pane for details.": "Details im Protokoll.",
        "Analysis": "Analyse", "Analysis types...": "Analysearten...", "Tooltips...": "Erklärungen...",
        "Solver": "Gleichungslöser", "Direct (PaStiX)": "Direkt (PaStiX)", "Iterative (low memory)": "Iterativ (wenig Speicher)",
        "Direct, less memory (SPOOLES)": "Direkt, weniger Speicher (SPOOLES)",
        "Close bonded gaps": "Spalte verbundener Flächen schließen",
        "Load saved results": "Gespeicherte Ergebnisse laden", "Loading saved results...": "Gespeicherte Ergebnisse laden...",
        "Right-click any control for its explanation. This list has them all.": "Rechtsklick auf ein Bedienelement zeigt seine Erklärung. Diese Liste enthält alle.",
        "Search": "Suchen", "Panel / control": "Bereich / Bedienelement",
        "Magnitude [N]": "Betrag [N]", "Direction": "Richtung", "Direction automatic": "Richtung automatisch",
        "Direction follows the case acceleration": "Richtung folgt der Lastfall-Beschleunigung",
        "Used only by load cases of type 2 'Nonlinear static, frictional contact'.": "Nur für Lastfälle der Art 2 'Nichtlinear-statisch, Reibkontakt'.",
        "1 · linear, tied": "1 · linear, gebunden", "2 · nonlinear, contact": "2 · nichtlinear, Kontakt",
        "The analysis type is chosen per load case in the Load cases table.": "Die Analyseart wird je Lastfall in der Lastfall-Tabelle gewählt.",
        "In a linear static analysis (type 1) every interface is tied; a contact interface only behaves as frictional contact in a nonlinear analysis (type 2).":
            "In einer linear-statischen Analyse (Art 1) ist jede Schnittstelle gebunden; eine Kontaktschnittstelle wirkt nur in einer nichtlinearen Analyse (Art 2) als Reibkontakt.",
        "Analysis 1 'Linear static, tied interfaces': one linear solve, every interface tied. Analysis 2 'Nonlinear static, frictional contact': contact interfaces can open and slide, solved in increments.":
            "Analyse 1 'Linear-statisch, gebundene Schnittstellen': eine lineare Lösung, jede Schnittstelle gebunden. Analyse 2 'Nichtlinear-statisch, Reibkontakt': Kontaktschnittstellen können sich öffnen und gleiten, Lösung in Inkrementen.",
        "Fasteners": "Verbindungselemente", "Add fastener": "Verbindung hinzufügen", "Preset": "Vorlage",
        "Count": "Anzahl", "Diameter [mm]": "Durchmesser [mm]", "Length [mm]": "Länge [mm]",
        "Allowable tension [N]": "Zulässige Zugkraft [N]", "Allowable shear [N]": "Zulässige Scherkraft [N]",
        "Allowable tension [MPa]": "Zulässige Zugspannung [MPa]", "Allowable shear [MPa]": "Zulässige Schubspannung [MPa]",
        "Pick face A": "Fläche A wählen", "Pick face B": "Fläche B wählen", "Fastener": "Verbindung",
        "Axial [N]": "Axial [N]", "Shear [N]": "Schub [N]", "Run": "Lauf", "Total [g]": "Gesamt [g]",
        "Loads of the selected case": "Lasten des gewählten Lastfalls", "Add load": "Last hinzufügen",
        "force": "Kraft", "mass": "Masse", "pressure": "Druck", "Force [N]": "Kraft [N]", "Pressure [MPa]": "Druck [MPa]",
        "Act at face centre": "Im Flächenmittelpunkt", "Show results in 3D view": "Ergebnisse in 3D anzeigen",
        "Assign materials and target safety factors; rename or hide parts.": "Werkstoffe und Soll-Sicherheiten zuweisen; Teile umbenennen oder ausblenden.",
        "Element size and mesh generation.": "Elementgröße und Netzerzeugung.",
        "Where parts touch: bonded, contact or ignored.": "Wo Teile sich berühren: verbunden, Kontakt oder ignoriert.",
        "Faces held by the outside world.": "Von außen gehaltene Flächen.",
        "Non-structural masses felt in every load case.": "Nicht tragende Massen, in jedem Lastfall wirksam.",
        "Screws, rivets, pins, glue, welds between two faces, with allowables.": "Schrauben, Niete, Stifte, Kleber, Schweißnähte zwischen zwei Flächen, mit zulässigen Werten.",
        "Acceleration fields plus forces, masses and pressures per case.": "Beschleunigungsfelder plus Kräfte, Massen und Drücke je Lastfall.",
        "Solver settings and run.": "Solver-Einstellungen und Berechnung.",
        "Contours, per-part and per-fastener checks, report.": "Konturen, Nachweise je Teil und Verbindung, Bericht.",
        # ---- flow (CFD)
        "Study": "Studie", "Structure (FEM)": "Struktur (FEM)", "Flow (CFD)": "Strömung (CFD)",
        "Flow set-up": "Strömung einrichten", "Flow solve": "Strömung berechnen", "Flow results": "Strömungsergebnisse",
        "Body, free stream, domain and mesh of a flow study.": "Körper, Anströmung, Rechengebiet und Netz einer Strömungsstudie.",
        "Run SU2 with a live convergence monitor.": "SU2 mit laufender Konvergenzanzeige berechnen.",
        "Forces, checks, contours, cut planes, hand-over to a structural load case.": "Kräfte, Prüfungen, Konturen, Schnittebenen, Übergabe als Lastfall.",
        "Add": "Hinzufügen", "Body": "Körper", "Load body STEP...": "Körper-STEP laden...", "no body loaded": "kein Körper geladen",
        "Free stream": "Anströmung", "Speed": "Geschwindigkeit", "Altitude": "Höhe", "ISA offset": "ISA-Abweichung",
        "Angle of attack": "Anstellwinkel", "Sideslip": "Schiebewinkel", "Flow axis": "Strömungsachse", "Up axis": "Hochachse",
        "Domain": "Rechengebiet", "Upstream": "Stromauf", "Downstream": "Stromab", "Lateral": "Seitlich", "Symmetry": "Symmetrie",
        "Mesh and model": "Netz und Modell", "Fidelity": "Güte", "Wall cell size": "Wandzellengröße", "Turbulence": "Turbulenz",
        "Wall functions": "Wandfunktionen", "Iterations": "Iterationen", "Preview domain": "Rechengebiet zeigen",
        "Edge refinement": "Kantenverfeinerung", "off": "aus", "Surface cell size [mm]": "Oberflächenzellen [mm]",
        "Painted faces": "Bemalte Flächen", "Paint faces": "Flächen bemalen", "Done painting": "Bemalen beenden",
        "Clear": "Löschen", "faces": "Flächen", "no faces painted": "keine Flächen bemalt",
        "Click faces to paint them; click again to take the paint off":
            "Flächen anklicken, um sie zu bemalen; erneut klicken entfernt die Farbe",
        "Generate fluid mesh": "Fluidnetz erzeugen", "Add a flow study.": "Strömungsstudie hinzufügen.",
        "Target y+": "Ziel-y+", "Layer growth": "Schichtwachstum", "Flow guide": "Strömungs-Leitfaden",
        "Flow guide...": "Strömungs-Leitfaden...", "explain": "erklären", "Run": "Starten", "Close": "Schließen",
        "Explain (flow guide)": "Erklären (Leitfaden)", "Show this window before every run": "Dieses Fenster vor jeder Rechnung zeigen",
        "Explain every flow run before it starts": "Jede Strömungsrechnung vor dem Start erklären",
        "How this study will be calculated": "So wird diese Studie berechnet",
        "calculated as compressible flow": "wird als kompressible Strömung berechnet",
        "calculated as incompressible flow": "wird als inkompressible Strömung berechnet",
        "how it is calculated": "so wird gerechnet", "worth knowing": "gut zu wissen", "the result may mislead": "Ergebnis kann täuschen",
        "The box on top of every page is about the flow study that is selected now.": "Der Kasten oben auf jeder Seite gilt für die gerade gewählte Strömungsstudie.",
        "New to flow studies? Start here": "Neu bei Strömungsstudien? Hier anfangen", "Speed and compressibility": "Geschwindigkeit und Kompressibilität",
        "Angle of attack and sideslip": "Anstell- und Schiebewinkel", "Domain and half model": "Rechengebiet und Halbmodell",
        "Inviscid or with friction": "Reibungsfrei oder mit Reibung", "Iterations and convergence": "Iterationen und Konvergenz",
        "Reading the results": "Ergebnisse lesen", "Convergence": "Konvergenz",
        "Load the flow body first": "Zuerst den Strömungskörper laden", "Flow axis and up axis must differ.": "Strömungs- und Hochachse müssen verschieden sein.",
        "A study with this name exists": "Eine Studie mit diesem Namen existiert", "Fluid mesh": "Fluidnetz",
        "Expected": "Erwartet", "cells": "Zellen", "solve": "Rechenzeit", "on": "auf", "cores": "Kernen", "iterations": "Iterationen",
        "Meshing the body surface...": "Körperoberfläche vernetzen...", "Meshing the fluid...": "Fluid vernetzen...",
        "Processes": "Prozesse", "Estimate": "Schätzung", "Run flow study": "Strömungsstudie berechnen",
        "no fluid mesh yet (it is generated when you run)": "noch kein Fluidnetz (wird beim Start erzeugt)",
        "starting SU2...": "SU2 startet...", "Solving flow...": "Strömung berechnen...", "iteration": "Iteration",
        "residual down": "Residuum gesunken um", "orders": "Dekaden", "about": "etwa", "to go": "verbleibend",
        "Pressure coefficient Cp": "Druckbeiwert Cp", "Pressure [Pa]": "Druck [Pa]", "Wall shear [Pa]": "Wandschubspannung [Pa]",
        "Quantity": "Größe", "Value": "Wert", "Cut planes": "Schnittebenen", "Body only": "Nur Körper",
        "3D flow": "3D-Strömung", "Plane scalar": "Größe auf den Ebenen", "Detail": "Detail", "normal": "normal",
        "fine": "fein", "Cross plane behind the nose": "Querschnitt hinter der Nase", "Vortex strength": "Wirbelstärke",
        "weak": "schwach", "medium": "mittel", "strong": "stark", "Streamlines": "Stromlinien",
        "Vortex cores": "Wirbelkerne", "Swirl": "Drall", "Speed [m/s]": "Geschwindigkeit [m/s]",
        "Arrow size": "Pfeilgröße", "Arrow spacing": "Pfeilabstand", "coarse": "grob", "dense": "dicht",
        "Streamline count": "Anzahl Stromlinien",
        "Vorticity [1/s]": "Wirbelstärke [1/s]", "In-plane speed [m/s]": "Geschwindigkeit in der Ebene [m/s]",
        "Cp on the vortex surface": "Cp auf der Wirbelfläche",
        "Computing the flow view...": "Strömungsansicht wird berechnet...",
        "Nothing to show for this view (see the log).": "Für diese Ansicht gibt es nichts zu zeigen (siehe Log).",
        "Add as structural load case": "Als Struktur-Lastfall übernehmen", "Load case added": "Lastfall hinzugefügt",
        "Add the acceleration and other loads under Structure > Load cases, then solve.": "Beschleunigung und weitere Lasten unter Struktur > Lastfälle ergänzen, dann berechnen.",
        "No flow results yet.": "Noch keine Strömungsergebnisse.", "No saved flow result in": "Kein gespeichertes Strömungsergebnis in",
        "Folder with saved flow results": "Ordner mit gespeicherten Strömungsergebnissen",
        "Centre of pressure": "Druckpunkt", "Centre of pressure behind the nose": "Druckpunkt hinter der Nase",
        "Normal force (across the axis) [N]": "Normalkraft (quer zur Achse) [N]", "of the length": "der Länge",
        "none: no force across the body axis": "keiner: keine Kraft quer zur Körperachse",
        "Vertical plane, sideways": "Senkrechte Ebene, seitlich", "Horizontal plane, up / down": "Waagrechte Ebene, auf / ab",
        "Reading the volume result...": "Volumenergebnis lesen...", "Speed [m/s]": "Geschwindigkeit [m/s]",
        "Writing report...": "Bericht schreiben...", "Flow study": "Strömungsstudie", "Scale": "Faktor", "cfd": "Strömungsstudie",
        "Drag [N]": "Widerstand [N]", "Lift [N]": "Auftrieb [N]", "Side force [N]": "Seitenkraft [N]",
        "Reference area [cm2]": "Bezugsfläche [cm2]", "Force x, y, z [N]": "Kraft x, y, z [N]",
        "of which pressure [N]": "davon Druck [N]", "of which shear [N]": "davon Schub [N]", "Moment x, y, z [N m]": "Moment x, y, z [N m]",
        "Dynamic pressure [Pa]": "Staudruck [Pa]", "Cells": "Zellen", "Solve time [min]": "Rechenzeit [min]",
        "Too many cells for this machine": "Zu viele Zellen für diesen Rechner", "limit": "Grenze",
        "the fluid mesh will be refused.": "das Fluidnetz wird verweigert.",
        "too many for this machine, SU2 would crash. Mesh again with larger wall cells, the coarse preset, a half model, or a simpler body.":
            "zu viele für diesen Rechner, SU2 würde abstürzen. Neu vernetzen mit größeren Wandzellen, der groben Güte, einem Halbmodell oder einem einfacheren Körper.",
    },
}


from ..model import LEVEL_EXPLANATION as _LEVEL_EXPLANATION  # noqa: E402  (keyed on the same constant the UI shows)
from .panels_text import (TIP_CONSTRAINT_KIND as _TIP_KIND, TIP_CONSTRAINT_FRICTION as _TIP_FRICTION,  # noqa: E402
                          TIP_CONSTRAINT_DOF as _TIP_DOF)

STRINGS["de"][_TIP_KIND] = (
    "fest: eine Verschiebungs-Lagerung, beidseitig wirkend. Die angekreuzten Richtungen jedes Knotens der Flächen "
    "werden gehalten; die Fläche kann weder einsinken noch abheben und überträgt Zug wie Druck, wie eine verschraubte "
    "oder verklebte Befestigung. aufliegend: ein nur auf Druck wirkendes Auflager. Unter den Flächen wird ein starrer "
    "Untergrund erzeugt und über Reibkontakt mit ihnen verbunden; das Teil kann darauf drücken, abheben und kippen, "
    "aber nicht einsinken: ein Teil, das nur auf einem Tisch, Boden oder einer Vorrichtung steht oder liegt. Jeder "
    "Lastfall mit einem aufliegenden Lager wird als Art 2 (nichtlinear-statisch, Reibkontakt) mit den "
    "Kontakteinstellungen unter Berechnen gelöst; die Kontaktkraft auf den Untergrund wird als Auflagerkraft "
    "ausgegeben (Ergebnisse und Bericht).")
STRINGS["de"][_TIP_FRICTION] = (
    "Coulombscher Reibwert zwischen den Flächen und dem Untergrund (nur aufliegende Lager). Allein die Reibung hält "
    "das Teil in der Ebene des Auflagers: mit 0 gleitet es frei, und nur die weichen Stabilisierungsfedern halten es, "
    "was die Ergebnisse dann kennzeichnen. Typisch: 0,1 bis 0,2 glattes oder geschmiertes Metall, 0,3 trockenes "
    "Metall auf Metall oder Kunststoff, 0,5 bis 1 Gummi.")
STRINGS["de"][_TIP_DOF] = (
    "Diese globale Richtung auf den gewählten Flächen festhalten. Nur für feste Lagerungen: ein aufliegendes Lager "
    "wirkt normal zu seinen Flächen und über Reibung in ihrer Ebene.")

STRINGS["de"][_LEVEL_EXPLANATION] = (
    "1 · Linear-statisch, gebundene Schnittstellen\n"
    "Lineare Elastizität bei kleinen Verformungen, einmal mit einem direkten Gleichungslöser gelöst. Jede erkannte "
    "Schnittstelle, ob als verbunden oder Kontakt markiert, ist eine Bindung (Tie): die Knoten der einen Fläche werden "
    "über Mehrpunkt-Zwangsbedingungen an die Gegenfläche gekoppelt. Fugen können sich weder öffnen noch gleiten und "
    "übertragen Zug, Druck und Schub gleichermaßen. Immer lösbar, Sekunden bis Minuten, deterministisch. Überschätzt "
    "die Fugensteifigkeit und zeigt kein Abheben. Geeignet für den ersten Durchlauf aller Lastfälle, für Spannungen "
    "in den Teilen und für die Lastpfade.\n\n"
    "2 · Nichtlinear-statisch, Reibkontakt\n"
    "Die als 'Kontakt' markierten Schnittstellen werden zu Fläche-Fläche-Penalty-Kontakt mit Coulomb-Reibung: eine "
    "Normalsteifigkeit wirkt der Durchdringung entgegen (Druck-Überschließung), Haftsteifigkeit und Reibwert regeln "
    "das Gleiten. Die Last wird in Inkrementen aufgebracht, jedes Inkrement bis zum Gleichgewicht iteriert "
    "(Newton-Raphson), weil die Berührung von der Lösung abhängt. Fugen können sich öffnen, gleiten und nur Druck "
    "übertragen; verbundene Schnittstellen bleiben gebunden. Minuten bis Stunden, Konvergenz nicht garantiert "
    "(Berechnen > Kontakteinstellungen). Geeignet für Presspassungen, Bajonette, reibschlüssig gehaltene Teile und "
    "für Verbindungskräfte, wenn die Flansche klaffen können."
)


def set_language(lang: str) -> None:
    global _LANG
    _LANG = lang if lang in STRINGS else "en"


def get_language() -> str:
    return _LANG


def tr(text: str) -> str:
    return STRINGS.get(_LANG, {}).get(text, text)
