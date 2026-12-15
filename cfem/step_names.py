"""Body names straight from the STEP text, for exporters (Fusion 360) that put them
on MANIFOLD_SOLID_BREP entities where OpenCASCADE/gmsh does not surface them.
The names are returned in file order, which matches the order gmsh creates the
solids in for single-level exports. Used only as a fallback."""
from __future__ import annotations

import re
from pathlib import Path

_RE = re.compile(r"=\s*(MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS|FACETED_BREP)\s*\(\s*'((?:[^']|'')*)'", re.I)


def brep_names(path: str | Path, max_bytes: int = 200_000_000) -> list[str]:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")[:max_bytes]
    except OSError:
        return []
    names = []
    for m in _RE.finditer(text):
        n = m.group(2).replace("''", "'").strip()
        names.append(n)
    return names
