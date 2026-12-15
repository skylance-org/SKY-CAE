"""Rebuild a Mesh object from a CalculiX input file that C-FEM wrote, so results
can be post-processed without meshing the geometry again (a mesh of a large
assembly takes minutes; the .inp already holds nodes, elements per part and
the element-face surfaces per CAD face)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .mesh import Mesh, MeshSettings, CCX_TET_FACES

# CalculiX C3D10 face -> the six nodes of that face (corner + mid-edge), 0-based element-local
_FACE_NODES = {
    1: (0, 1, 2, 4, 5, 6),
    2: (0, 3, 1, 7, 8, 4),
    3: (1, 3, 2, 8, 9, 5),
    4: (2, 3, 0, 9, 7, 6),
}


def mesh_from_inp(path: str | Path) -> Mesh:
    text = Path(path).read_text(encoding="ascii", errors="replace")
    lines = text.splitlines()
    node_ids, coords = [], []
    part_elements: dict[int, tuple[list, list]] = {}
    surfaces: dict[int, list] = {}
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if line.startswith("*NODE") and "NSET=NALL" in line.upper():
            i += 1
            while i < n and not lines[i].startswith("*"):
                p = lines[i].split(",")
                if len(p) == 4:
                    node_ids.append(int(p[0]))
                    coords.append((float(p[1]), float(p[2]), float(p[3])))
                i += 1
            continue
        m = re.match(r"\*ELEMENT, TYPE=C3D10, ELSET=P(\d+)", line)
        if m:
            tag = int(m.group(1))
            eids, conn = part_elements.setdefault(tag, ([], []))
            i += 1
            while i < n and not lines[i].startswith("*"):
                p = lines[i].split(",")
                if len(p) == 11:
                    eids.append(int(p[0]))
                    conn.append([int(x) for x in p[1:]])
                i += 1
            continue
        m = re.match(r"\*SURFACE, NAME=F(\d+), TYPE=ELEMENT", line)
        if m:
            tag = int(m.group(1))
            lst = surfaces.setdefault(tag, [])
            i += 1
            while i < n and not lines[i].startswith("*"):
                p = lines[i].split(",")
                if len(p) == 2 and p[1].strip().startswith("S"):
                    lst.append((int(p[0]), int(p[1].strip()[1:])))
                i += 1
            continue
        i += 1
    ids = np.asarray(node_ids, dtype=np.int64)
    order = np.argsort(ids)
    ids, xyz = ids[order], np.asarray(coords, float)[order]
    pe = {t: (np.asarray(e, dtype=np.int64), np.asarray(c, dtype=np.int64)) for t, (e, c) in part_elements.items()}
    # element id -> connectivity, for surface faces
    all_e = np.concatenate([e for e, _ in pe.values()])
    all_c = np.vstack([c for _, c in pe.values()])
    eorder = np.argsort(all_e)
    all_e, all_c = all_e[eorder], all_c[eorder]
    face_surfaces, face_nodes, face_tris = {}, {}, {}
    for tag, lst in surfaces.items():
        arr = np.asarray(lst, dtype=np.int64).reshape(-1, 2)
        rows = np.searchsorted(all_e, arr[:, 0])
        tris = np.zeros((len(arr), 6), dtype=np.int64)
        for k, (r, s) in enumerate(zip(rows, arr[:, 1])):
            tris[k] = all_c[r][list(_FACE_NODES[int(s)])]
        face_surfaces[tag] = arr
        face_tris[tag] = tris
        face_nodes[tag] = np.unique(tris)
    return Mesh(ids, xyz, pe, face_surfaces, face_nodes, face_tris, MeshSettings())
