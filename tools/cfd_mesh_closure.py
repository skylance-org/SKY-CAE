r"""Check a cached fluid mesh for closure: every face of the volume cells is either shared
by exactly two cells or lies on exactly one marker. python tools\cfd_mesh_closure.py <fluid.npz>"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfd.domain import FluidMesh   # noqa: E402


def face_keys(tris: np.ndarray) -> np.ndarray:
    """Sorted node triples padded to 4 columns with -1 (so quads and tris share one key space)."""
    s = np.sort(tris, axis=1)
    return np.hstack([np.full((len(s), 1), -1), s]) if s.shape[1] == 3 else s


def main(path: str) -> int:
    fm = FluidMesh.load(path)
    print(fm.summary())
    tets = fm.tets.astype(np.int64)
    pr = fm.prisms.astype(np.int64)
    faces = [tets[:, [1, 2, 3]], tets[:, [0, 2, 3]], tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]]
    quads = []
    if len(pr):
        faces += [pr[:, [0, 1, 2]], pr[:, [3, 4, 5]]]
        quads += [pr[:, [0, 1, 4, 3]], pr[:, [1, 2, 5, 4]], pr[:, [2, 0, 3, 5]]]
    keys = np.vstack([face_keys(f) for f in faces] + [face_keys(np.sort(q, axis=1)) for q in quads])
    u, cnt = np.unique(keys, axis=0, return_counts=True)
    print(f"{len(keys):,} cell faces, {len(u):,} distinct: {int((cnt == 1).sum()):,} on the boundary, "
          f"{int((cnt == 2).sum()):,} shared by two cells, {int((cnt > 2).sum()):,} shared by more than two")
    marks = [face_keys(v.astype(np.int64)) for v in fm.markers.values() if len(v)]
    marks += [face_keys(np.sort(v.astype(np.int64), axis=1)) for v in fm.marker_quads.values() if len(v)]
    mk = np.vstack(marks)
    um, cm = np.unique(mk, axis=0, return_counts=True)
    print(f"{len(mk):,} marker elements, {int((cm > 1).sum())} duplicated")
    bnd = u[cnt == 1]
    both = np.vstack([bnd, um])
    ub, cb = np.unique(both, axis=0, return_counts=True)
    matched = int((cb == 2).sum())
    print(f"boundary faces matched by a marker: {matched:,} of {len(bnd):,}; markers without a boundary face: "
          f"{len(um) - matched:,}")
    bad = len(bnd) - matched
    if bad:
        miss = bnd[~np.isin(bnd.view([('', bnd.dtype)] * 4).ravel(), um.view([('', um.dtype)] * 4).ravel())]
        pts = fm.points[miss[miss >= 0].reshape(-1)] if len(miss) else np.zeros((0, 3))
        print("unmatched boundary faces near (mm):", np.round(pts.mean(axis=0) * 1e3, 2) if len(pts) else "-",
              "spread", np.round((pts.max(axis=0) - pts.min(axis=0)) * 1e3, 1) if len(pts) else "-")
    return 0 if not bad and (cnt <= 2).all() and len(um) == matched else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
