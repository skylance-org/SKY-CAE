"""Reader for CalculiX .frd result files (ASCII)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class FrdResults:
    node_ids: np.ndarray
    blocks: dict[str, np.ndarray] = field(default_factory=dict)   # name -> (n, ncomp)
    steps: dict[str, float] = field(default_factory=dict)
    coords: np.ndarray | None = None                               # (n,3) as written by ccx (m)

    def get(self, name: str) -> np.ndarray | None:
        return self.blocks.get(name)

    @property
    def contact(self) -> np.ndarray | None:
        """(n,6) at the slave nodes of contact pairs, NaN elsewhere:
        COPEN CSLIP1 CSLIP2 CPRESS CSHEAR1 CSHEAR2 (*CONTACT FILE CDIS, CSTR)."""
        return self.blocks.get("CONTACT")

    @property
    def displacement(self) -> np.ndarray | None:
        return self.blocks.get("DISP")

    @property
    def stress(self) -> np.ndarray | None:
        """(n,6): SXX SYY SZZ SXY SYZ SZX"""
        return self.blocks.get("STRESS")


def read(path: str | Path) -> FrdResults:
    path = Path(path)
    node_ids: list[int] = []
    node_xyz: list[list[float]] = []
    blocks: dict[str, dict[int, list[float]]] = {}
    steps: dict[str, float] = {}
    cur_name = None
    cur_time = 0.0
    cur_data: dict[int, list[float]] | None = None
    ncomp = 0
    with open(path, "r", errors="replace") as fh:
        in_nodes = False
        for line in fh:
            key = line[:5]
            if key == "    2":          # node block header "    2C"
                in_nodes = True
                continue
            if key == "    3":          # element block header
                in_nodes = False
                continue
            if line.startswith("  100"):   # result step header "  100CL ..."
                try:
                    cur_time = float(line[12:24])
                except ValueError:
                    cur_time = 0.0
                continue
            k3 = line[:3]
            if k3 == " -4":
                cur_name = line[5:13].strip()
                ncomp = int(line[13:18])
                cur_data = {}
                blocks[cur_name] = cur_data
                steps[cur_name] = cur_time
                continue
            if k3 == " -5" or k3 == " -2":
                continue
            if k3 == " -3":
                cur_name = None
                cur_data = None
                continue
            if k3 == " -1":
                if in_nodes and cur_data is None:
                    try:
                        node_ids.append(int(line[3:13]))
                        node_xyz.append([float(line[13:25]), float(line[25:37]), float(line[37:49])])
                    except ValueError:
                        pass
                    continue
                if cur_data is not None:
                    nid = int(line[3:13])
                    vals = []
                    pos = 13
                    rest = line.rstrip("\n")
                    while pos + 12 <= len(rest) + 1 and len(vals) < ncomp:
                        s = rest[pos:pos + 12]
                        if not s.strip():
                            break
                        vals.append(float(s))
                        pos += 12
                    cur_data[nid] = vals
    order = np.argsort(np.asarray(node_ids, dtype=np.int64), kind="stable")
    ids = np.asarray(node_ids, dtype=np.int64)[order]
    res = FrdResults(node_ids=ids, steps=steps)
    if len(node_xyz) == len(node_ids):
        res.coords = np.asarray(node_xyz, float)[order]
    for name, data in blocks.items():
        if not data:
            continue
        nc = max(len(v) for v in data.values())
        arr = np.full((len(ids), nc), np.nan)
        keys = np.fromiter(data.keys(), dtype=np.int64)
        idx = np.searchsorted(ids, keys)
        ok = (idx < len(ids)) & (ids[np.minimum(idx, len(ids) - 1)] == keys)
        for k, i, good in zip(keys, idx, ok):
            if good:
                v = data[int(k)]
                arr[i, :len(v)] = v
        res.blocks[name] = arr
    return res
