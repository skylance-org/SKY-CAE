r"""Mean and swing of the force coefficients over the last N iterations of SU2 history files:
    python tools\cfd_history_stats.py <history.csv> [...] [--last 600] [--q Pa] [--area m2]"""
from __future__ import annotations

import sys

import numpy as np

args = sys.argv[1:]
last = int(args[args.index("--last") + 1]) if "--last" in args else 600
q = float(args[args.index("--q") + 1]) if "--q" in args else 1.0
A = float(args[args.index("--area") + 1]) if "--area" in args else 1.0
files = [a for a in args if a.endswith(".csv")]
for f in files:
    rows = [line.split(",") for line in open(f, encoding="utf-8", errors="replace") if line.strip()]
    hdr = [h.strip().strip('"') for h in rows[0]]
    data = np.array([[float(x) for x in r] for r in rows[1:] if len(r) == len(hdr)])
    print(f"== {f}: {len(data)} iterations")
    for name in ("CD", "CL", "CSF"):
        if name not in hdr:
            continue
        v = data[:, hdr.index(name)]
        for n in (last, last // 2):
            s = v[-n:]
            print(f"  {name} last {n:4d}: mean {s.mean():+.4f} ({s.mean() * q * A:+.2f} N), min {s.min():+.4f}, "
                  f"max {s.max():+.4f}, half-range {(s.max() - s.min()) / 2 * q * A:.2f} N")
