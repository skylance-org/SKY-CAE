"""Headless flow runner, no window: mesh and solve the flow studies of a project.

    python -m cfd.batch project.skycae.json [study name ...] [--ranks N] [--remesh]

Results land in the same run folders the app uses, so Flow > Results > Load saved
results picks them up in a later session. Exit code 0 when every study finished.
"""
from __future__ import annotations

import sys
from pathlib import Path

from cfem.model import Model
from cfem.paths import runs_dir
from .pipeline import load_or_generate_mesh, run_study
from .study import CFDStudy, safe_name


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ranks = 0
    if "--ranks" in argv:
        i = argv.index("--ranks")
        ranks = int(argv[i + 1])
        del argv[i:i + 2]
    remesh = "--remesh" in argv
    argv = [a for a in argv if a != "--remesh"]
    if not argv:
        print(__doc__)
        return 2
    project = Path(argv[0])
    names = argv[1:]
    model = Model.load(project)
    studies = [CFDStudy.from_dict(d) for d in model.cfd_studies]
    if names:
        studies = [s for s in studies if s.name in names]
    if not studies:
        print("no flow studies selected")
        return 2
    stem = Path(model.step_path).stem if model.step_path else None
    ok = True
    for s in studies:
        wd = Path(s.result_dir) if s.result_dir else runs_dir() / (stem or Path(s.body_step).stem) / "cfd" / safe_name(s.name)
        print(f"=== {s.name}: {s.summary()}")
        try:
            fm, _ = load_or_generate_mesh(s, wd, log=print, force=remesh)
            res, run = run_study(s, fm, wd, log=print, ranks=ranks)
            s.result_dir = str(wd)
        except Exception as e:  # noqa: BLE001
            print(f"FAILED: {e}")
            ok = False
    # remember the result folders in the project
    model.cfd_studies = [s.to_dict() if s.name not in {t.name for t in studies} else
                         next(t for t in studies if t.name == s.name).to_dict()
                         for s in (CFDStudy.from_dict(d) for d in model.cfd_studies)]
    model.save(project)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
