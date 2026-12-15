"""Headless batch with the Delaunay 3D mesher instead of HXT (HXT can crash on
assemblies with sliver faces). Same arguments as python -m cfem.batch."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cfem.pipeline as pipeline                       # noqa: E402
from cfem.mesh import MeshSettings                     # noqa: E402

_orig = pipeline.mesh_settings


def _delaunay(model):
    s = _orig(model)
    s.algorithm_3d = 1
    return s


pipeline.mesh_settings = _delaunay
from cfem.batch import main                            # noqa: E402

sys.exit(main())
