# PyInstaller spec for SKY-CAE (one-folder build): structure (CalculiX) and flow (SU2).
# Build with:  .venv\Scripts\pyinstaller skycae.spec --noconfirm
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH)
site = Path(sys.prefix) / "Lib" / "site-packages"

datas = [
    (str(ROOT / "cfem" / "materials" / "library.yaml"), "cfem/materials"),
    (str(ROOT / "solver" / "ccx"), "solver/ccx"),
    (str(ROOT / "solver" / "su2"), "solver/su2"),
]
binaries = []
hiddenimports = ["gmsh", "pyvistaqt", "PySide6.QtPrintSupport", "vtkmodules.util.data_model",
                 "vtkmodules.util.execution_model", "matplotlib.backends.backend_qtagg",
                 "matplotlib.backends.backend_agg", "scipy.spatial", "cfd", "cfd.study", "cfd.domain", "cfd.pipeline",
                 "cfd.su2_config", "cfd.su2_runner", "cfd.results", "cfd.mapping", "cfd.report", "cfd.atmosphere",
                 "cfd.validation", "cfd.validation.shapes", "cfd.flowviz", "cfd.layers", "cfd.batch"]

# gmsh ships gmsh.py + gmsh-<ver>.dll side by side in site-packages
for dll in site.glob("gmsh-*.dll"):
    binaries.append((str(dll), "."))

for pkg in ("pyvista", "pyvistaqt", "vtkmodules", "matplotlib"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    [str(ROOT / "cfem" / "app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "PyQt5", "PyQt6", "matplotlib.tests", "scipy.spatial.cKDTree_test"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SKY-CAE",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=os.environ.get("CFEM_CONSOLE", "0") == "1",
    icon=None,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="SKY-CAE")
