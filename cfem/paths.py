"""Locations that differ between the source tree and the frozen (PyInstaller) app."""
from __future__ import annotations

import sys
from pathlib import Path


def is_frozen() -> bool:
    return getattr(sys, "frozen", False) is True


def base_dir() -> Path:
    """Where bundled resources live: repo root, or PyInstaller's _internal."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent.parent


def runs_dir() -> Path:
    """Where analyses are written: repo/runs, or next to the executable."""
    if is_frozen():
        return Path(sys.executable).resolve().parent / "runs"
    return base_dir() / "runs"


def ccx_dir() -> Path:
    return base_dir() / "solver" / "ccx"
