"""Run SU2_CFD as a subprocess (through MS-MPI's mpiexec when available), stream
its output to a log file, follow history.csv while it runs and judge convergence."""
from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cfem.paths import base_dir


def su2_dir() -> Path:
    return base_dir() / "solver" / "su2"


def find_su2() -> Path:
    p = su2_dir() / "SU2_CFD.exe"
    if not p.exists():
        raise FileNotFoundError(f"SU2_CFD.exe not found in {su2_dir()}")
    return p


def find_mpiexec() -> Path | None:
    # the copy shipped next to SU2_CFD.exe first (mpiexec, smpd, msmpi.dll, msmpires.dll of MS-MPI 10.1):
    # the app then needs no MS-MPI installation and mpiexec always matches the msmpi.dll SU2 loads
    cands = [su2_dir() / "mpiexec.exe",
             Path(os.environ.get("MSMPI_BIN", "")) / "mpiexec.exe",
             Path(r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe")]
    for c in cands:
        if c.name == "mpiexec.exe" and c.exists():
            return c
    from shutil import which
    w = which("mpiexec")
    return Path(w) if w else None


def physical_cores() -> int:
    """Physical cores (SU2 gains nothing from hyper-threads); logical / 2 as a fallback."""
    try:
        import ctypes
        import ctypes.wintypes as wt

        class SLPI(ctypes.Structure):
            _fields_ = [("ProcessorMask", ctypes.c_size_t), ("Relationship", ctypes.c_int),
                        ("Reserved", ctypes.c_ulonglong * 2)]
        n = wt.DWORD(0)
        ctypes.windll.kernel32.GetLogicalProcessorInformation(None, ctypes.byref(n))
        buf = (SLPI * (n.value // ctypes.sizeof(SLPI)))()
        if ctypes.windll.kernel32.GetLogicalProcessorInformation(buf, ctypes.byref(n)):
            cores = sum(1 for e in buf if e.Relationship == 0)   # RelationProcessorCore
            if cores:
                return cores
    except Exception:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


# ------------------------------------------------------------------ history
@dataclass
class History:
    columns: list[str] = field(default_factory=list)
    data: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    def col(self, *names) -> np.ndarray | None:
        for n in names:
            if n in self.columns:
                return self.data[:, self.columns.index(n)]
        return None

    @property
    def n(self) -> int:
        return int(self.data.shape[0])

    @property
    def residual(self) -> np.ndarray | None:
        return self.col("rms[P]", "rms[Rho]", "rms[U]", "rms[RhoU]")

    @property
    def iteration(self) -> np.ndarray | None:
        return self.col("Inner_Iter", "Time_Iter", "Outer_Iter")


def read_history(path: Path) -> History:
    """history.csv as it is now (a half-written last line is dropped)."""
    h = History()
    if not path.exists():
        return h
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return h
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return h
    h.columns = [c.strip().strip('"') for c in lines[0].split(",")]
    rows = []
    for l in lines[1:]:
        parts = l.split(",")
        if len(parts) != len(h.columns):
            continue
        try:
            rows.append([float(p) for p in parts])
        except ValueError:
            continue
    h.data = np.asarray(rows, float) if rows else np.zeros((0, len(h.columns)))
    return h


def verdict(h: History, window: int = 200, flat_tol: float = 0.005, orders: float = 3.0,
            residual_start: float | None = None) -> dict:
    """Iterative convergence from the history: residual drop in orders of magnitude,
    drag flatness over the last `window` iterations (relative half-range), and a
    status: converged | oscillating | stalled | diverged | short. `residual_start`:
    the residual the whole run started from (a staged run restarts from a solution,
    its own first lines are already low)."""
    out = dict(status="short", iterations=h.n, residual_drop=0.0, drag_flatness=None, drag_amplitude=None,
               drag=None, lift=None, side=None)
    if h.n < 10:
        return out
    r = h.residual
    cd, cl, cs = h.col("CD"), h.col("CL"), h.col("CSF")
    if r is not None:
        start = r[: min(10, h.n)].max() if residual_start is None else max(residual_start, r[: min(10, h.n)].max())
        out["residual_drop"] = float(start - r[-min(50, h.n):].mean())
        if not np.isfinite(r[-1]) or r[-1] > r[: min(10, h.n)].max() + 2:
            out["status"] = "diverged"
            return out
    if cd is None or not np.isfinite(cd[-1]):
        out["status"] = "diverged" if cd is not None else "short"
        return out
    out["drag"], out["lift"], out["side"] = float(cd[-1]), (float(cl[-1]) if cl is not None else None), \
        (float(cs[-1]) if cs is not None else None)
    if h.n < window:
        return out
    seg = cd[-window:]
    ref = max(abs(float(np.mean(seg))), 1e-12)
    half_range = 0.5 * float(seg.max() - seg.min())
    out["drag_flatness"] = half_range / ref
    out["drag_amplitude"] = half_range
    # mean and swing of the three force coefficients over the window: a steady solver on a shedding wake
    # ends on an arbitrary snapshot, the mean is the number to quote (MK06 rocket, 2026-11-10: 5.98 +- 0.74 N)
    out["drag_mean"] = float(np.mean(seg))
    for key, col in (("lift", cl), ("side", cs)):
        if col is not None and len(col) >= window:
            out[f"{key}_mean"] = float(np.mean(col[-window:]))
            out[f"{key}_amplitude"] = 0.5 * float(col[-window:].max() - col[-window:].min())
    # trend over the window: a drift larger than the tolerance means not settled yet
    x = np.arange(window)
    slope = float(np.polyfit(x, seg, 1)[0]) * window / ref
    flat = out["drag_flatness"] <= flat_tol and abs(slope) <= flat_tol
    if flat and out["residual_drop"] >= orders:
        out["status"] = "converged"
    elif flat:
        out["status"] = "stalled"              # forces flat, residual did not drop far: usually fine
    elif out["drag_flatness"] <= 0.1 and abs(slope) <= flat_tol:
        out["status"] = "oscillating"
    else:
        out["status"] = "running"
    return out


# ---------------------------------------------------------------------- run
@dataclass
class RunResult:
    workdir: Path
    returncode: int
    seconds: float
    finished: bool
    log_tail: str
    errors: list[str] = field(default_factory=list)
    history: History = field(default_factory=History)
    verdict: dict = field(default_factory=dict)
    ranks: int = 1

    @property
    def surface(self) -> Path:
        return self.workdir / "surface_flow.vtu"

    @property
    def volume(self) -> Path:
        return self.workdir / "flow.vtu"


_CURRENT: dict = {"proc": None}
_CANCEL = threading.Event()


def cancel() -> None:
    _CANCEL.set()
    p = _CURRENT.get("proc")
    if p is not None and p.poll() is None:
        _kill_tree(p)


def reset_cancel() -> None:
    _CANCEL.clear()


def cancelled() -> bool:
    return _CANCEL.is_set()


def _kill_tree(proc) -> None:
    """mpiexec's children (the SU2 ranks) survive a plain kill: take the whole tree down."""
    try:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=30)
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


def run(cfg: Path, ranks: int = 0, log=print, on_progress=None, timeout: float | None = None,
        poll: float = 2.0) -> RunResult:
    """Run SU2 on `cfg` in its folder. `on_progress(verdict_dict)` is called every
    `poll` seconds with the state read from history.csv."""
    cfg = Path(cfg)
    workdir = cfg.parent
    exe = find_su2()
    mpi = find_mpiexec()
    n = ranks or physical_cores()
    if mpi is not None and n > 1:
        cmd = [str(mpi), "-n", str(n), str(exe), cfg.name]
    else:
        n = 1
        cmd = [str(exe), cfg.name]
    for f in ("history.csv", "surface_flow.vtu", "flow.vtu"):
        p = workdir / f
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
    log(f"SU2: {' '.join(Path(c).name if i < 3 else c for i, c in enumerate(cmd))}  ({n} ranks)")
    if _CANCEL.is_set():
        raise RuntimeError("cancelled by user")
    t0 = time.time()
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.Popen(cmd, cwd=str(workdir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    _CURRENT["proc"] = proc
    from collections import deque
    import queue
    tail: deque[str] = deque(maxlen=400)
    errors: list[str] = []
    q: queue.Queue = queue.Queue()

    def reader():
        try:
            for ln in proc.stdout:
                q.put(ln)
        finally:
            q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    try:
        full = open(workdir / "su2.log", "w", encoding="utf-8", errors="replace")
    except OSError:
        full = None
    last_poll = 0.0
    killed = False
    hist = History()
    try:
        while True:
            try:
                line = q.get(timeout=0.5)
            except queue.Empty:
                line = ""
            if line is None:
                break
            if line:
                line = line.rstrip("\n")
                tail.append(line)
                if full:
                    full.write(line + "\n")
                low = line.lower()
                if (("error" in low and "error estimate" not in low and "error analysis" not in low)
                        or "diverged" in low or "nan detected" in low) and len(errors) < 30:
                    errors.append(line.strip())
                    log("  " + line.strip())
            now = time.time()
            if now - last_poll >= poll:
                last_poll = now
                if full:
                    full.flush()
                hist = read_history(workdir / "history.csv")
                if on_progress and hist.n:
                    v = verdict(hist)
                    v["seconds"] = now - t0
                    on_progress(v)
                if timeout and now - t0 > timeout:
                    errors.append(f"SKY-CAE: solver exceeded {timeout:.0f} s, stopped")
                    _kill_tree(proc)
                    killed = True
                    break
                if _CANCEL.is_set():
                    _kill_tree(proc)
                    killed = True
                    break
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        errors.append("SKY-CAE: killed on timeout")
    except BaseException:
        _kill_tree(proc)
        raise
    finally:
        if full:
            full.close()
        _CURRENT["proc"] = None
    if _CANCEL.is_set():
        errors.append("SKY-CAE: cancelled by user")
        killed = True
    secs = time.time() - t0
    hist = read_history(workdir / "history.csv")
    v = verdict(hist)
    rc = proc.returncode
    finished = (workdir / "surface_flow.vtu").exists() and not killed and rc in (0, None)
    if not killed and rc not in (0, None):
        errors.append(f"SKY-CAE: SU2 exited with code {rc}")
    log(f"SU2: {'finished' if finished else 'FAILED'} in {secs:.0f} s, {hist.n} iterations, {v['status']}, "
        f"residual drop {v['residual_drop']:.1f} orders")
    return RunResult(workdir, rc if rc is not None else -1, secs, finished, "\n".join(tail), errors, hist, v, n)
