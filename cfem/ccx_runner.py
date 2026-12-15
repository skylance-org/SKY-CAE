"""Run CalculiX as a subprocess and collect its output."""
from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .paths import ccx_dir

CCX_DIR = ccx_dir()


def find_ccx() -> Path:
    for name in ("ccx.exe", "ccx_static.exe"):
        p = CCX_DIR / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no ccx executable in {CCX_DIR}")


@dataclass
class RunResult:
    job: Path
    returncode: int
    seconds: float
    log: str
    finished: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    reactions: dict[str, list[float]] = field(default_factory=dict)

    @property
    def frd(self) -> Path:
        return self.job.with_suffix(".frd")

    @property
    def dat(self) -> Path:
        return self.job.with_suffix(".dat")


_CURRENT: dict = {"proc": None}
_CANCEL = __import__("threading").Event()


def cancel() -> None:
    """Kill the running ccx and mark the whole job as cancelled (the UI's cancel button).
    The flag outlives run(): a click between two load cases cancels the next one too."""
    _CANCEL.set()
    p = _CURRENT.get("proc")
    if p is not None and p.poll() is None:
        try:
            p.kill()
        except Exception:
            pass


def reset_cancel() -> None:
    """Clear the cancel flag at the start of a job (one job = all its load cases)."""
    _CANCEL.clear()


def cancelled() -> bool:
    return _CANCEL.is_set()


def _ram_gb(available: bool = False) -> float:
    """Physical memory of the machine in GB, or with `available` what is free for a new
    process now (free plus reclaimable cache); 0 when unknown."""
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = MS()
        ms.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return (ms.ullAvailPhys if available else ms.ullTotalPhys) / 1e9
    except Exception:
        return 0.0


def _private_gb(proc) -> float:
    """Committed (private) memory of a running process in GB, 0 when unavailable."""
    try:
        import ctypes
        import ctypes.wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        ctypes.windll.psapi.GetProcessMemoryInfo(wt.HANDLE(proc._handle), ctypes.byref(c), c.cb)
        return c.PrivateUsage / 1e9
    except Exception:
        return 0.0


def run(inp: str | Path, threads: int = 0, log=print, timeout: float | None = None,
        mem_limit: float | None = None) -> RunResult:
    """Run ccx on `inp`. `timeout` in s; `mem_limit` in GB of committed memory (default 90 % of
    the physical memory, 0 = no limit): above it the solver is stopped, see the loop."""
    inp = Path(inp)
    job = inp.with_suffix("")
    ccx = find_ccx()
    env = dict(os.environ)
    n = threads or max(1, (os.cpu_count() or 2) - 1)
    env["OMP_NUM_THREADS"] = str(n)
    env["CCX_NPROC_STIFFNESS"] = str(n)
    env["CCX_NPROC_RESULTS"] = str(n)
    env["NUMBER_OF_CPUS"] = str(n)
    env["PASTIX_MIXED_PRECISION"] = env.get("PASTIX_MIXED_PRECISION", "0")
    for ext in (".frd", ".dat", ".sta", ".cvg", ".12d"):
        f = job.with_suffix(ext)
        if f.exists():
            f.unlink()
    log(f"ccx: {ccx.name} -i {job.name}  (threads={n})")
    if _CANCEL.is_set():
        raise RuntimeError("cancelled by user")
    t0 = time.time()
    # errors="replace": a stray byte in ccx's output must not kill the reader thread
    proc = subprocess.Popen([str(ccx), "-i", job.name], cwd=str(job.parent), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    _CURRENT["proc"] = proc
    if _CANCEL.is_set():          # a cancel that landed between the check above and the start
        proc.kill()
    from collections import deque, Counter
    import queue
    import threading
    lines: deque[str] = deque(maxlen=4000)
    n_lines = 0
    peak_gb = 0.0
    if mem_limit is None:
        # what other programs leave free right now (a CAD program next to the solve counts),
        # never above 90 % of the machine
        mem_limit = min(0.9 * _ram_gb(), 0.95 * _ram_gb(available=True)) or 0.0
    warn_count: Counter = Counter()
    errors: list[str] = []
    killed = False

    # ccx prints nothing during a long factorisation, so the timeout is checked on a clock,
    # not per line: a reader thread feeds the lines and the loop waits on it in short steps
    q: queue.Queue = queue.Queue()

    def reader():
        try:
            for ln in proc.stdout:
                q.put(ln)
        finally:
            q.put(None)           # whatever happens, the loop below must see the end

    threading.Thread(target=reader, daemon=True).start()
    # everything ccx prints also goes to <job>.ccx.log on disk, so a long run can be watched
    # (iterative solver residuals, PaStiX statistics) and a crash leaves its last lines behind
    try:
        full_log = open(job.with_suffix(".ccx.log"), "w", encoding="utf-8", errors="replace")
    except OSError:
        full_log = None
    try:
        while True:
            try:
                line = q.get(timeout=5.0)
            except queue.Empty:
                if full_log:
                    full_log.flush()
                # PaStiX commits its whole factor at once, long before it touches it; a commit
                # beyond the physical memory ends in hours of swapping (a 17 h run on DH06), so
                # the solver is stopped at once with the size it asked for
                priv = _private_gb(proc)
                peak_gb = max(peak_gb, priv)
                if mem_limit and priv > mem_limit:
                    errors.append(f"*ERROR (C-FEM): the solver needs more than {priv:.0f} GB of memory, the machine "
                                  f"has {_ram_gb():.0f} GB; stopped before it starts swapping. Coarsen the mesh, "
                                  f"leave out parts, or use a machine with more memory")
                    proc.kill()
                    killed = True
                    break
                if timeout and time.time() - t0 > timeout:
                    errors.append(f"*ERROR (C-FEM): solver exceeded {timeout:.0f} s, killed")
                    proc.kill()
                    killed = True
                    break
                continue
            if line is None:
                break
            n_lines += 1
            line = line.rstrip("\n")
            lines.append(line)
            if full_log:
                full_log.write(line + "\n")
                if n_lines % 200 == 0:
                    full_log.flush()
            if "*ERROR" in line and len(errors) < 50:
                errors.append(line.strip())
                log("  " + line.strip())
            elif "*WARNING" in line:
                warn_count[line.strip()] += 1
            elif "Job finished" in line or (line.strip().startswith("increment") and "attempt" in line):
                log("  " + line.strip())
            # a solver stuck in a warning loop floods stdout; stop it
            mc = warn_count.most_common(1)
            if n_lines > 2_000_000 and mc and mc[0][1] >= 100_000:
                errors.append("*ERROR (C-FEM): solver flooded output with repeated warnings, killed")
                proc.kill()
                killed = True
                break
            if timeout and time.time() - t0 > timeout:
                errors.append(f"*ERROR (C-FEM): solver exceeded {timeout:.0f} s, killed")
                proc.kill()
                killed = True
                break
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        errors.append("*ERROR (C-FEM): killed on timeout")
    except BaseException:
        proc.kill()               # never leave a solver running behind an exception
        raise
    finally:
        if full_log:
            full_log.close()
        _CURRENT["proc"] = None
    if _CANCEL.is_set():
        errors.append("*ERROR (C-FEM): cancelled by user")
        killed = True
    text = "\n".join(lines)
    secs = time.time() - t0
    warnings = [f"{w}  (x{c})" if c > 1 else w for w, c in warn_count.most_common(50)]
    rc = proc.returncode
    if not killed and rc not in (0, None):
        # a solver that dies without an *ERROR line (SPOOLES past its integer range, out of
        # memory, access violation) would otherwise look like an unexplained stop
        msg = f"*ERROR (C-FEM): ccx exited with code {rc} (0x{rc & 0xFFFFFFFF:08X})"
        if not errors:
            msg += "; no *ERROR line, the solver crashed (out of memory or beyond its limits)"
        errors.append(msg)
    own = [e for e in errors if e.startswith("*ERROR (C-FEM)")]
    if own:
        text += "\n" + "\n".join(own)      # the diagnosis is the last line of the log
    finished = "Job finished" in text and job.with_suffix(".frd").exists()
    res = RunResult(job=job, returncode=rc, seconds=secs, log=text,
                    finished=finished, errors=errors, warnings=warnings)
    res.reactions = read_reactions(res.dat)
    note = "" if finished or rc in (0, None) else f" (exit code {rc}, 0x{rc & 0xFFFFFFFF:08X})"
    log(f"ccx: {'finished' if finished else 'FAILED'} in {secs:.1f} s{note}, peak memory {peak_gb:.1f} GB")
    return res


_RE_TOT = re.compile(r"total force \(fx,fy,fz\) for set (\S+) and time")


def read_reactions(dat: Path) -> dict[str, list[float]]:
    """Totals of reaction forces written by *NODE PRINT, TOTALS=ONLY."""
    out: dict[str, list[float]] = {}
    if not dat.exists():
        return out
    lines = dat.read_text(errors="replace").splitlines()
    for i, line in enumerate(lines):
        m = _RE_TOT.search(line)
        if m:
            for j in range(i + 1, min(i + 4, len(lines))):
                parts = lines[j].split()
                if len(parts) >= 3:
                    try:
                        out[m.group(1).upper()] = [float(parts[0]), float(parts[1]), float(parts[2])]
                        break
                    except ValueError:
                        continue
    return out
