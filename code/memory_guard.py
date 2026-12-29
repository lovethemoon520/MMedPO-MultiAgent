# -*- coding: utf-8 -*-
"""Memory governance for the final project (prevents OOM-induced slowdown/stop).

Principles:
  * ONE model resident at a time; explicit release between phases;
  * pre-load headroom check (wait/gc until enough free RAM);
  * periodic in-loop release;
  * telemetry CSV (RSS / swap / free) for the report's efficiency evidence.
"""
import ctypes
import gc
import os
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
TEL = ROOT / "logs" / "memory_telemetry.csv"


def _proc():
    return psutil.Process(os.getpid())


def rss_gb():
    return _proc().memory_info().rss / 1e9


def sys_mem():
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    return vm.available / 1e9, sw.used / 1e9


def release():
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:  # macOS: relieve malloc pressure
        lib = ctypes.CDLL("libmalloc.dylib")
        lib.malloc_zone_pressure_relief(0, 0)
    except Exception:
        pass


def log(phase, action=""):
    TEL.parent.mkdir(parents=True, exist_ok=True)
    new = not TEL.exists()
    avail, swap = sys_mem()
    with open(TEL, "a") as f:
        if new:
            f.write("ts,phase,rss_gb,sys_available_gb,swap_used_gb,action\n")
        f.write(f"{time.time():.0f},{phase},{rss_gb():.2f},{avail:.2f},{swap:.2f},{action}\n")


def check(phase, budget_gb=6.0):
    """Release if this process exceeds budget; always telemetry."""
    r = rss_gb()
    act = ""
    if r > budget_gb:
        release()
        r = rss_gb()
        act = "released"
    log(phase, act)
    return r


def wait_headroom(phase, need_gb=3.0, timeout_s=300):
    """Before loading a model: ensure system has headroom; gc/wait bounded."""
    t0 = time.time()
    while True:
        avail, swap = sys_mem()
        if avail >= need_gb:
            log(phase, f"headroom_ok avail={avail:.1f}")
            return True
        release()
        log(phase, f"wait_headroom avail={avail:.1f}")
        if time.time() - t0 > timeout_s:
            log(phase, "headroom_timeout_proceed")
            return False
        time.sleep(5)


def every(phase, step, n=20):
    if step % n == 0:
        check(phase)
