# -*- coding: utf-8 -*-
"""Watchdog supervisor: run a phase as a subprocess; kill+retry if the child
exceeds an RSS cap or stalls (no log growth). Phases checkpoint themselves, so
a retry resumes instead of restarting from zero. This guarantees a memory
explosion can never silently stall the whole project.

Usage:
  python supervisor.py --cap 8 --stall 420 --tries 3 --log logs/x.log -- <cmd...>
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import psutil

import memory_guard as mg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=8.0, help="child RSS cap GB")
    ap.add_argument("--stall", type=float, default=420.0, help="no-log-growth seconds")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--log", required=True)
    ap.add_argument("cmd", nargs="+")
    args = ap.parse_args()
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, args.tries + 1):
        mg.log(f"supervisor:{log.name}", f"attempt{attempt}_start")
        with open(log, "ab") as lf:
            p = subprocess.Popen(args.cmd, stdout=lf, stderr=subprocess.STDOUT)
        proc = psutil.Process(p.pid)
        last_size, last_change = -1, time.time()
        reason = None
        while True:
            time.sleep(5)
            rc = p.poll()
            if rc is not None:
                reason = "exit" if rc == 0 else f"rc={rc}"
                break
            try:
                rss = proc.memory_info().rss / 1e9
            except psutil.NoSuchProcess:
                reason = "gone"
                break
            if rss > args.cap:
                reason = f"rss_cap {rss:.1f}GB"
                p.kill()
                break
            try:
                sz = log.stat().st_size
            except FileNotFoundError:
                sz = 0
            if sz != last_size:
                last_size, last_change = sz, time.time()
            elif time.time() - last_change > args.stall:
                reason = "stall"
                p.kill()
                break
        try:
            p.wait(timeout=30)
        except Exception:
            p.kill()
        mg.release()
        mg.log(f"supervisor:{log.name}", f"attempt{attempt}_{reason}")
        print(f"[supervisor] attempt {attempt}: {reason}", flush=True)
        if reason == "exit":
            return 0
        time.sleep(5)
    print("[supervisor] ALL TRIES FAILED", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
