# -*- coding: utf-8 -*-
"""Watchdog runner: run a command, watch its log for progress; if it stalls
(no new progress line for STALL seconds) kill and retry with a fresh process.
MPS backward on this workstation intermittently deadlocks; fresh processes
usually recover. Usage:
  python run_retry.py STALL MAXTRY -- <cmd...>   (log via env RETRY_LOG)
"""
import os
import subprocess
import sys
import time
from pathlib import Path

STALL = float(sys.argv[1])
MAXTRY = int(sys.argv[2])
assert sys.argv[3] == "--"
cmd = sys.argv[4:]
log = Path(os.environ.get("RETRY_LOG", "/tmp/retry.log"))

for attempt in range(1, MAXTRY + 1):
    log.write_text("")
    p = subprocess.Popen(cmd, stdout=open(log, "ab"), stderr=subprocess.STDOUT)
    last_size = 0
    last_change = time.time()
    done = False
    while True:
        time.sleep(10)
        if p.poll() is not None:
            done = p.returncode == 0
            break
        try:
            sz = log.stat().st_size
        except FileNotFoundError:
            sz = 0
        if sz != last_size:
            last_size = sz
            last_change = time.time()
        elif time.time() - last_change > STALL:
            print(f"[retry] attempt {attempt} stalled {STALL}s -> kill", flush=True)
            p.kill()
            p.wait()
            break
    if done:
        print(f"[retry] attempt {attempt} SUCCESS", flush=True)
        sys.exit(0)
    print(f"[retry] attempt {attempt} failed (rc={p.returncode})", flush=True)
print("[retry] ALL ATTEMPTS FAILED", flush=True)
sys.exit(1)
