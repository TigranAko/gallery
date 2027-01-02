#!/usr/bin/env python3
"""Run a heavy NPU/QNN test with a strict thermal and memory watchdog.

The phone must never be left compiling unattended: QNN graph prepare can pin
the CPU+NPU for many minutes and overheat the battery until Android starts
killing apps.  This wrapper:

  * refuses to start unless the phone is cool enough;
  * runs the command in its own process group in the foreground;
  * polls thermal zones/memory every second and kills the whole group as soon
    as a threshold is crossed, on timeout, or when the log grows too large;
  * never detaches; when it returns, nothing from the test is left running.

Usage:
  scripts/guard_npu_run.py [--timeout 120] [--log FILE] [--wait 120] -- CMD...

Exit codes: 0 command finished, 124 timeout/kill by guard, 125 unsafe start.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time

THERMAL_ROOT = "/sys/class/thermal"

# Temperatures are degrees Celsius. Values are deliberately conservative for
# Poco F6 (SM8635): the SoC already throttles near 80-90 C, and sustained
# battery temperature above ~40 C is what makes Android kill background apps.
START_LIMITS = {
    "battery": 37.5,
    "cpu_therm": 46.0,
    "cpuss": 58.0,
    "nsp": 58.0,
    "gpu": 58.0,
    "cpu": 65.0,
}
KILL_LIMITS = {
    "battery": 40.5,
    "cpu_therm": 55.0,
    "cpuss": 90.0,
    "nsp": 82.0,
    "gpu": 82.0,
    "cpu": 102.0,
    "pm": 70.0,
}
# OpenCode (~600 MB) and Termux (~200 MB) stay resident while tests run, so
# the old 3400 MB test-process allowance left too little headroom on a 12 GB
# phone.  Budget ~2200 MB for the NPU test itself (3400 - 900 - ~300 margin)
# and abort early if the system as a whole gets tight.
MIN_AVAILABLE_MB = int(os.environ.get("F6_GUARD_MIN_AVAIL_MB", "1500"))
MAX_RSS_MB = int(os.environ.get("F6_GUARD_MAX_RSS_MB", "2200"))
# RSS ignores pages already moved to zram/swap; total (RSS + VmSwap) is the
# process' real memory footprint and what actually pressures the device.
MAX_TOTAL_MB = int(os.environ.get("F6_GUARD_MAX_TOTAL_MB", "0"))
MAX_LOG_MB = 150


def group_memory_mb(pgid: int) -> tuple[float, float]:
    """(resident, resident + swapped) memory of the test process group."""
    pages = 0
    swap_kb = 0
    page_kb = os.sysconf("SC_PAGE_SIZE") // 1024
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as f:
                stat = f.read().decode("ascii", "replace")
            right = stat.rfind(")")
            if right < 0:
                continue
            fields = stat[right + 2 :].split()
            pgrp = int(fields[2])
            if pgrp != pgid:
                continue
            with open(f"/proc/{name}/statm", "rb") as f:
                resident = int(f.read().split()[1])
            pages += resident
            with open(f"/proc/{name}/status", "rb") as f:
                for line in f:
                    if line.startswith(b"VmSwap:"):
                        swap_kb += int(line.split()[1])
                        break
        except (OSError, ValueError, IndexError):
            continue
    rss_mb = pages * page_kb / 1024.0
    return rss_mb, rss_mb + swap_kb / 1024.0


def classify(name: str) -> str | None:
    if name == "battery":
        return "battery"
    if name == "cpu_therm":
        return "cpu_therm"
    if name.startswith("cpuss"):
        return "cpuss"
    if name.startswith("nsph"):
        return "nsp"
    if name.startswith("gpuss"):
        return "gpu"
    if name.startswith("cpu-"):
        return "cpu"
    if name.startswith(("pm8550", "pm7550", "pm8010", "pmr735a", "pmxr2230")):
        return "pm"
    return None


def read_temps() -> dict[str, float]:
    temps: dict[str, float] = {}
    try:
        entries = os.listdir(THERMAL_ROOT)
    except OSError:
        return temps
    for entry in entries:
        if not entry.startswith("thermal_zone"):
            continue
        base = os.path.join(THERMAL_ROOT, entry)
        try:
            with open(base + "/type", "r") as f:
                ztype = f.read().strip()
            with open(base + "/temp", "r") as f:
                raw = int(f.read().strip())
        except (OSError, ValueError):
            continue
        # Ignore unpopulated sensors (often -273000 mC).
        if raw < -100000:
            continue
        kind = classify(ztype)
        if kind is None:
            continue
        value = raw / 1000.0
        if value > temps.get(kind, -1e9):
            temps[kind] = value
    return temps


def available_mb() -> int:
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return 10**9


def fmt_temps(temps: dict[str, float]) -> str:
    keys = ["battery", "cpu_therm", "cpuss", "cpu", "gpu", "nsp", "pm"]
    return " ".join(f"{k}={temps[k]:.1f}C" for k in keys if k in temps)


def check_limits(temps: dict[str, float], limits: dict[str, float]) -> str | None:
    for kind, limit in limits.items():
        if kind in temps and temps[kind] >= limit:
            return f"{kind}={temps[kind]:.1f}C >= {limit:.1f}C"
    return None


def kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.1)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--log", default=None)
    parser.add_argument("--wait", type=int, default=0,
                        help="wait up to N seconds for a safe starting temperature")
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        parser.error("missing command")
    timeout = max(5, min(args.timeout, 600))

    # Pre-flight cool-down check.
    wait_start = time.time()
    while True:
        temps = read_temps()
        reason = check_limits(temps, START_LIMITS)
        if reason is None:
            break
        waited = time.time() - wait_start
        if waited >= max(0, args.wait):
            print(f"guard: refusing to start, too hot ({reason}); {fmt_temps(temps)}",
                  file=sys.stderr, flush=True)
            return 125
        time.sleep(5)
    print(f"guard: start ok, {fmt_temps(temps)}, timeout={timeout}s",
          flush=True)

    out = open(args.log, "wb") if args.log else None
    start = time.time()
    proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT,
                            start_new_session=True)
    peak: dict[str, float] = {}
    peak_rss_mb = 0.0
    peak_total_mb = 0.0
    kill_reason: str | None = None
    while proc.poll() is None:
        time.sleep(1.0)
        temps = read_temps()
        for k, v in temps.items():
            if v > peak.get(k, -1e9):
                peak[k] = v
        elapsed = time.time() - start
        rss_mb, total_mb = group_memory_mb(proc.pid)
        peak_rss_mb = max(peak_rss_mb, rss_mb)
        peak_total_mb = max(peak_total_mb, total_mb)
        kill_reason = check_limits(temps, KILL_LIMITS)
        if kill_reason is None and available_mb() < MIN_AVAILABLE_MB:
            kill_reason = f"MemAvailable<{MIN_AVAILABLE_MB}MB"
        if kill_reason is None and rss_mb > MAX_RSS_MB:
            kill_reason = f"process RSS>{MAX_RSS_MB}MB (now {rss_mb:.0f}MB)"
        if (kill_reason is None and MAX_TOTAL_MB > 0 and
                total_mb > MAX_TOTAL_MB):
            kill_reason = (f"process RSS+swap>{MAX_TOTAL_MB}MB "
                           f"(now {total_mb:.0f}MB)")
        if kill_reason is None and args.log:
            try:
                if os.path.getsize(args.log) > MAX_LOG_MB * 1024 * 1024:
                    kill_reason = f"log>{MAX_LOG_MB}MB"
            except OSError:
                pass
        if kill_reason is None and elapsed >= timeout:
            kill_reason = f"timeout>{timeout}s"
        if kill_reason is not None:
            kill_group(proc)
            break
    rc = proc.wait()
    if out:
        out.close()
    elapsed = time.time() - start
    final = read_temps()
    if kill_reason is not None:
        print(f"guard: killed ({kill_reason}) after {elapsed:.1f}s; "
              f"peak_rss={peak_rss_mb:.0f}MB peak_total={peak_total_mb:.0f}MB; "
              f"peak: {fmt_temps(peak)}; now: {fmt_temps(final)}",
              file=sys.stderr, flush=True)
        return 124
    print(f"guard: finished rc={rc} in {elapsed:.1f}s; "
          f"peak_rss={peak_rss_mb:.0f}MB peak_total={peak_total_mb:.0f}MB; "
          f"peak: {fmt_temps(peak)}; now: {fmt_temps(final)}",
          flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
