"""Validate telemetry and print Gustafson weak-scaling metrics."""

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from itertools import pairwise, product
from pathlib import Path

from bench import NS, ROOT, WORKERS, serial_fraction

REPEATS = {1: 3, 2: 2, 3: 2, 4: 1}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_usage(row, system):
    require(isinstance(row["pid"], int) and row["pid"] > 0, "Invalid PID")
    require(row["peak_rss_bytes"] > 0, "Missing peak RSS")
    for key in ("user_s", "system_s", "ru_maxrss", "ru_nvcsw", "ru_nivcsw"):
        value = row[key]
        if system == "Windows" and key.startswith("ru_"):
            require(value is None, f"Unexpected Windows {key}")
        else:
            require(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0,
                    f"Invalid usage counter {key}")


def workload(task, p, size, row):
    if task == 4:
        count = round(math.sqrt(p) * size)
        require(row["particles"] == count and row["steps"] == 25, "Invalid N-body workload")
        return 25 * count * (count - 1), 25 * size * (size - 1)
    if task == 2:
        count = max(512, round(size / 512) * 512)
        require(row["sweeps"] == 40 and row["bytes_per_worker"] == 8 * count,
                "Invalid memory workload")
        return p * count * 40, count * 40
    return p * size, size


def validate_task(task, rows, profile):
    modes = ("queue", "shared_memory") if task == 4 else ("default",)
    expected = list(product(modes, WORKERS, range(1, REPEATS[task] + 1)))
    observed = [(row["mode"], row["p"], row["trial"]) for row in rows]
    require(observed == expected, f"Task {task}: invalid trial grid")
    size = rows[0]["base_size"]
    require(isinstance(size, int) and size > 0, f"Task {task}: invalid base size")
    baseline = {
        mode: statistics.median(row["Tp_ns"] for row in rows if row["mode"] == mode and row["p"] == 1)
        for mode in modes
    }
    hashes = defaultdict(set)
    for row in rows:
        p, mode = row["p"], row["mode"]
        require(row["profile"] == profile and row["task"] == task and row["base_size"] == size,
                f"Task {task}: inconsistent metadata")
        work, base_work = workload(task, p, size, row)
        require(row["work_per_worker_base"] == base_work and row["work"] == work
                and math.isclose(row["W_ratio"], work / base_work),
                f"Task {task}: workload mismatch")
        phases = [row[key] for key in ("Tsetup_ns", "Tparallel_ns", "Treduce_ns")]
        elapsed = row["end_ns"] - row["start_ns"]
        require(all(isinstance(value, int) and value >= 0 for value in phases)
                and sum(phases) == elapsed == row["Tp_ns"] and elapsed > 0,
                f"Task {task}: invalid timestamps or phases")
        alpha = serial_fraction(row)
        require(math.isclose(row["alpha"], alpha)
                and math.isclose(row["Sscaled"], p - alpha * (p - 1))
                and math.isclose(row["Eweak"], baseline[mode] / elapsed),
                f"Task {task}: invalid scaling metrics")
        pids = {worker["pid"] for worker in row["workers"]}
        require(len(pids) == len(row["workers"]) == p and sorted(pids) == row["worker_pids"]
                and row["parent"]["pid"] not in pids, f"Task {task}: invalid worker PID list")
        require(row["os"] in ("Windows", "Linux", "Darwin"), "Unknown telemetry platform")
        for item in (row["parent"], *row["workers"]):
            check_usage(item, row["os"])
        require(re.fullmatch(r"[0-9a-f]{64}", row["sha256"]), f"Task {task}: invalid SHA-256")
        hashes[p].add(row["sha256"])
    for p, digests in hashes.items():
        require(len(digests) == 1, f"Task {task}, p={p}: mismatching output hashes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=ROOT / "logs")
    parser.add_argument("--quick", action="store_true", help="validate quick runs without the runtime gate")
    args = parser.parse_args()
    profile = "quick" if args.quick else "full"
    all_rows = []
    try:
        for task in REPEATS:
            with (args.logs / f"task{task}.jsonl").open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            validate_task(task, rows, profile)
            all_rows.extend(rows)
        require(all(left["end_ns"] <= right["start_ns"] for left, right in pairwise(all_rows)),
                "Trial timelines overlap or are out of order")
    except (OSError, ValueError, TypeError, KeyError, ZeroDivisionError) as error:
        print(f"Validation failed: {error}", file=sys.stderr)
        return 1

    total = sum(row["Tp_ns"] for row in all_rows) / NS
    print(f"Profile: {profile}")
    print("Alpha = (setup + reduction) / wall time. Eweak uses median p=1 per mode.")
    print("Task Mode             p Run   W(p)/W1      Tp(s)    Alpha    Eweak   Sscaled")
    print("-" * 75)
    for row in all_rows:
        print(f"{row['task']:>4} {row['mode']:<13} {row['p']:>3} {row['trial']:>3} "
              f"{row['W_ratio']:>9.3f} {row['Tp_ns'] / NS:>10.4f} {row['alpha']:>8.4f} "
              f"{row['Eweak']:>8.4f} {row['Sscaled']:>9.4f}")
    print()
    print("N-body Queue and SharedMemory hashes match at p=1, 2, 4, 8.")
    print(f"Cumulative measured trial time: {total:.3f}s")
    if args.quick:
        print("95-minute runtime gate: skipped for quick validation.")
        return 0
    if total < 5700:
        print("95-minute runtime gate: FAIL (requires at least 5700s).")
        return 1
    print("95-minute runtime gate: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
