"""Shared timing, telemetry, calibration and JSONL output."""

import argparse
import getpass
import hashlib
import json
import multiprocessing as mp
import os
import platform
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

try:
    import resource
except ImportError:
    resource = None

ROOT = Path(__file__).resolve().parent
WORKERS = (1, 2, 4, 8)
NS = 1_000_000_000
CTX = mp.get_context("spawn")


def seed(worker):
    try:
        login = os.getlogin()
    except OSError:
        login = getpass.getuser()
    identity = f"{platform.node()}:{login}:{worker}".encode()
    return int.from_bytes(hashlib.sha256(identity).digest(), "big")


def rss_windows():
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            *[(field, ctypes.c_size_t) for field in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
            )],
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    get_memory = kernel.K32GetProcessMemoryInfo
    get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    get_memory.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not get_memory(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.PeakWorkingSetSize


def usage():
    if resource is not None:
        row = resource.getrusage(resource.RUSAGE_SELF)
        return {
            "user_s": row.ru_utime, "system_s": row.ru_stime,
            "peak_rss_bytes": row.ru_maxrss * (1 if platform.system() == "Darwin" else 1024),
            "ru_maxrss": row.ru_maxrss,
            "ru_nvcsw": row.ru_nvcsw, "ru_nivcsw": row.ru_nivcsw,
        }
    row = os.times()
    return {
        "user_s": row.user, "system_s": row.system, "peak_rss_bytes": rss_windows(),
        "ru_maxrss": None, "ru_nvcsw": None, "ru_nivcsw": None,
    }


def usage_since(before):
    after = usage()
    for key in ("user_s", "system_s", "ru_nvcsw", "ru_nivcsw"):
        if after[key] is not None:
            after[key] -= before[key]
    return {"pid": os.getpid(), **after}


def payload_hash(parts):
    result = hashlib.sha256()
    for part in parts:
        result.update(part)
    return result.hexdigest()


def pool_initializer(ready, barrier, initializer, initargs):
    global worker_barrier, worker_start_usage
    worker_barrier = barrier
    worker_start_usage = usage()
    if initializer is not None:
        initializer(*initargs)
    ready.put(os.getpid())


@contextmanager
def open_pool(p, initializer=None, initargs=()):
    barrier = CTX.Barrier(p)
    ready = CTX.Queue()
    try:
        pool = CTX.Pool(p, initializer=pool_initializer,
                        initargs=(ready, barrier, initializer, initargs))
        try:
            pids = [ready.get(timeout=90) for _ in range(p)]
            yield pool, pids
        except BaseException:
            pool.terminate()
            raise
        else:
            pool.close()
        finally:
            pool.join()
    finally:
        ready.close()
        ready.join_thread()


def synchronized_work(item):
    operation, argument = item
    worker_barrier.wait(timeout=120)
    return operation(argument)


def worker_usage(_=None):
    return usage_since(worker_start_usage)


def run_pool(p, operation, jobs, reduce):
    with open_pool(p) as (pool, pids):
        setup = time.perf_counter_ns()
        results = pool.map(synchronized_work, ((operation, job) for job in jobs), chunksize=1)
        parallel = time.perf_counter_ns()
        payloads, workers = zip(*results)
        digest, extra = reduce(payloads)
    return setup, parallel, time.perf_counter_ns(), pids, workers, digest, extra


def serial_fraction(row):
    return (row["Tsetup_ns"] + row["Treduce_ns"]) / row["Tp_ns"]


def measure(p, work, baseline_work, mode, operation):
    before = usage()
    start = time.perf_counter_ns()
    setup, parallel, end, pids, workers, digest, extra = operation(start)
    row = {
        "p": p, "mode": mode, "work": work, "work_per_worker_base": baseline_work,
        "W_ratio": work / baseline_work, "start_ns": start, "end_ns": end,
        "Tp_ns": end - start, "Tsetup_ns": setup - start,
        "Tparallel_ns": parallel - setup, "Treduce_ns": end - parallel,
        "parent": usage_since(before), "worker_pids": sorted(pids),
        "workers": sorted(workers, key=lambda item: item["pid"]),
        "sha256": digest, **extra,
    }
    row["alpha"] = serial_fraction(row)
    row["Sscaled"] = p - row["alpha"] * (p - 1)
    return row


def calibrate(run, probe, minimum, target, quadratic=False, interval=None):
    size = probe
    exponent = 0.5 if quadratic else 1
    low, high = interval or (target * 0.9, target * 1.1)
    for attempt in range(7):
        elapsed = run(size)["Tp_ns"] / NS
        print(f"Calibration {attempt + 1}: size={size:,}, time={elapsed:.3f}s", flush=True)
        if low <= elapsed <= high or (size == minimum and elapsed > high and interval is None):
            return size
        factor = min(64, max(0.1, (target / elapsed) ** exponent))
        size = max(minimum, round(size * factor))
    raise RuntimeError("Calibration did not converge. Retry with lower background CPU load.")


def suite(task, repeats, run, quick_size, full_size, modes=("default",), calibrate_mode=None):
    parser = argparse.ArgumentParser(description=f"Run Gustafson lab task {task}.")
    sizing = parser.add_mutually_exclusive_group()
    sizing.add_argument("--quick", action="store_true", help="short functional benchmark")
    sizing.add_argument("--calibrated-size", type=int, metavar="N",
                        help="reuse a base size measured in a previous calibration")
    parser.add_argument("--output", type=Path, default=ROOT / "logs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"task{task}.jsonl"
    temp = path.with_name(f".{path.name}.tmp")
    profile = "quick" if args.quick else "full"
    size = args.calibrated_size
    if size is not None and size < (8 if task == 4 else 1):
        parser.error("calibrated size is too small")
    if size is None:
        size = quick_size if args.quick else full_size(
            lambda n: run(1, n, calibrate_mode or modes[0]))
    with temp.open("w", encoding="utf-8") as out:
        for mode in modes:
            baseline = None
            for p in WORKERS:
                rows = []
                for trial in range(1, repeats + 1):
                    print(f"Task {task} {mode} p={p} trial={trial} starting", flush=True)
                    row = run(p, size, mode)
                    rows.append(row)
                    print(f"Task {task} {mode} p={p} trial={trial} "
                          f"T={row['Tp_ns'] / NS:.3f}s", flush=True)
                if p == 1:
                    baseline = statistics.median(row["Tp_ns"] for row in rows)
                for trial, row in enumerate(rows, 1):
                    row.update(task=task, trial=trial, profile=profile, base_size=size,
                               Eweak=baseline / row["Tp_ns"], os=platform.system())
                    out.write(json.dumps(row, allow_nan=False) + "\n")
                out.flush()
    temp.replace(path)
