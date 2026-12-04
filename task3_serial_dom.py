"""Parallel candidate extraction and centralized collision aggregation."""

import hashlib
import heapq
import struct
from functools import partial

from bench import calibrate, measure, run_pool, suite, worker_usage

RECORD = struct.Struct("<QQ")
GROUP = struct.Struct("<QQQ")


def extract(job):
    worker, count = job
    candidates = []
    for index in range(worker * count, (worker + 1) * count):
        record = index.to_bytes(8, "little")
        fingerprint = hashlib.pbkdf2_hmac("sha256", record, b"gustafson-task3", 64, dklen=8)
        value = int.from_bytes(fingerprint, "little")
        if value & 15 == 0:
            candidates.append((value >> 48, index))
    return candidates, worker_usage()


def aggregate(payloads):
    # Sorted runs allow deterministic central merging without a second copy of all records.
    for candidates in payloads:
        candidates.sort()
    result = hashlib.sha256()
    previous = None
    key = None
    group_size = group_xor = collisions = retained = 0
    for candidate in heapq.merge(*payloads):
        if candidate == previous:
            continue
        next_key, record = candidate
        if key is not None and key != next_key:
            result.update(GROUP.pack(key, group_size, group_xor))
            collisions += group_size * (group_size - 1) // 2
            group_size = group_xor = 0
        key = next_key
        group_size += 1
        group_xor ^= record
        retained += 1
        result.update(RECORD.pack(*candidate))
        previous = candidate
    if key is not None:
        result.update(GROUP.pack(key, group_size, group_xor))
        collisions += group_size * (group_size - 1) // 2
    return result.hexdigest(), {"retained": retained, "collision_pairs": collisions}


def trial(p, count, _start):
    return run_pool(p, extract, [(i, count) for i in range(p)], aggregate)


def run(p, size, mode):
    return measure(p, p * size, size, mode, partial(trial, p, size))


if __name__ == "__main__":
    suite(3, 2, run, 65_536, lambda probe: calibrate(probe, 30_000, 1, 150))
