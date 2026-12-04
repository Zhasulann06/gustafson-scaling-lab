"""Private uint64 buffers with 40 block-strided read/modify/write sweeps."""

import math
from array import array
from functools import partial

from bench import calibrate, measure, payload_hash, run_pool, seed, suite, worker_usage

MASK = (1 << 64) - 1
BLOCK = 512
SWEEPS = 40


def sweep(job):
    worker, count = job
    blocks = count // BLOCK
    initial = seed(worker) & MASK
    buffer = array("Q", [initial]) * count
    stride = max(1, blocks * 3 // 5)
    while math.gcd(stride, blocks) != 1:
        stride += 1
    sparse_hash = initial
    for iteration in range(SWEEPS):
        block = (initial + iteration * stride) % blocks
        salt = (initial + iteration * 0x9E3779B97F4A7C15) & MASK
        for _ in range(blocks):
            start = block * BLOCK
            for i in range(start, start + BLOCK):
                buffer[i] = ((buffer[i] ^ salt) + i) & MASK
            sparse_hash ^= buffer[start + (salt & (BLOCK - 1))]
            block = (block + stride) % blocks
    digest = payload_hash((buffer, sparse_hash.to_bytes(8, "little")))
    return bytes.fromhex(digest), worker_usage()


def trial(p, count, _start):
    def reduce(payloads):
        return payload_hash(payloads), {"sweeps": SWEEPS, "bytes_per_worker": count * 8}

    return run_pool(p, sweep, [(i, count) for i in range(p)], reduce)


def run(p, size, mode):
    count = max(BLOCK, round(size / BLOCK) * BLOCK)
    return measure(p, p * count * SWEEPS, count * SWEEPS, mode, partial(trial, p, count))


if __name__ == "__main__":
    suite(2, 2, run, 262_144, lambda probe: calibrate(probe, 262_144, 1_048_576, 150))
