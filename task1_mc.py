"""Randomly shifted quasi-Monte Carlo integral for a discretized path."""

import math
import os
import random
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from bench import CTX, calibrate, measure, payload_hash, seed, suite, usage, usage_since

PRIMES = (2, 3, 5, 7, 11, 13, 17, 19)
LATTICE = tuple(math.sqrt(prime) % 1 for prime in PRIMES)


def init(barrier):
    global worker_barrier
    worker_barrier = barrier


def ready():
    worker_barrier.wait(timeout=120)
    return os.getpid()


def integrate(job):
    before = usage()
    worker_barrier.wait(timeout=120)
    worker, count = job
    rng = random.Random(seed(worker))
    shifts = tuple(rng.random() for _ in PRIMES)
    scale = math.sqrt(3 / len(PRIMES))

    def trajectory(sample):
        position = action = 0.0
        for slope, shift in zip(LATTICE, shifts):
            position += scale * (2 * ((slope * sample + shift) % 1) - 1)
            action += position * position
        return math.exp(-action / len(PRIMES))

    total = math.fsum(trajectory(index) for index in range(1, count + 1))
    return total, usage_since(before)


def trial(p, size, mode, _start):
    with ProcessPoolExecutor(p, mp_context=CTX, initializer=init,
                             initargs=(CTX.Barrier(p),)) as pool:
        pending = [pool.submit(ready) for _ in range(p)]
        pids = [future.result(timeout=150) for future in pending]
        setup = time.perf_counter_ns()
        results = list(pool.map(integrate, ((i, size) for i in range(p))))
        parallel = time.perf_counter_ns()
        subtotals, workers = zip(*results)
        estimate = math.fsum(subtotals) / (p * size)
        digest = payload_hash(struct.pack("<d", value) for value in (*subtotals, estimate))
    return setup, parallel, time.perf_counter_ns(), pids, workers, digest, {"estimate": estimate}


def run(p, size, mode):
    return measure(p, p * size, size, mode, partial(trial, p, size, mode))


if __name__ == "__main__":
    suite(1, 3, run, 120_000,
          lambda probe: calibrate(probe, 250_000, 1, 195, interval=(180, 210)))
