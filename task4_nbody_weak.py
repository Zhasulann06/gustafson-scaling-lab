"""Direct N-body integration with serialized and shared particle snapshots."""

import math
import random
import struct
import time
from array import array
from functools import partial
from multiprocessing.shared_memory import SharedMemory

from bench import (CTX, calibrate, measure, open_pool, payload_hash, suite,
                   synchronized_work, worker_usage)

STEPS = 25
FIELDS = 6
DT = 0.002
SOFTENING = 0.01


def advance(source, first, last, count):
    output = array("d")
    for i in range(first, last):
        offset = FIELDS * i
        x, y, z, vx, vy, vz = source[offset:offset + FIELDS]
        ax = ay = az = 0.0
        for j in range(count):
            if j == i:
                continue
            other = FIELDS * j
            dx = source[other] - x
            dy = source[other + 1] - y
            dz = source[other + 2] - z
            strength = (dx * dx + dy * dy + dz * dz + SOFTENING) ** -1.5
            ax += strength * dx
            ay += strength * dy
            az += strength * dz
        vx += ax * DT / count
        vy += ay * DT / count
        vz += az * DT / count
        output.extend((x + vx * DT, y + vy * DT, z + vz * DT, vx, vy, vz))
    return output


def queued_step(job):
    return advance(*job)


def shared_loop(job):
    name, count, first, last = job
    width = count * FIELDS
    with SharedMemory(name=name) as block, block.buf.cast("d") as state:
        for step in range(STEPS):
            read = (step % 2) * width
            write = width - read
            with state[read:read + width] as source:
                updated = advance(source, first, last, count)
            state[write + first * FIELDS:write + last * FIELDS] = updated
            timestep_barrier.wait(timeout=180)
    return worker_usage()


def setup_shared(barrier):
    global timestep_barrier
    timestep_barrier = barrier


def digest_state(state):
    return payload_hash(struct.pack("<d", value) for value in state)


def queue_trial(p, count, ranges, state):
    pool, pids = open_pool(p)
    try:
        setup = time.perf_counter_ns()
        for _ in range(STEPS):
            chunks = pool.map(queued_step, [(state, a, b, count) for a, b in ranges],
                              chunksize=1)
            state = array("d", (value for chunk in chunks for value in chunk))
        parallel = time.perf_counter_ns()
        digest = digest_state(state)
        workers = pool.map(synchronized_work, [(worker_usage, None)] * p, chunksize=1)
        pool.close()
    finally:
        pool.terminate()
        pool.join()
    return setup, parallel, time.perf_counter_ns(), pids, workers, digest


def shared_trial(p, count, ranges, state):
    width = count * FIELDS
    with SharedMemory(create=True, size=2 * len(state) * state.itemsize) as block:
        try:
            with block.buf.cast("d") as data:
                data[:width] = state
                pool, pids = open_pool(p, setup_shared, (CTX.Barrier(p),))
                try:
                    setup = time.perf_counter_ns()
                    jobs = [(block.name, count, a, b) for a, b in ranges]
                    workers = pool.map(synchronized_work, [(shared_loop, job) for job in jobs],
                                       chunksize=1)
                    parallel = time.perf_counter_ns()
                    offset = (STEPS % 2) * width
                    with data[offset:offset + width] as final_state:
                        digest = digest_state(final_state)
                    pool.close()
                finally:
                    pool.terminate()
                    pool.join()
        finally:
            block.unlink()
    return setup, parallel, time.perf_counter_ns(), pids, workers, digest


def trial(p, count, mode, _start):
    rng = random.Random(2026)
    state = array("d")
    for _ in range(count):
        state.extend((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), 0, 0, 0))
    ranges = [(i * count // p, (i + 1) * count // p) for i in range(p)]
    execute = queue_trial if mode == "queue" else shared_trial
    return (*execute(p, count, ranges, state), {"particles": count, "steps": STEPS})


def run(p, size, mode):
    count = round(math.sqrt(p) * size)
    return measure(p, STEPS * count * (count - 1), STEPS * size * (size - 1),
                   mode, partial(trial, p, count, mode))


if __name__ == "__main__":
    suite(4, 1, run, 120, lambda probe: calibrate(probe, 140, 8, 160, quadratic=True),
          modes=("queue", "shared_memory"))
