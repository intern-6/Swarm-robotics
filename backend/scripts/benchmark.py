"""Measure simulator speed: python scripts/benchmark.py

Reports robot steps per second (one step = sense + act) for one process, then for
several at once, since evolution will train candidates in parallel.
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

# One thread per process, set before NumPy loads, so parallel runs do not compete.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

from swarm.sim import SimConfig, SwarmSim  # noqa: E402


def measure(n_robots: int, n_worlds: int, seconds: float) -> float:
    cfg = SimConfig(n_worlds=n_worlds, n_robots=n_robots)
    sim = SwarmSim(cfg)
    sim.reset(np.arange(n_worlds))
    rng = np.random.default_rng(0)
    steps = 0
    start = time.perf_counter()
    while (elapsed := time.perf_counter() - start) < seconds:
        sim.sense()
        sim.step(rng.integers(0, 5, (n_worlds, n_robots)))
        steps += 1
        if sim.done.any():
            sim.reset(np.arange(n_worlds) + steps, sim.done)
    return steps * n_worlds * n_robots / elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    best = {}
    print("one process")
    for n_robots in (10, 50):
        for n_worlds in (1, 8, 32, 128):
            speed = measure(n_robots, n_worlds, args.seconds)
            print(f"  {n_robots:3d} robots x {n_worlds:3d} worlds: {speed:>12,.0f} robot steps/s")
            if speed > best.get(n_robots, (0, 0))[0]:
                best[n_robots] = (speed, n_worlds)

    print(f"{args.workers} processes")
    with ProcessPoolExecutor(args.workers) as pool:
        for n_robots, (_, n_worlds) in best.items():
            jobs = [
                pool.submit(measure, n_robots, n_worlds, args.seconds)
                for _ in range(args.workers)
            ]
            total = sum(job.result() for job in jobs)
            print(f"  {n_robots:3d} robots x {n_worlds:3d} worlds: {total:>12,.0f} robot steps/s")


if __name__ == "__main__":
    main()
