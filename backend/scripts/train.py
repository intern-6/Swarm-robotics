"""Train shared PPO policies, one process per seed.

    python scripts/train.py --seeds 5 --steps 3e6 --out ../runs/first

Trains on the "everything" scenario with a different hazard severity in each world, so
the policy meets both quiet and terrible days.

Writes <out>/seed_<n>.pt and seed_<n>.jsonl, then scores every seed and the random
baseline on the same unseen maps. Running it again continues from the checkpoints.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

from swarm.learn.baselines import random_policy, scripted_policy  # noqa: E402
from swarm.learn.evaluate import EVAL_SEED_START, evaluate, mean_ci  # noqa: E402
from swarm.learn.policy import as_policy  # noqa: E402
from swarm.learn.ppo import Trainer  # noqa: E402
from swarm.sim.scenarios import SCENARIOS, scenario  # noqa: E402

SAVE_EVERY = 10  # updates


def train(seed: int, cfg, steps: float, out: Path, maps: int):
    path = out / f"seed_{seed}.pt"
    if path.exists():
        trainer = Trainer.load(path)
    else:
        trainer = Trainer(replace(cfg, vary_hazards=True), seed=seed)
    start, begun, updates = time.perf_counter(), trainer.robot_steps, 0
    with open(out / f"seed_{seed}.jsonl", "a") as log:
        while trainer.robot_steps < steps:
            log.write(json.dumps(trainer.update()) + "\n")
            log.flush()
            updates += 1
            if updates % SAVE_EVERY == 0:
                trainer.save(path)
    trainer.save(path)
    speed = (trainer.robot_steps - begun) / (time.perf_counter() - start)
    scores = evaluate(as_policy(trainer.model), cfg, EVAL_SEED_START + np.arange(maps))
    return seed, speed, scores


def report(name, scores):
    success, low, high = mean_ci(scores.success)
    print(
        f"{name:16s} success {success:.3f} [{low:.3f}, {high:.3f}]"
        f"  heavy lifts {scores.heavy_lifts.mean():.2f}"
        f"  coverage {scores.coverage.mean():.2f}  steps {scores.steps.mean():.0f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--steps", type=float, default=3e6, help="robot steps per seed")
    parser.add_argument("--robots", type=int, default=10)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--scenario", choices=SCENARIOS, default="everything")
    parser.add_argument("--maps", type=int, default=32, help="unseen maps used for scoring")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = scenario(args.scenario, n_robots=args.robots, n_worlds=args.worlds)
    maps = EVAL_SEED_START + np.arange(args.maps)
    report("random", evaluate(random_policy, cfg, maps))
    report("hand-written", evaluate(scripted_policy, cfg, maps))
    with ProcessPoolExecutor(min(args.workers, args.seeds)) as pool:
        jobs = [
            pool.submit(train, s, cfg, args.steps, args.out, args.maps)
            for s in range(args.seeds)
        ]
        for job in jobs:
            seed, speed, scores = job.result()
            report(f"ppo seed {seed}", scores)
            print(f"{'':16s} trained at {speed:,.0f} robot steps/s")


if __name__ == "__main__":
    main()
