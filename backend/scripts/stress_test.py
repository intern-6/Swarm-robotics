"""Score policies on every warehouse scenario: python scripts/stress_test.py [checkpoint ...]

Always includes the hand-written rules, with and without the onboard reflexes.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

from swarm.learn.baselines import scripted_policy  # noqa: E402
from swarm.learn.evaluate import EVAL_SEED_START, evaluate, mean_ci  # noqa: E402
from swarm.learn.reflexes import Reflexes  # noqa: E402
from swarm.sim.scenarios import SCENARIOS, scenario  # noqa: E402


def score(name, checkpoint, guarded, maps, steps):
    policy = scripted_policy
    if checkpoint:
        from swarm.learn.policy import as_policy
        from swarm.learn.ppo import Trainer

        policy = as_policy(Trainer.load(checkpoint).model)
    cfg = scenario(name, max_steps=steps)
    return evaluate(Reflexes(policy) if guarded else policy, cfg, EVAL_SEED_START + np.arange(maps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="*", type=Path)
    parser.add_argument("--maps", type=int, default=24)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    agents = [(c, g) for c in [None, *args.checkpoints] for g in (False, True)]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {
            (name, agent): pool.submit(score, name, *agent, args.maps, args.steps)
            for name in SCENARIOS
            for agent in agents
        }
        for checkpoint, guarded in agents:
            label = checkpoint.stem if checkpoint else "hand-written"
            print(f"\n{label}{' + reflexes' if guarded else ''}")
            print("  scenario          delivered            wall  robot person   zone  failed")
            for name in SCENARIOS:
                s = jobs[name, (checkpoint, guarded)].result()
                mean, low, high = mean_ci(s.success)
                print(
                    f"  {name:17s} {mean:.2f} [{low:.2f}, {high:.2f}]"
                    f" {s.obstacle_hits.mean():7.1f} {s.robot_hits.mean():6.1f}"
                    f" {s.person_hits.mean():6.1f} {s.zone_steps.mean():6.1f}"
                    f" {s.failed_robots.mean():7.1f}"
                )


if __name__ == "__main__":
    main()
