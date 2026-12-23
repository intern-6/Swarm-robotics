"""Scores any policy on fixed maps."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from swarm.sim import Sensors, SimConfig, SwarmSim

Policy = Callable[[SwarmSim, Sensors, np.random.Generator], np.ndarray]

EVAL_SEED_START = 1_000_000  # training seeds stay below this


@dataclass
class Scores:
    """One value per map."""

    success: np.ndarray  # share of resources delivered
    coverage: np.ndarray  # share of the arena visited
    heavy_lifts: np.ndarray  # cooperative lifts
    robot_hits: np.ndarray  # steps in contact, per robot
    obstacle_hits: np.ndarray
    person_hits: np.ndarray
    zone_steps: np.ndarray  # steps inside restricted areas, per robot
    failed_robots: np.ndarray  # broken or out of battery at the end
    energy: np.ndarray  # batteries used, per robot
    wrong_way: np.ndarray  # steps against a one-way aisle, per robot
    steps: np.ndarray  # until finished, or the step limit


def evaluate(policy: Policy, cfg: SimConfig, seeds, policy_seed: int = 0) -> Scores:
    seeds = np.asarray(seeds)
    sim = SwarmSim(replace(cfg, n_worlds=len(seeds)))
    sim.reset(seeds)
    rng = np.random.default_rng(policy_seed)
    totals = {
        name: np.zeros(len(seeds))
        for name in (
            "heavy_lifts", "robot_hits", "obstacle_hits", "person_hits", "zone_steps", "wrong_way",
            "energy", "steps", "failed_robots", "success", "coverage",
        )
    }
    while not (finished := sim.done).all():
        live = ~finished
        events = sim.step(policy(sim, sim.sense(), rng))
        totals["heavy_lifts"] += live * events.lifted_heavy.sum(1) / 2
        totals["robot_hits"] += live * events.hit_robot.mean(1)
        totals["obstacle_hits"] += live * events.hit_obstacle.mean(1)
        totals["energy"] += live * events.energy_used.mean(1)
        totals["steps"] += live
        totals["person_hits"] += live * events.hit_person.mean(1)
        totals["zone_steps"] += live * events.in_zone.mean(1)
        totals["wrong_way"] += live * events.wrong_way.mean(1)
        totals["success"][live] = sim.success[live]
        totals["coverage"][live] = sim.coverage[live]
        totals["failed_robots"][live] = (~sim.working).sum(1)[live]
    return Scores(**totals)


def mean_ci(values, resamples: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean with a 95% bootstrap confidence interval."""
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (resamples, len(values)))].mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)
