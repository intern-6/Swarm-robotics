"""Turns simulator events into a reward for each robot."""

from dataclasses import dataclass, fields

import numpy as np

from swarm.sim import StepEvents


@dataclass(frozen=True)
class RewardConfig:
    """Weight of each event; names match `StepEvents`. Starting points, to be tuned."""

    picked_light: float = 1.0
    lifted_heavy: float = 1.5
    delivered: float = 2.0  # per whole resource
    progress: float = 0.6  # per metre towards the dock or along the route; reversing costs the same
    new_cells: float = 0.2
    hit_robot: float = -0.03  # per step in contact
    hit_obstacle: float = -0.02
    hit_person: float = -0.3
    in_zone: float = -0.1
    energy_used: float = -0.5  # per full battery
    wrong_way: float = -0.05


def compute_reward(cfg: RewardConfig, events: StepEvents) -> np.ndarray:
    return sum(getattr(cfg, f.name) * getattr(events, f.name) for f in fields(cfg))
