"""What one robot's policy sees, built only from its own readings."""

import numpy as np

from swarm.sim import Sensors, SimConfig, SwarmSim


def observation_size(cfg: SimConfig) -> int:
    return 2 * cfg.n_rays + 12


def observe(sim: SwarmSim, s: Sensors) -> np.ndarray:
    """Everything scaled to [-1, 1]; shape [W, N, observation_size]."""
    cfg = sim.cfg
    nest_dist = np.linalg.norm(s.nest_vec, axis=-1, keepdims=True)
    own = np.stack(
        [
            s.resource_seen,
            s.resource_heavy,
            sim.carrying == 1,
            sim.carrying == 2,
            sim.battery,
            s.bump,
            s.in_zone,
        ],
        axis=-1,
    )
    parts = [
        s.obstacle_dist / cfg.ray_range,
        s.robot_dist / cfg.ray_range,
        s.resource_vec / cfg.resource_range,
        s.nest_vec / np.maximum(nest_dist, 1e-9),
        nest_dist / (cfg.arena_size * np.sqrt(2)),
        own,
    ]
    return np.clip(np.concatenate(parts, axis=-1), -1, 1).astype(np.float32)
