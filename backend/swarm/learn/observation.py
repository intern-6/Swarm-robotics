"""What one robot's policy sees, built only from its own readings."""

import numpy as np

from swarm.sim import Sensors, SimConfig, SwarmSim

ROUTE = 5  # extra numbers when there is traffic control


def observation_size(cfg: SimConfig) -> int:
    return 2 * cfg.n_rays + 12 + (ROUTE if cfg.traffic else 0)


def observe(sim: SwarmSim, s: Sensors, size: int | None = None) -> np.ndarray:
    """Everything scaled to [-1, 1]; shape [W, N, observation_size].

    `size` lets robots trained without traffic control drive where there is some, or the
    other way round."""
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
    plain = 2 * cfg.n_rays + 12
    if (size or observation_size(cfg)) > plain:
        hop = np.linalg.norm(s.route_vec, axis=-1, keepdims=True)
        left = s.route_left[..., None] / (2 * cfg.arena_size)
        parts += [s.route_vec / np.maximum(hop, 1e-9), hop, s.route_go[..., None], left]
    return np.clip(np.concatenate(parts, axis=-1), -1, 1).astype(np.float32)
