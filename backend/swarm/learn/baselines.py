"""Policies that do not learn, used as reference points."""

import numpy as np

from swarm.sim import Action, Sensors, SimConfig, SwarmSim
from swarm.sim.geometry import wrap

LOW_BATTERY = 0.3
CLEARANCE = 0.2  # free distance wanted ahead, metres
AIM = 0.3  # close enough to straight ahead, radians
REPEL = 1.0  # how hard nearby things push the chosen direction away
REPEL_RANGE = 0.12  # metres
FIDGET = 0.05  # chance of a random action, which breaks deadlocks


def random_policy(sim: SwarmSim, sensors: Sensors, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, len(Action), sim.battery.shape)


def steer(
    cfg: SimConfig, s: Sensors, goal, rng, has_goal=True
) -> np.ndarray:
    """Head for `goal` (own-frame vectors), round anything in the way. Wanders without one."""
    dist = np.linalg.norm(goal, axis=-1)
    bearing = np.where(has_goal, np.arctan2(goal[..., 1], goal[..., 0]), 0.0)

    # If the way to the goal is blocked, take the free ray closest to it.
    rays = wrap(np.arange(cfg.n_rays) * (2 * np.pi / cfg.n_rays))
    free = np.minimum(s.obstacle_dist, s.robot_dist)
    off = np.abs(wrap(rays - bearing[..., None]))
    ahead = np.take_along_axis(free, off.argmin(-1)[..., None], -1)[..., 0]
    blocked = ahead < np.where(has_goal, np.minimum(CLEARANCE, dist), CLEARANCE)
    detour = rays[(off + 10 * (free < CLEARANCE) - free * 1e-3).argmin(-1)]
    bearing = np.where(blocked, detour, bearing)

    # Lean away from anything close, so robots do not scrape along shelves and each other.
    push = REPEL * np.maximum(1 - free / REPEL_RANGE, 0)
    x = np.cos(bearing) - (push * np.cos(rays)).sum(-1)
    y = np.sin(bearing) - (push * np.sin(rays)).sum(-1)
    near_goal = has_goal & (dist < CLEARANCE)
    bearing = np.where(near_goal, bearing, np.arctan2(y, x))

    turn = np.where(bearing > 0, Action.LEFT, Action.RIGHT)
    actions = np.where(np.abs(bearing) < AIM, Action.FORWARD, turn)
    fidget = rng.random(actions.shape) < FIDGET
    return np.where(fidget, rng.integers(0, len(Action), actions.shape), actions)


def scripted_policy(sim: SwarmSim, s: Sensors, rng: np.random.Generator) -> np.ndarray:
    """Return when loaded or low, otherwise head for a seen resource, otherwise wander."""
    go_home = (sim.carrying > 0) | (sim.battery < LOW_BATTERY)
    chase = s.resource_seen & ~go_home
    goal = np.where(go_home[..., None], s.nest_vec, s.resource_vec)
    actions = steer(sim.cfg, s, goal, rng, go_home | chase)
    close = np.linalg.norm(goal, axis=-1) < sim.cfg.pickup_radius * 0.8
    waiting = chase & s.resource_heavy & close & (rng.random(close.shape) > FIDGET)
    return np.where(waiting, Action.STOP, actions)


def follow(sim: SwarmSim, s: Sensors, rng: np.random.Generator) -> np.ndarray:
    """Drive the route from traffic control: along the lanes, waiting for a clear spot."""
    bearing = np.arctan2(s.route_vec[..., 1], s.route_vec[..., 0])
    turn = np.where(bearing > 0, Action.LEFT, Action.RIGHT)
    drive = np.where(np.abs(bearing) < 0.21, Action.FORWARD, turn)  # one turn is 0.4 rad
    # Reservations keep robots apart, so steer round things only when one is in the way.
    front = [0, 1, -1]
    ahead = np.minimum(s.obstacle_dist, s.robot_dist)[..., front].min(-1) < 0.07
    dodge = (drive == Action.FORWARD) & ahead & (rng.random(ahead.shape) < 0.7)
    drive = np.where(dodge, steer(sim.cfg, s, s.route_vec, rng), drive)
    there = np.linalg.norm(s.route_vec, axis=-1) < 0.06
    return np.where(s.route_go & ~there, drive, Action.STOP)


def lane_policy(sim: SwarmSim, s: Sensors, rng: np.random.Generator) -> np.ndarray:
    """Warehouse-style rules: follow the lanes. Falls back to roaming without a road network."""
    return follow(sim, s, rng) if sim.fleet else scripted_policy(sim, s, rng)
