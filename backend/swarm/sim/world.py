"""Many foraging worlds stepped together.

Shapes: W worlds, N robots, K resources, R rays.
"""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from swarm.sim import geometry as geo
from swarm.sim.config import SimConfig
from swarm.sim.layout import generate_layout


class Action(IntEnum):
    FORWARD = 0
    LEFT = 1
    RIGHT = 2
    STOP = 3
    BACKWARD = 4


# (left, right) wheel speed as a fraction of the maximum, by action
ACTION_WHEELS = np.array([[1, 1], [-0.5, 0.5], [0.5, -0.5], [0, 0], [-1, -1]], float)

NOTHING, LIGHT, HEAVY_HALF = 0, 1, 2
LOAD_VALUE = np.array([0.0, 1.0, 0.5])


@dataclass
class StepEvents:
    """What happened to each robot during one step. All arrays are [W, N]."""

    hit_obstacle: np.ndarray  # touched an obstacle or the arena edge
    hit_robot: np.ndarray
    picked_light: np.ndarray
    lifted_heavy: np.ndarray  # took part in a two-robot lift
    delivered: np.ndarray  # resource value dropped at the nest: 0, 0.5 or 1
    new_cells: np.ndarray  # grid cells this robot was first to visit
    energy_used: np.ndarray


@dataclass
class Sensors:
    """Vectors are (ahead, left) in the robot's own frame. Ray 0 points ahead, then
    rays go anticlockwise."""

    obstacle_dist: np.ndarray  # [W, N, R] from the body edge, includes the arena edge
    robot_dist: np.ndarray  # [W, N, R] from the body edge
    resource_seen: np.ndarray  # [W, N]
    resource_vec: np.ndarray  # [W, N, 2] nearest one in range, zero if none
    resource_heavy: np.ndarray  # [W, N]
    nest_vec: np.ndarray  # [W, N, 2]


class SwarmSim:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        w, n, k = cfg.n_worlds, cfg.n_robots, cfg.n_resources
        self.cells = int(np.ceil(cfg.arena_size / cfg.cell_size))

        self.pos = np.zeros((w, n, 2))
        self.heading = np.zeros((w, n))
        self.battery = np.zeros((w, n))
        self.carrying = np.zeros((w, n), int)

        self.nest = np.zeros((w, 2))
        self.circle_pos = np.zeros((w, cfg.n_circles, 2))
        self.circle_radius = np.zeros((w, cfg.n_circles))
        self.box_pos = np.zeros((w, cfg.n_boxes, 2))
        self.box_half = np.zeros((w, cfg.n_boxes, 2))
        self.resource_pos = np.zeros((w, k, 2))
        self.available = np.zeros((w, k), bool)
        self.heavy = np.arange(k) >= cfg.n_light  # [K]

        self.visited = np.zeros((w, self.cells, self.cells), bool)
        self.delivered = np.zeros(w)
        self.tick = np.zeros(w, int)  # policy steps since reset
        self._rngs: list[np.random.Generator | None] = [None] * w

    def reset(self, seeds, mask=None):
        """Start new episodes. `seeds` has one entry per world; `mask` picks which to reset."""
        seeds = np.asarray(seeds)
        if seeds.shape != (self.cfg.n_worlds,):
            raise ValueError(f"expected {self.cfg.n_worlds} seeds, got shape {seeds.shape}")
        chosen = range(self.cfg.n_worlds) if mask is None else np.flatnonzero(mask)
        for w in chosen:
            rng = np.random.default_rng(int(seeds[w]))
            layout = generate_layout(self.cfg, rng)
            self._rngs[w] = rng
            self.pos[w] = layout.robot_pos
            self.heading[w] = layout.robot_heading
            self.battery[w] = 1.0
            self.carrying[w] = NOTHING
            self.nest[w] = layout.nest
            self.circle_pos[w] = layout.circle_pos
            self.circle_radius[w] = layout.circle_radius
            self.box_pos[w] = layout.box_pos
            self.box_half[w] = layout.box_half
            self.resource_pos[w] = layout.resource_pos
            self.available[w] = True
            self.visited[w] = False
            self.delivered[w] = 0.0
            self.tick[w] = 0

    # --- stepping ---

    def step(self, actions) -> StepEvents:
        """Advance every world using one `Action` per robot, shape [W, N]."""
        actions = np.asarray(actions)
        self._check_shape(actions, (self.cfg.n_worlds, self.cfg.n_robots), "actions")
        if (actions < 0).any() or (actions >= len(ACTION_WHEELS)).any():
            raise ValueError(f"actions must be between 0 and {len(ACTION_WHEELS) - 1}")
        return self.step_wheels(ACTION_WHEELS[actions])

    def step_wheels(self, wheels) -> StepEvents:
        """Advance using (left, right) wheel speeds in [-1, 1], shape [W, N, 2]."""
        cfg = self.cfg
        wheels = np.asarray(wheels, float)
        self._check_shape(wheels, (cfg.n_worlds, cfg.n_robots, 2), "wheels")
        if self._rngs[0] is None:
            raise RuntimeError("call reset() before stepping")
        wheels = np.clip(wheels, -1, 1)

        hit_obstacle = np.zeros(self.battery.shape, bool)
        hit_robot = np.zeros(self.battery.shape, bool)
        energy = np.zeros(self.battery.shape)
        for _ in range(cfg.ticks_per_step):
            powered = wheels * (self.battery > 0)[..., None]
            speed = powered * cfg.max_wheel_speed
            self.pos, self.heading = geo.drive(
                self.pos, self.heading, speed[..., 0], speed[..., 1], cfg.wheel_base, cfg.dt
            )
            obstacle, robot = self._resolve_overlaps()
            hit_obstacle |= obstacle
            hit_robot |= robot
            energy += self._update_battery(np.abs(powered).mean(-1))

        delivered = self._deliver()
        picked_light, lifted_heavy = self._pick_up()
        self.tick += 1
        return StepEvents(
            hit_obstacle, hit_robot, picked_light, lifted_heavy, delivered,
            self._explore(), energy,
        )

    @staticmethod
    def _check_shape(array, expected, name):
        if array.shape != expected:
            raise ValueError(f"{name} must have shape {expected}, got {array.shape}")

    def _resolve_overlaps(self):
        r = self.cfg.robot_radius
        push, hit_robot = geo.push_robots(self.pos, r)
        pos = self.pos + push
        # Fixed things go last so a crowd can never shove a robot into them.
        push, hit_circle = geo.push_circles(pos, r, self.circle_pos, self.circle_radius)
        pos = pos + push
        push, hit_box = geo.push_boxes(pos, r, self.box_pos, self.box_half)
        pos = pos + push
        self.pos = np.clip(pos, r, self.cfg.arena_size - r)
        hit_edge = (self.pos != pos).any(-1)
        return hit_circle | hit_box | hit_edge, hit_robot

    def _at_nest(self):
        offset = self.pos - self.nest[:, None]
        return (offset**2).sum(-1) <= self.cfg.nest_radius**2

    def _update_battery(self, effort):
        cfg = self.cfg
        drain = np.minimum((cfg.idle_drain + cfg.drive_drain * effort) * cfg.dt, self.battery)
        charge = np.where(self._at_nest(), cfg.charge_rate * cfg.dt, 0.0)
        self.battery = np.minimum(self.battery - drain + charge, 1.0)
        return drain

    def _deliver(self):
        value = np.where(self._at_nest(), LOAD_VALUE[self.carrying], 0.0)
        self.carrying[value > 0] = NOTHING
        self.delivered += value.sum(1)
        return value

    def _pick_up(self):
        """Each free robot reaches for its nearest resource; the closest robots win."""
        offset = self.pos[:, :, None] - self.resource_pos[:, None]
        dist = np.sqrt((offset**2).sum(-1))  # W N K
        can = (self.carrying == NOTHING) & (self.battery > 0)
        reachable = (dist <= self.cfg.pickup_radius) & self.available[:, None] & can[..., None]
        if not reachable.any():
            none = np.zeros(can.shape, bool)
            return none, none.copy()
        dist = np.where(reachable, dist, np.inf)
        target = np.arange(dist.shape[2]) == dist.argmin(-1)[..., None]
        dist = np.where(target, dist, np.inf)

        needed = np.where(self.heavy, 2, 1)
        lifted = np.isfinite(dist).sum(1) >= needed  # W K
        rank = dist.argsort(1, kind="stable").argsort(1, kind="stable")
        takes = lifted[:, None] & (rank < needed) & np.isfinite(dist)
        light = (takes & ~self.heavy).any(-1)
        heavy = (takes & self.heavy).any(-1)
        self.carrying[light] = LIGHT
        self.carrying[heavy] = HEAVY_HALF
        self.available &= ~lifted
        return light, heavy

    def _explore(self):
        cell = np.minimum((self.pos / self.cfg.cell_size).astype(int), self.cells - 1)
        flat = cell[..., 0] * self.cells + cell[..., 1]
        flat += np.arange(self.cfg.n_worlds)[:, None] * self.cells**2
        visited = self.visited.reshape(-1)
        _, first = np.unique(flat, return_index=True)
        new = np.zeros(flat.size, bool)
        new[first] = True
        new &= ~visited[flat.ravel()]
        visited[flat.ravel()] = True
        return new.reshape(flat.shape).astype(int)

    # --- reading the world ---

    @property
    def coverage(self):
        """Share of the grid visited by anyone, per world."""
        return self.visited.mean((1, 2))

    @property
    def success(self):
        """Share of resources delivered, per world."""
        return self.delivered / self.cfg.n_resources

    @property
    def done(self):
        return (self.delivered >= self.cfg.n_resources) | (self.tick >= self.cfg.max_steps)

    def sense(self) -> Sensors:
        cfg = self.cfg
        angles = self.heading[..., None] + np.arange(cfg.n_rays) * (2 * np.pi / cfg.n_rays)
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=-1)

        obstacle = geo.ray_arena(self.pos, dirs, cfg.arena_size)
        obstacle = np.minimum(
            obstacle, geo.ray_circles(self.pos, dirs, self.circle_pos, self.circle_radius)
        )
        obstacle = np.minimum(
            obstacle, geo.ray_boxes(self.pos, dirs, self.box_pos, self.box_half)
        )
        radii = np.full(self.battery.shape, cfg.robot_radius)
        robot = geo.ray_circles(self.pos, dirs, self.pos, radii, skip_self=True)

        offset = self.resource_pos[:, None] - self.pos[:, :, None]
        dist = np.sqrt((offset**2).sum(-1))
        dist = np.where(self.available[:, None], dist, np.inf)
        nearest = dist.argmin(-1)
        seen = np.take_along_axis(dist, nearest[..., None], -1)[..., 0] <= cfg.resource_range
        vec = np.take_along_axis(offset, nearest[..., None, None], 2)[:, :, 0]

        return Sensors(
            obstacle_dist=self._reading(obstacle),
            robot_dist=self._reading(robot),
            resource_seen=seen,
            resource_vec=self._to_robot_frame(vec) * seen[..., None],
            resource_heavy=self.heavy[nearest] & seen,
            nest_vec=self._to_robot_frame(self.nest[:, None] - self.pos),
        )

    def _reading(self, dist):
        cfg = self.cfg
        dist = np.minimum(dist - cfg.robot_radius, cfg.ray_range)
        if cfg.sensor_noise > 0:
            noise = np.stack([rng.standard_normal(dist.shape[1:]) for rng in self._rngs])
            dist = dist + noise * cfg.sensor_noise
        return np.clip(dist, 0, cfg.ray_range)

    def _to_robot_frame(self, vec):
        c, s = np.cos(self.heading), np.sin(self.heading)
        return np.stack(
            [vec[..., 0] * c + vec[..., 1] * s, vec[..., 1] * c - vec[..., 0] * s], axis=-1
        )
