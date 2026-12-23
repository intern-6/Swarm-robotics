"""Many foraging worlds stepped together.

Shapes: W worlds, N robots, K resources, R rays.
"""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from swarm.sim import geometry as geo
from swarm.sim.config import SimConfig
from swarm.sim.fleet import Fleet, Roads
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
    hit_person: np.ndarray
    in_zone: np.ndarray  # inside a restricted area
    dropped: np.ndarray  # let go of a load away from the nest
    broke: np.ndarray  # broke down during this step
    # Metres closer to the nest while carrying, or along the route with traffic control.
    progress: np.ndarray  # negative if further
    wrong_way: np.ndarray  # drove against the arrow of a one-way aisle


@dataclass
class Sensors:
    """Vectors are (ahead, left) in the robot's own frame. Ray 0 points ahead, then
    rays go anticlockwise."""

    obstacle_dist: np.ndarray  # [W, N, R] from the body edge, includes the arena edge
    robot_dist: np.ndarray  # [W, N, R] from the body edge
    resource_seen: np.ndarray  # [W, N]
    resource_vec: np.ndarray  # [W, N, 2] nearest one in range, zero if none
    resource_heavy: np.ndarray  # [W, N]
    nest_vec: np.ndarray  # [W, N, 2] wrong by however far navigation has drifted
    bump: np.ndarray  # [W, N] touched something during the last step
    in_zone: np.ndarray  # [W, N]
    # Advice from traffic control; empty without it.
    route_vec: np.ndarray  # [W, N, 2] to the next place on the route
    route_go: np.ndarray  # [W, N] whether that place is reserved for this robot
    route_left: np.ndarray  # [W, N] metres still to go


class SwarmSim:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        w, n, k = cfg.n_worlds, cfg.n_robots, cfg.n_items
        self.cells = int(np.ceil(cfg.arena_size / cfg.cell_size))

        self.pos = np.zeros((w, n, 2))
        self.heading = np.zeros((w, n))
        self.battery = np.zeros((w, n))
        self.carrying = np.zeros((w, n), int)
        self.load = np.full((w, n), -1)  # which item each robot holds
        self.can_grip = np.ones((w, n), bool)
        self.broken = np.zeros((w, n), bool)
        self.bump = np.zeros((w, n), bool)
        self.ray_dead = np.zeros((w, n, cfg.n_rays), bool)
        self.wheel_gain = np.ones((w, n, 2))
        self.drift = np.zeros((w, n))

        self.nest = np.zeros((w, 2))
        self.circle_pos = np.zeros((w, cfg.n_circles, 2))
        self.circle_radius = np.zeros((w, cfg.n_circles))
        self.box_pos = np.zeros((w, cfg.box_count, 2))
        self.box_half = np.zeros((w, cfg.box_count, 2))
        self.zone_pos = np.zeros((w, cfg.n_zones, 2))
        self.zone_half = np.zeros((w, cfg.n_zones, 2))
        self.mover_pos = np.zeros((w, cfg.n_movers, 2))
        self.mover_radius = np.zeros((w, cfg.n_movers))
        self.mover_heading = np.zeros((w, cfg.n_movers))
        self.mover_active = np.zeros((w, cfg.n_movers), bool)
        self.mover_from = np.zeros((w, cfg.n_movers), int)  # step at which it appears
        # Items are the light resources, the heavy ones, then the halves of the heavy ones.
        self.resource_pos = np.zeros((w, k, 2))
        self.available = np.zeros((w, k), bool)
        self.release = np.zeros((w, k), int)  # step at which an order arrives
        self.half = np.arange(k) >= cfg.n_resources  # [K]
        self.heavy = (np.arange(k) >= cfg.n_light) & ~self.half
        self.severity = np.ones(w)

        self.visited = np.zeros((w, self.cells, self.cells), bool)
        self.delivered = np.zeros(w)
        self.tick = np.zeros(w, int)  # policy steps since reset
        self.roads = Roads(cfg) if cfg.layout == "warehouse" else None
        self.fleet = Fleet(self) if cfg.traffic else None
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
            self.carrying[w] = NOTHING
            self.load[w] = -1
            self.can_grip[w] = True
            self.broken[w] = False
            self.bump[w] = False
            self.ray_dead[w] = False
            self.drift[w] = 0.0
            self.nest[w] = layout.nest
            self.circle_pos[w] = layout.circle_pos
            self.circle_radius[w] = layout.circle_radius
            self.box_pos[w] = layout.box_pos
            self.box_half[w] = layout.box_half
            self.zone_pos[w] = layout.zone_pos
            self.zone_half[w] = layout.zone_half
            self.mover_pos[w] = layout.mover_pos
            self.mover_radius[w] = layout.mover_radius
            self.resource_pos[w, : self.cfg.n_resources] = layout.resource_pos
            self.visited[w] = False
            self.delivered[w] = 0.0
            self.tick[w] = 0
            self._start_hazards(w, rng)
            if self.fleet:
                self.fleet.reset(w)

    def _start_hazards(self, w, rng):
        cfg = self.cfg
        level = rng.uniform() if cfg.vary_hazards else 1.0
        self.severity[w] = level
        spread = level * (1 - cfg.min_start_battery)
        self.battery[w] = 1.0 - spread * rng.uniform(size=cfg.n_robots)
        self.wheel_gain[w] = 1 + level * cfg.wheel_bias * rng.uniform(-1, 1, (cfg.n_robots, 2))

        self.mover_heading[w] = rng.uniform(-np.pi, np.pi, cfg.n_movers)
        is_person = np.arange(cfg.n_movers) < cfg.n_people
        appears = rng.integers(1, cfg.max_steps // 2 + 2, cfg.n_movers)
        present = rng.uniform(size=cfg.n_movers) <= level
        self.mover_from[w] = np.where(is_person, 0, appears)
        self.mover_from[w][~present] = cfg.max_steps + 1
        self.mover_active[w] = is_person & present

        late = int(round(level * cfg.late_orders * cfg.n_resources))
        self.release[w] = 0
        chosen = rng.permutation(cfg.n_resources)[:late]
        self.release[w, chosen] = rng.integers(1, cfg.max_steps // 2 + 1, late)
        self.available[w] = ~self.half & (self.release[w] == 0)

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
        hit_person = np.zeros(self.battery.shape, bool)
        energy = np.zeros(self.battery.shape)
        broke = self._break_things()
        start = self.pos
        before = np.linalg.norm(start - self.nest[:, None], axis=-1)
        for _ in range(cfg.ticks_per_step):
            self._move_people()
            powered = wheels * self.working[..., None]
            speed = powered * cfg.max_wheel_speed * self.wheel_gain
            if cfg.wheel_slip > 0:
                slip = cfg.wheel_slip * self._level * self._normal(cfg.n_robots, 2)
                speed = np.clip(speed * (1 + slip), -cfg.top_speed, cfg.top_speed)
            self.pos, self.heading = geo.drive(
                self.pos, self.heading, speed[..., 0], speed[..., 1], cfg.wheel_base, cfg.dt
            )
            obstacle, robot, person = self._resolve_overlaps()
            hit_person |= person
            hit_obstacle |= obstacle
            hit_robot |= robot
            energy += self._update_battery(np.abs(powered).mean(-1))

        self.bump = hit_obstacle | hit_robot | hit_person
        progress = before - np.linalg.norm(self.pos - self.nest[:, None], axis=-1)
        progress = progress * (self.carrying != NOTHING)
        delivered = self._deliver()
        dropped = self._drop()
        picked_light, lifted_heavy = self._pick_up()
        self.tick += 1
        self.available |= (self.release > 0) & (self.release == self.tick[:, None])
        if self.fleet:
            progress = self.fleet.update()
        wrong_way = np.zeros(self.battery.shape, bool)
        if self.roads:
            wrong_way = self.roads.wrong_way(self.pos, self.pos - start)
        return StepEvents(
            hit_obstacle, hit_robot, picked_light, lifted_heavy, delivered,
            self._explore(), energy, hit_person, self._in_zone().any(-1), dropped, broke,
            progress, wrong_way,
        )

    @property
    def working(self):
        return (self.battery > 0) & ~self.broken

    @property
    def _level(self):
        return self.severity[:, None, None]

    # Each world draws from its own generator, so worlds never affect each other.
    def _uniform(self, *shape):
        return np.stack([rng.random(shape) for rng in self._rngs])

    def _normal(self, *shape):
        return np.stack([rng.standard_normal(shape) for rng in self._rngs])

    def _happens(self, rate, *shape):
        """True where an event with this rate per second strikes during one step."""
        seconds = self.cfg.dt * self.cfg.ticks_per_step
        draw = self._uniform(*shape)
        level = self.severity.reshape(-1, *[1] * len(shape))
        return draw < 1 - np.exp(-rate * level * seconds)

    def _break_things(self):
        cfg, n = self.cfg, self.cfg.n_robots
        broke = np.zeros(self.broken.shape, bool)
        if cfg.breakdown_rate > 0:
            broke = self._happens(cfg.breakdown_rate, n) & ~self.broken
            self.broken |= broke
        if cfg.sensor_failure_rate > 0:
            fails = self._happens(cfg.sensor_failure_rate, n)
            which = (self._uniform(n) * cfg.n_rays).astype(int)
            self.ray_dead |= fails[..., None] & (np.arange(cfg.n_rays) == which[..., None])
        if cfg.drift_rate > 0:
            seconds = cfg.dt * cfg.ticks_per_step
            self.drift += cfg.drift_rate * np.sqrt(seconds) * self._level[..., 0] * self._normal(n)
            self.drift[self._at_nest()] = 0.0
        return broke

    def _move_people(self):
        """People walk straight, stop before touching anything and then turn. Spills wait
        for robots to clear the spot before they appear."""
        cfg, m = self.cfg, self.cfg.n_movers
        if m == 0:
            return
        near_robot = np.sqrt(((self.mover_pos[:, :, None] - self.pos[:, None]) ** 2).sum(-1))
        clear = (near_robot > self.mover_radius[..., None] + cfg.robot_radius).all(-1)
        self.mover_active |= clear & (self.tick[:, None] >= self.mover_from)

        walks = self.mover_active & (np.arange(m) < cfg.n_people)
        stride = cfg.person_speed * cfg.dt
        direction = np.stack([np.cos(self.mover_heading), np.sin(self.mover_heading)], axis=-1)
        goal = self.mover_pos + direction * stride
        reach = self.mover_radius[..., None]
        # Keep one robot stride away as well, since the robot may be moving closer.
        gap = np.sqrt(((goal[:, :, None] - self.pos[:, None]) ** 2).sum(-1)) - reach
        closer = gap < near_robot - reach  # stepping away is always allowed
        blocked = (closer & (gap < cfg.robot_radius + cfg.top_speed * cfg.dt)).any(-1)
        gap = np.sqrt(((goal[:, :, None] - self.circle_pos[:, None]) ** 2).sum(-1)) - reach
        blocked |= (gap < self.circle_radius[:, None]).any(-1)
        away = np.abs(goal[:, :, None] - self.box_pos[:, None]) - self.box_half[:, None]
        blocked |= (np.sqrt((np.maximum(away, 0) ** 2).sum(-1)) < reach).any(-1)
        blocked |= ((goal < reach) | (goal > cfg.arena_size - reach)).any(-1)
        self.mover_pos = np.where((walks & ~blocked)[..., None], goal, self.mover_pos)
        turned = self._uniform(m) * 2 * np.pi - np.pi
        self.mover_heading = np.where(walks & blocked, turned, self.mover_heading)

    def _movers(self):
        """Positions with inactive ones moved far away."""
        return np.where(self.mover_active[..., None], self.mover_pos, 1e6)

    def _in_zone(self):
        inside = np.abs(self.pos[:, :, None] - self.zone_pos[:, None]) < self.zone_half[:, None]
        return inside.all(-1)  # W N Z

    def _drop(self):
        """Loads fall when slipping, or when the robot holding them stops working."""
        lets_go = ~self.working
        if self.cfg.drop_rate > 0:
            lets_go = lets_go | self._happens(self.cfg.drop_rate, self.cfg.n_robots)
        lets_go = lets_go & (self.carrying != NOTHING)
        w, n = np.nonzero(lets_go)
        self.resource_pos[w, self.load[w, n]] = self.pos[w, n]
        self.available[w, self.load[w, n]] = True
        self.carrying[lets_go] = NOTHING
        self.load[lets_go] = -1
        return lets_go

    @staticmethod
    def _check_shape(array, expected, name):
        if array.shape != expected:
            raise ValueError(f"{name} must have shape {expected}, got {array.shape}")

    def _resolve_overlaps(self):
        r = self.cfg.robot_radius
        push, hit_robot = geo.push_robots(self.pos, r)
        pos = self.pos + push
        hit_debris = hit_person = np.zeros(hit_robot.shape, bool)
        if self.cfg.n_movers:
            movers, people = self._movers(), self.cfg.n_people
            push, hit_person = geo.push_circles(
                pos, r, movers[:, :people], self.mover_radius[:, :people]
            )
            pos = pos + push
            push, hit_debris = geo.push_circles(
                pos, r, movers[:, people:], self.mover_radius[:, people:]
            )
            pos = pos + push
        # Fixed things go last so a crowd can never shove a robot into them.
        push, hit_circle = geo.push_circles(pos, r, self.circle_pos, self.circle_radius)
        pos = pos + push
        push, hit_box = geo.push_boxes(pos, r, self.box_pos, self.box_half)
        pos = pos + push
        self.pos = np.clip(pos, r, self.cfg.arena_size - r)
        hit_edge = (self.pos != pos).any(-1)
        return hit_circle | hit_box | hit_edge | hit_debris, hit_robot, hit_person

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
        self.load[value > 0] = -1
        self.delivered += value.sum(1)
        return value

    def _pick_up(self):
        """Each free robot reaches for its nearest resource; the closest robots win."""
        offset = self.pos[:, :, None] - self.resource_pos[:, None]
        dist = np.sqrt((offset**2).sum(-1))  # W N K
        can = (self.carrying == NOTHING) & self.working & self.can_grip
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
        item = takes.argmax(-1)
        light = (takes & ~self.heavy).any(-1)
        heavy = (takes & self.heavy).any(-1)
        self.carrying[light] = np.where(self.half[item[light]], HEAVY_HALF, LIGHT)
        self.carrying[heavy] = HEAVY_HALF
        self.load[light] = item[light]
        # The two lifters of heavy item h take halves 2h and 2h + 1.
        place = np.take_along_axis(rank, item[..., None], -1)[..., 0]
        halves = self.cfg.n_resources + 2 * (item - self.cfg.n_light) + place
        self.load[heavy] = halves[heavy]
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
        if cfg.n_movers:
            obstacle = np.minimum(
                obstacle, geo.ray_circles(self.pos, dirs, self._movers(), self.mover_radius)
            )
        zone = self._in_zone()
        if cfg.n_zones:  # a zone reads as a wall from outside and as nothing from inside
            for z in range(cfg.n_zones):
                hit = geo.ray_boxes(
                    self.pos, dirs, self.zone_pos[:, z : z + 1], self.zone_half[:, z : z + 1]
                )
                obstacle = np.minimum(obstacle, np.where(zone[..., z, None], np.inf, hit))
        radii = np.full(self.battery.shape, cfg.robot_radius)
        robot = geo.ray_circles(self.pos, dirs, self.pos, radii, skip_self=True)

        offset = self.resource_pos[:, None] - self.pos[:, :, None]
        dist = np.sqrt((offset**2).sum(-1))
        dist = np.where(self.available[:, None], dist, np.inf)
        nearest = dist.argmin(-1)
        seen = np.take_along_axis(dist, nearest[..., None], -1)[..., 0] <= cfg.resource_range
        if cfg.miss_rate > 0:
            seen &= self._uniform(cfg.n_robots) >= cfg.miss_rate * self._level[..., 0]
        vec = np.take_along_axis(offset, nearest[..., None, None], 2)[:, :, 0]

        empty = np.zeros(self.battery.shape)
        route, go, left = np.zeros((*empty.shape, 2)), empty.astype(bool), empty
        if self.fleet:
            route, go, left = self.fleet.advice()
            route = self._to_robot_frame(route, self.drift)

        return Sensors(
            obstacle_dist=self._reading(obstacle),
            robot_dist=self._reading(robot),
            resource_seen=seen,
            resource_vec=self._to_robot_frame(vec) * seen[..., None],
            resource_heavy=self.heavy[nearest] & seen,
            nest_vec=self._to_robot_frame(self.nest[:, None] - self.pos, self.drift),
            bump=self.bump.copy(),
            in_zone=zone.any(-1),
            route_vec=route,
            route_go=go,
            route_left=left,
        )

    def _reading(self, dist):
        cfg = self.cfg
        dist = np.minimum(dist - cfg.robot_radius, cfg.ray_range)
        if cfg.sensor_noise > 0:
            dist = dist + self._normal(*dist.shape[1:]) * cfg.sensor_noise
        dist = np.where(self.ray_dead, cfg.ray_range, dist)
        return np.clip(dist, 0, cfg.ray_range)

    def _to_robot_frame(self, vec, error=0.0):
        c, s = np.cos(self.heading + error), np.sin(self.heading + error)
        return np.stack(
            [vec[..., 0] * c + vec[..., 1] * s, vec[..., 1] * c - vec[..., 0] * s], axis=-1
        )
