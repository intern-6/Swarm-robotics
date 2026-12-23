"""Onboard reflexes that wrap any policy.

Each robot runs these by itself, from its own readings only. They step in for a few
situations where a mistake is costly and otherwise leave the policy's choice alone.
"""

from dataclasses import replace

import numpy as np

from swarm.learn.baselines import follow, steer
from swarm.learn.evaluate import Policy
from swarm.sim import Action, Sensors, SimConfig, SwarmSim
from swarm.sim.fleet import CHARGE

KEEP_CLEAR = 0.10  # metres still free after the next step; a person can walk 4 cm in one
KEEP_CLEAR_ROBOT = 0.04  # other robots are predictable, and may need to pass in an aisle
RESERVE, MARGIN = 0.08, 2.0  # battery kept back, and allowance for not driving straight
CHARGED = 0.6  # battery level to leave the charger at
STUCK_AFTER = 3  # steps in contact in a row
BACK_UP = 3  # steps
DETOUR = 5  # steps
QUIET = 25  # steps without a single reading before a front sensor is suspected blind


def _room(cfg: SimConfig, s: Sensors, way: int) -> np.ndarray:
    """Whether one step forward (1) or backward (-1) stays clear of everything sensed."""
    stride = cfg.max_wheel_speed * cfg.dt * cfg.ticks_per_step
    angles = np.arange(cfg.n_rays) * (2 * np.pi / cfg.n_rays)
    ahead = np.cos(angles) * way
    room = True
    for free, clear in ((s.obstacle_dist, KEEP_CLEAR), (s.robot_dist, KEEP_CLEAR_ROBOT)):
        reach = free + cfg.robot_radius  # from the robot's centre to the thing sensed
        after = np.sqrt((reach * ahead - stride) ** 2 + (reach * np.sin(angles)) ** 2)
        room = room & ((after > cfg.robot_radius + clear) | (ahead < 0.1)).all(-1)
    return room


def _turn_round(s: Sensors, which: np.ndarray) -> Sensors:
    """The same readings, as if the chosen robots' backs were their fronts."""
    half = s.obstacle_dist.shape[-1] // 2
    pick = which[..., None]
    return replace(
        s,
        obstacle_dist=np.where(pick, np.roll(s.obstacle_dist, half, -1), s.obstacle_dist),
        robot_dist=np.where(pick, np.roll(s.robot_dist, half, -1), s.robot_dist),
        resource_vec=np.where(pick, -s.resource_vec, s.resource_vec),
        nest_vec=np.where(pick, -s.nest_vec, s.nest_vec),
        route_vec=np.where(pick, -s.route_vec, s.route_vec),
    )


class Reflexes:
    def __init__(self, policy: Policy):
        self.policy = policy
        self.charging = None

    def _clear_memory(self, sim: SwarmSim):
        shape = sim.battery.shape
        if self.charging is None or self.charging.shape != shape:
            self.charging = np.zeros(shape, bool)
            self.contact = np.zeros(shape, int)
            self.escape = np.zeros(shape, int)  # steps left in the escape
            self.turning = np.zeros(shape, int)  # how many of those are the turn
            self.side = np.full(shape, int(Action.LEFT))
            self.drove = np.zeros(shape, bool)
            self.detour = np.zeros(shape, int)  # steps left going round something
            self.way = np.full(shape, int(Action.LEFT))
            self.quiet = np.zeros((*shape, sim.cfg.n_rays), int)  # steps since a reading
            self.reversed = np.zeros(shape, bool)  # driving with its back as its front
        fresh = sim.tick == 0
        self.charging[fresh] = False
        self.contact[fresh] = 0
        self.escape[fresh] = 0
        self.detour[fresh] = 0
        self.quiet[fresh] = 0
        self.reversed[fresh] = False

    def _pick_front(self, cfg: SimConfig, s: Sensors):
        """The robot drives equally well both ways, so lead with a sensor that works."""
        if cfg.n_rays % 2:
            return
        seen = np.minimum(s.obstacle_dist, s.robot_dist) < cfg.ray_range
        self.quiet = np.where(seen, 0, self.quiet + 1)
        front, back = self.quiet[..., 0], self.quiet[..., cfg.n_rays // 2]
        lead = np.where(self.reversed, back, front)
        other = np.where(self.reversed, front, back)
        self.reversed ^= (lead > QUIET) & (other < QUIET)

    def __call__(self, sim: SwarmSim, s: Sensors, rng: np.random.Generator) -> np.ndarray:
        self._clear_memory(sim)
        self._pick_front(sim.cfg, s)
        s = _turn_round(s, self.reversed)
        actions = np.array(self.policy(sim, s, rng))

        # Go and charge while there is still enough battery for the trip from here.
        distance = np.linalg.norm(s.nest_vec, axis=-1)
        per_metre = (sim.cfg.drive_drain + sim.cfg.idle_drain) / sim.cfg.max_wheel_speed
        self.charging |= sim.battery < RESERVE + MARGIN * per_metre * distance
        self.charging &= sim.battery < CHARGED
        home = distance < sim.cfg.nest_radius * 0.7
        go = np.where(home, Action.STOP, steer(sim.cfg, s, s.nest_vec, rng))
        if sim.fleet:  # it plans charging trips too, along the lanes and into a free bay
            self.charging = sim.fleet.job == CHARGE
            go = follow(sim, s, rng)
        actions = np.where(self.charging, go, actions)
        actions = np.where(s.in_zone, Action.FORWARD, actions)

        # Do not drive into something the sensors can see.
        free = np.minimum(s.obstacle_dist, s.robot_dist)
        n = free.shape[-1]
        left, right = free[..., 1 : n // 2].mean(-1), free[..., n // 2 + 1 :].mean(-1)
        away = np.where(left >= right, Action.LEFT, Action.RIGHT)
        blocked = (actions == Action.FORWARD) & ~_room(sim.cfg, s, 1) & (self.detour == 0)
        # Commit to going round. Without this the policy turns straight back and jams.
        self.detour = np.where(blocked, DETOUR, self.detour)
        self.way = np.where(blocked, away, self.way)
        round_it = np.where(_room(sim.cfg, s, 1), Action.FORWARD, self.way)
        actions = np.where(self.detour > 0, round_it, actions)
        self.detour = np.maximum(self.detour - 1, 0)
        no_way_back = (actions == Action.BACKWARD) & ~_room(sim.cfg, s, -1)
        actions = np.where(no_way_back, away, actions)

        # Still touching something after a few steps means a sensor missed it: back off,
        # turn a random amount and drive away, without trusting the sensors.
        # Contact while waiting is normal, for example beside a heavy load.
        self.contact = np.where(s.bump & self.drove, self.contact + 1, 0)
        stuck = (self.contact >= STUCK_AFTER) & (self.escape == 0)
        turning = rng.integers(3, 9, stuck.shape)
        side = np.where(rng.random(stuck.shape) < 0.5, Action.LEFT, Action.RIGHT)
        self.escape = np.where(stuck, BACK_UP + turning, self.escape)
        self.turning = np.where(stuck, turning, self.turning)
        self.side = np.where(stuck, side, self.side)
        reverse = np.where(self.escape > self.turning, Action.BACKWARD, self.side)
        actions = np.where(self.escape > 0, reverse, actions)
        self.escape = np.maximum(self.escape - 1, 0)
        self.contact = np.where(self.escape > 0, 0, self.contact)
        self.drove = (actions == Action.FORWARD) | (actions == Action.BACKWARD)
        swapped = np.select(
            [actions == Action.FORWARD, actions == Action.BACKWARD],
            [Action.BACKWARD, Action.FORWARD],
            actions,
        )
        return np.where(self.reversed, swapped, actions)
