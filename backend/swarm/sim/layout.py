"""Random starting arrangement of one world."""

from dataclasses import dataclass

import numpy as np

from swarm.sim.config import SimConfig

ATTEMPTS = 1000


@dataclass
class Layout:
    nest: np.ndarray  # [2]
    circle_pos: np.ndarray  # [M, 2]
    circle_radius: np.ndarray  # [M]
    box_pos: np.ndarray  # [B, 2]
    box_half: np.ndarray  # [B, 2]
    zone_pos: np.ndarray  # [Z, 2]
    zone_half: np.ndarray  # [Z, 2]
    mover_pos: np.ndarray  # [P, 2], people first, then debris
    mover_radius: np.ndarray  # [P]
    resource_pos: np.ndarray  # [K, 2], light ones first
    robot_pos: np.ndarray  # [N, 2]
    robot_heading: np.ndarray  # [N]


class _Placer:
    """Drops shapes at random, keeping each a minimum gap from chosen earlier groups.

    Every shape is a box with rounded edges (half size + radius), so circles are boxes
    of size zero and one distance formula covers everything.
    """

    def __init__(self, size, rng):
        self.size = size
        self.rng = rng
        self.groups: dict[str, list] = {}

    def fix(self, group, pos, half, radius):
        self.groups.setdefault(group, []).append((*pos, *half, radius))

    def add(self, group, half, radius, edge_gap, gaps):
        margin = np.asarray(half, float) + radius + edge_gap
        if (2 * margin <= self.size).all():
            for _ in range(ATTEMPTS):
                pos = self.rng.uniform(margin, self.size - margin)
                if all(self._clear(pos, half, radius, g, gap) for g, gap in gaps.items()):
                    self.fix(group, pos, half, radius)
                    return pos
        raise ValueError(
            f"could not fit every {group} into a {self.size} m arena; "
            "use a larger arena or fewer objects"
        )

    def _clear(self, pos, half, radius, group, gap):
        others = np.array(self.groups.get(group, [])).reshape(-1, 5)
        between = np.maximum(np.abs(others[:, :2] - pos) - others[:, 2:4] - half, 0)
        return (np.hypot(between[:, 0], between[:, 1]) - others[:, 4] - radius >= gap).all()


def generate_layout(cfg: SimConfig, rng: np.random.Generator) -> Layout:
    placer = _Placer(cfg.arena_size, rng)
    r = cfg.robot_radius
    lane = 3 * r  # a robot fits between any two obstacles, and obstacles never trap it
    point = np.zeros(2)

    box_pos, box_half = [], []
    for x, y, half_x, half_y in cfg.shelves():
        box_pos.append((x, y))
        box_half.append((half_x, half_y))
        placer.fix("obstacle", box_pos[-1], box_half[-1], 0.0)

    if cfg.layout == "warehouse":  # the nest is the loading dock, in front of the shelves
        margin = cfg.nest_radius
        nest = np.array([rng.uniform(margin, cfg.arena_size - margin), margin])
        placer.fix("nest", nest, point, cfg.nest_radius)
    else:
        nest = placer.add("nest", point, cfg.nest_radius, 0.0, {})

    for _ in range(cfg.n_boxes):  # walls: long and thin, either way round
        half = rng.permutation([rng.uniform(0.3, 0.7), rng.uniform(0.05, 0.1)])
        box_pos.append(placer.add("obstacle", half, 0.0, lane, {"nest": lane, "obstacle": lane}))
        box_half.append(half)

    circle_pos, circle_radius = [], []
    for _ in range(cfg.n_circles):
        radius = rng.uniform(0.1, 0.3)
        circle_pos.append(
            placer.add("obstacle", point, radius, lane, {"nest": lane, "obstacle": lane})
        )
        circle_radius.append(radius)

    zone_pos, zone_half = [], []
    for _ in range(cfg.n_zones):
        half = rng.uniform(0.15, 0.35, 2)
        zone_pos.append(placer.add("zone", half, 0.0, 0.0, {"nest": lane, "zone": lane}))
        zone_half.append(half)

    resource_pos = [
        placer.add(
            "resource", point, 0.0, 2 * r,
            {"nest": cfg.pickup_radius, "obstacle": 2 * r, "resource": 2 * r, "zone": 2 * r},
        )
        for _ in range(cfg.n_resources)
    ]
    robot_pos = [
        placer.add("robot", point, r, 0.01, {"obstacle": 0.01, "robot": 0.01, "zone": 0.01})
        for _ in range(cfg.n_robots)
    ]
    mover_radius = np.concatenate(
        [np.full(cfg.n_people, 0.15), rng.uniform(0.08, 0.15, cfg.n_debris)]
    )
    mover_pos = [
        placer.add(
            "mover", point, radius, 0.01,
            {"obstacle": 0.01, "robot": 0.01, "mover": 0.01, "nest": lane},
        )
        for radius in mover_radius
    ]

    return Layout(
        nest=nest,
        circle_pos=np.array(circle_pos).reshape(-1, 2),
        circle_radius=np.array(circle_radius, float),
        box_pos=np.array(box_pos).reshape(-1, 2),
        box_half=np.array(box_half).reshape(-1, 2),
        zone_pos=np.array(zone_pos).reshape(-1, 2),
        zone_half=np.array(zone_half).reshape(-1, 2),
        mover_pos=np.array(mover_pos).reshape(-1, 2),
        mover_radius=mover_radius,
        resource_pos=np.array(resource_pos),
        robot_pos=np.array(robot_pos),
        robot_heading=rng.uniform(-np.pi, np.pi, cfg.n_robots),
    )
