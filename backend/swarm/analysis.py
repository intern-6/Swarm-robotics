"""Group behaviour, and turning a simulation into frames the dashboard can draw."""

import numpy as np

from swarm.sim import StepEvents, SwarmSim

REACH = 0.5  # metres between neighbours in a cluster
SMALLEST = 3  # robots


def clusters(pos: np.ndarray, reach: float = REACH, smallest: int = SMALLEST) -> np.ndarray:
    """DBSCAN. Returns a cluster number per robot, or -1 for robots in none."""
    n = len(pos)
    labels = np.full(n, -1)
    near = np.linalg.norm(pos[:, None] - pos[None], axis=-1) <= reach
    core = near.sum(1) >= smallest
    current = 0
    for start in np.flatnonzero(core):
        if labels[start] >= 0:
            continue
        frontier = [start]
        labels[start] = current
        while frontier:
            i = frontier.pop()
            if core[i]:
                fresh = np.flatnonzero(near[i] & (labels < 0))
                labels[fresh] = current
                frontier.extend(fresh)
        current += 1
    return labels


def behaviour(pos: np.ndarray, labels: np.ndarray | None = None) -> dict:
    labels = clusters(pos) if labels is None else labels
    share = float((labels >= 0).mean()) if len(pos) else 0.0
    name = "clustered" if share > 0.6 else "dispersed" if share < 0.2 else "mixed"
    return {"name": name, "clusters": int(labels.max(initial=-1) + 1), "in_clusters": share}


def _r(values):
    return np.round(np.asarray(values, float), 3).tolist()


class Recorder:
    """Describes one world of a simulation as plain JSON data."""

    def __init__(self, sim: SwarmSim, world: int = 0):
        self.sim, self.w = sim, world

    def world(self) -> dict:
        """Everything that does not move."""
        s, w = self.sim, self.w

        def boxes(pos, half):
            return [
                {"x": p[0], "y": p[1], "w": h[0], "h": h[1]}
                for p, h in zip(_r(pos), _r(half), strict=True)
            ]

        def line(a, b):
            return {"x1": a[0], "y1": a[1], "x2": b[0], "y2": b[1]}

        return {
            # One-way lanes, each drawn in the direction of travel.
            "lanes": [line(*_r(ends)) for ends in s.fleet.roads.lines] if s.fleet else [],
            "size": s.cfg.arena_size,
            "robot_radius": s.cfg.robot_radius,
            "max_steps": s.cfg.max_steps,
            "step_seconds": s.cfg.dt * s.cfg.ticks_per_step,
            "resources": s.cfg.n_resources,
            "nest": {"x": _r(s.nest[w])[0], "y": _r(s.nest[w])[1], "r": s.cfg.nest_radius},
            "shelves": boxes(s.box_pos[w], s.box_half[w]),  # half sizes
            "zones": boxes(s.zone_pos[w], s.zone_half[w]),
            "pillars": [
                {"x": p[0], "y": p[1], "r": r}
                for p, r in zip(_r(s.circle_pos[w]), _r(s.circle_radius[w]), strict=True)
            ],
        }

    def frame(self, events: StepEvents | None = None) -> dict:
        s, w = self.sim, self.w
        labels = clusters(s.pos[w])
        pos, heading, battery = _r(s.pos[w]), _r(s.heading[w]), _r(s.battery[w])
        next_stop = _r(s.pos[w] + s.fleet.advice()[0][w]) if s.fleet else None
        kind = np.where(s.half, "half", np.where(s.heavy, "heavy", "light"))
        load = ("none", "light", "half")
        movers = zip(_r(s.mover_pos[w]), _r(s.mover_radius[w]), s.mover_active[w], strict=True)
        return {
            "t": int(s.tick[w]),
            "robots": [
                {
                    "x": pos[i][0],
                    "y": pos[i][1],
                    "h": heading[i],
                    "battery": battery[i],
                    "load": load[s.carrying[w, i]],
                    "broken": bool(s.broken[w, i]),
                    "bump": bool(s.bump[w, i]),
                    "cluster": int(labels[i]),
                    "next": next_stop[i] if next_stop else None,
                }
                for i in range(s.cfg.n_robots)
            ],
            "items": [
                {"x": x, "y": y, "kind": str(kind[k])}
                for k, (x, y) in enumerate(_r(s.resource_pos[w]))
                if s.available[w, k]
            ],
            "movers": [
                {"x": p[0], "y": p[1], "r": r, "kind": "person" if i < s.cfg.n_people else "spill"}
                for i, (p, r, active) in enumerate(movers)
                if active
            ],
            "delivered": float(s.delivered[w]),
            "coverage": float(s.coverage[w]),
            "behaviour": behaviour(s.pos[w], labels),
            "lifted": bool(events is not None and events.lifted_heavy[w].any()),
            "done": bool(s.done[w]),
        }
