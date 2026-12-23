"""Runs a trained robot brain on a real robot. Needs only Python and NumPy.

    brain = Brain.load("brain.json")
    left, right = brain.act(readings)      # wheel speeds, -1 to 1, every 0.2 seconds

`readings` is a dict in metres, in the robot's own frame: x ahead, y to the left. Anything
missing counts as "nothing sensed". See README.md in this folder for the full list.
"""

import json
from pathlib import Path

import numpy as np

ACTIONS = ("forward", "left", "right", "stop", "backward")
WHEELS = ((1.0, 1.0), (-0.5, 0.5), (0.5, -0.5), (0.0, 0.0), (-1.0, -1.0))


class Brain:
    def __init__(self, data: dict):
        if data.get("format") != 1:
            raise ValueError("this brain file was made for a different version")
        self.about = data["about"]
        self.body = data["body"]
        self.layers = [(np.array(x["weight"]), np.array(x["bias"])) for x in data["layers"]]
        self.rng = np.random.default_rng()

    @classmethod
    def load(cls, path) -> "Brain":
        return cls(json.loads(Path(path).read_text()))

    def look(self, r: dict) -> np.ndarray:
        """The numbers the network sees. Must match swarm/learn/observation.py."""
        b, rays = self.body, self.body["rays"]
        dock = np.array(r.get("dock", (0.0, 0.0)), float)
        far = np.linalg.norm(dock)
        load = r.get("carrying", "none")
        item = r.get("item")  # (x, y) or None
        parts = [
            np.array(r.get("obstacles", [b["ray_range"]] * rays), float) / b["ray_range"],
            np.array(r.get("robots", [b["ray_range"]] * rays), float) / b["ray_range"],
            np.array(item if item is not None else (0.0, 0.0), float) / b["item_range"],
            dock / max(far, 1e-9),
            [far / (b["floor"] * np.sqrt(2))],
            [
                item is not None,
                item is not None and bool(r.get("item_heavy", False)),
                load == "light",
                load == "half",
                float(r.get("battery", 1.0)),
                bool(r.get("bump", False)),
                bool(r.get("keep_out", False)),
            ],
        ]
        if b["traffic"]:
            route = np.array(r.get("route", (0.0, 0.0)), float)
            hop = np.linalg.norm(route)
            left = float(r.get("route_left", 0.0)) / (2 * b["floor"])
            parts += [route / max(hop, 1e-9), [hop, bool(r.get("route_go", False)), left]]
        return np.clip(np.concatenate([np.asarray(p, float) for p in parts]), -1, 1)

    def scores(self, readings: dict) -> np.ndarray:
        x = self.look(readings)
        if not np.isfinite(x).all():
            raise ValueError("a sensor reading is not a number")
        if len(x) != self.layers[0][0].shape[1]:
            raise ValueError("wrong number of distance sensors for this brain")
        for i, (weight, bias) in enumerate(self.layers):
            x = weight @ x + bias
            if i < len(self.layers) - 1:
                x = np.tanh(x)
        return x

    def choose(self, readings: dict) -> str:
        """Pick an action the way it did in training: at random, weighted by its scores."""
        return ACTIONS[int((self.scores(readings) + self.rng.gumbel(size=len(ACTIONS))).argmax())]

    def act(self, readings: dict) -> tuple[float, float]:
        return WHEELS[ACTIONS.index(self.choose(readings))]
