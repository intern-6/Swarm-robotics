import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).parents[2]
sys.path[:0] = [str(ROOT / "backend" / "scripts"), str(ROOT / "robot")]

from brain import WHEELS, Brain  # noqa: E402
from export_brain import export  # noqa: E402

from swarm.learn.baselines import lane_policy  # noqa: E402
from swarm.learn.observation import observe  # noqa: E402
from swarm.learn.ppo import Trainer  # noqa: E402
from swarm.sim import SwarmSim  # noqa: E402
from swarm.sim.scenarios import scenario  # noqa: E402
from swarm.sim.world import ACTION_WHEELS  # noqa: E402


def readings(sim, s, n):
    seen = s.resource_seen[0, n]
    return {
        "obstacles": s.obstacle_dist[0, n], "robots": s.robot_dist[0, n],
        "item": s.resource_vec[0, n] if seen else None, "item_heavy": s.resource_heavy[0, n],
        "dock": s.nest_vec[0, n], "carrying": ("none", "light", "half")[sim.carrying[0, n]],
        "battery": sim.battery[0, n], "bump": s.bump[0, n], "keep_out": s.in_zone[0, n],
        "route": s.route_vec[0, n], "route_go": s.route_go[0, n],
        "route_left": s.route_left[0, n],
    }


@pytest.mark.parametrize("traffic", [True, False])
def test_exported_brain_gives_the_same_answers_as_in_the_simulator(tmp_path, traffic):
    cfg = scenario("everything", n_worlds=1, traffic=traffic)
    trainer = Trainer(cfg)
    trainer.save(tmp_path / "a.pt")
    brain = Brain(json.loads(json.dumps(export(tmp_path / "a.pt"))))
    sim, rng = SwarmSim(replace(cfg)), np.random.default_rng(0)
    sim.reset([0])
    for _ in range(60):
        s = sim.sense()
        with torch.no_grad():
            expected = trainer.model.actor(torch.from_numpy(observe(sim, s)))[0].numpy()
        for n in range(cfg.n_robots):
            np.testing.assert_allclose(brain.scores(readings(sim, s, n)), expected[n], atol=1e-5)
        sim.step(lane_policy(sim, s, rng))


def test_robot_wheel_speeds_match_the_simulator():
    np.testing.assert_array_equal(WHEELS, ACTION_WHEELS)


def test_brain_refuses_bad_readings(tmp_path):
    trainer = Trainer(scenario("warehouse", n_worlds=1))
    trainer.save(tmp_path / "a.pt")
    brain = Brain(export(tmp_path / "a.pt"))
    assert brain.act({}) in WHEELS
    with pytest.raises(ValueError):
        brain.act({"battery": float("nan")})
    with pytest.raises(ValueError):
        brain.act({"obstacles": [1.0] * 5})
