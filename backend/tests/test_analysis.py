import json

import numpy as np

from swarm.analysis import Recorder, behaviour, clusters
from swarm.learn.baselines import scripted_policy
from swarm.sim import SwarmSim
from swarm.sim.scenarios import scenario


def test_two_groups_and_a_loner():
    a = np.array([[0, 0], [0.3, 0], [0, 0.3]])
    pos = np.vstack([a, a + 3, [[9, 9]]])
    labels = clusters(pos, reach=0.5, smallest=3)
    assert labels.tolist() == [0, 0, 0, 1, 1, 1, -1]


def test_a_chain_is_one_cluster_and_spread_robots_are_none():
    chain = np.array([[i * 0.4, 0] for i in range(6)])
    assert set(clusters(chain, 0.5, 3)) == {0}
    assert set(clusters(chain * 10, 0.5, 3)) == {-1}
    assert clusters(np.zeros((0, 2)), 0.5, 3).tolist() == []


def test_behaviour_names_follow_known_formations():
    grid = np.stack(np.meshgrid(np.arange(4), np.arange(3)), -1).reshape(-1, 2) * 1.5 + 0.5
    assert behaviour(grid)["name"] == "dispersed"
    assert behaviour(grid * 0.2)["name"] == "clustered"
    mixed = np.vstack([grid[:7], grid[:5] * 0.1 + 8])
    out = behaviour(mixed)
    assert out["name"] == "mixed" and out["clusters"] == 1
    assert np.isclose(out["in_clusters"], 5 / 12)


def test_recording_is_plain_json_with_one_frame_per_step():
    sim = SwarmSim(scenario("everything", max_steps=30))
    sim.reset(np.array([4]))
    rec, rng = Recorder(sim), np.random.default_rng(0)
    first = rec.frame()
    for _ in range(30):
        frame = rec.frame(sim.step(scripted_policy(sim, sim.sense(), rng)))
    world = json.loads(json.dumps(rec.world()))
    frame = json.loads(json.dumps(frame))
    assert first["t"] == 0 and frame["t"] == 30
    assert len(world["shelves"]) == sim.cfg.box_count and len(world["zones"]) == 2
    assert len(frame["robots"]) == 10
    assert set(frame["robots"][0]) == {
        "x", "y", "h", "battery", "load", "broken", "bump", "cluster", "next"
    }
    assert 0 < frame["coverage"] <= 1
