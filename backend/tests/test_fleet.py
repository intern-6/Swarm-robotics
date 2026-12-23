import numpy as np
import pytest

from swarm.learn.baselines import lane_policy, scripted_policy
from swarm.learn.evaluate import evaluate
from swarm.learn.reflexes import Reflexes
from swarm.sim import SimConfig, SwarmSim
from swarm.sim.fleet import AGAINST, BLOCKED, FETCH, Roads
from swarm.sim.scenarios import scaled, scenario


def make(name="warehouse", seed=0, **changes):
    sim = SwarmSim(scenario(name, n_worlds=1, **changes))
    sim.reset([seed])
    return sim


@pytest.mark.parametrize("robots", [10, 30, 50])
def test_every_marker_reaches_every_other_without_going_against_an_arrow(robots):
    roads = Roads(scaled("warehouse", robots))
    g = len(roads.points)
    reach = np.eye(g, dtype=bool)
    for a, b, cost in roads.hops:
        reach[a, b] |= cost < AGAINST
    for _ in range(int(np.ceil(np.log2(g)))):
        reach = (reach.astype(int) @ reach.astype(int)) > 0
    assert reach.all()


def test_neighbouring_aisles_run_opposite_ways():
    up = Roads(scenario("warehouse")).up
    assert (up[:-1] != up[1:]).all()


def test_two_robots_never_hold_the_same_marker(monkeypatch):
    monkeypatch.setattr("swarm.sim.fleet.PATIENCE", 10_000)
    sim, rng = make(), np.random.default_rng(0)
    fleet = sim.fleet
    for _ in range(200):
        sim.step(lane_policy(sim, sim.sense(), rng))
        owner = {}
        for held, node in ((fleet.granted[0], fleet.to[0]), (fleet.holds[0], fleet.at[0])):
            for n in np.flatnonzero(held):
                assert owner.setdefault(node[n], n) == n
    assert sim.delivered[0] > 0


def test_robots_rarely_drive_against_the_arrows():
    cfg, seeds = scenario("warehouse", max_steps=300), 500_000 + np.arange(6)
    lanes = evaluate(lane_policy, cfg, seeds).wrong_way.mean()
    roaming = evaluate(scripted_policy, cfg, seeds).wrong_way.mean()
    assert lanes < 0.1 * roaming


def test_a_heavy_load_gets_two_robots():
    sim = make(n_light=0, n_heavy=1, seed=3)
    rng, agent = np.random.default_rng(0), Reflexes(lane_policy)
    assert (sim.fleet.job[0] == FETCH).sum() == 2
    for _ in range(600):
        sim.step(agent(sim, sim.sense(), rng))
    assert sim.delivered[0] == 1


def test_a_reported_spill_closes_its_marker():
    sim = make(n_debris=1)
    fleet = sim.fleet
    spot = fleet.roads.points[len(fleet.roads.points) // 2]
    sim.mover_pos[0, 0], sim.mover_active[0, 0] = spot, True
    sim.pos[0, 0] = spot + [0, 0.5]
    fleet.update()
    assert fleet.known[0, 0]
    assert fleet.toll[0, fleet.roads.nearest(spot)] == BLOCKED


def test_floor_markers_correct_navigation_drift():
    sim = make()
    sim.drift[:] = 0.5
    sim.pos[0, 0] = sim.fleet.roads.points[0]
    sim.pos[0, 1] = sim.fleet.roads.points[0] + 0.2
    sim.fleet.update()
    assert sim.drift[0, 0] == 0
    assert sim.drift[0, 1] == 0.5


def test_same_seed_repeats_with_traffic_control():
    ends = []
    for _ in range(2):
        sim, rng = make("everything", seed=5), np.random.default_rng(1)
        for _ in range(150):
            sim.step(lane_policy(sim, sim.sense(), rng))
        ends.append(sim.pos.copy())
    np.testing.assert_array_equal(*ends)


def test_traffic_control_needs_aisles():
    with pytest.raises(ValueError):
        SimConfig(traffic=True)
