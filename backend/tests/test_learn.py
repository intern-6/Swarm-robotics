from dataclasses import fields, replace

import numpy as np
import pytest

from swarm.learn.baselines import random_policy, scripted_policy
from swarm.learn.evaluate import EVAL_SEED_START, evaluate, mean_ci
from swarm.learn.observation import observation_size, observe
from swarm.learn.rewards import RewardConfig, compute_reward
from swarm.sim import Action, SimConfig, StepEvents, SwarmSim

SMALL = SimConfig(n_worlds=2, n_robots=4, n_light=3, n_heavy=1, max_steps=60)


def make(cfg):
    sim = SwarmSim(cfg)
    sim.reset(np.arange(cfg.n_worlds))
    return sim


def events(**changes):
    zero = {f.name: np.zeros((1, 2)) for f in fields(StepEvents)}
    return StepEvents(**(zero | {k: np.array([v]) for k, v in changes.items()}))


# --- observation ---


def test_observation_has_the_declared_size_and_stays_bounded():
    sim = make(SMALL)
    rng = np.random.default_rng(0)
    for _ in range(60):
        obs = observe(sim, sim.sense())
        assert obs.shape == (2, 4, observation_size(SMALL))
        assert obs.dtype == np.float32
        assert (np.abs(obs) <= 1).all()
        sim.step(rng.integers(0, 5, (2, 4)))


def test_observation_reflects_load_and_battery():
    sim = make(SMALL)
    sensors = sim.sense()
    before = observe(sim, sensors)
    sim.carrying[0, 0] = 2
    sim.battery[0, 1] = 0.25
    changed = (observe(sim, sensors) != before).sum(-1)
    assert changed[0].tolist() == [1, 1, 0, 0]
    assert changed[1].sum() == 0


# --- rewards ---


def test_each_event_moves_the_reward_the_right_way():
    cfg = RewardConfig()
    good = ("picked_light", "lifted_heavy", "delivered", "new_cells", "progress")
    bad = ("hit_robot", "hit_obstacle", "energy_used", "hit_person", "in_zone")
    for name in good + bad:
        reward = compute_reward(cfg, events(**{name: [1, 0]}))
        assert reward[0, 1] == 0
        assert (reward[0, 0] > 0) == (name in good)


def test_reward_weights_are_configurable_and_add_up():
    cfg = RewardConfig(delivered=4.0, hit_robot=-1.0)
    reward = compute_reward(cfg, events(delivered=[0.5, 0], hit_robot=[1, 1]))
    assert reward[0].tolist() == [1.0, -1.0]


# --- evaluation ---


def stand_still(sim, sensors, rng):
    return np.full(sim.battery.shape, Action.STOP)


def test_same_seeds_give_the_same_scores():
    seeds = EVAL_SEED_START + np.arange(3)
    a, b = (evaluate(random_policy, SMALL, seeds) for _ in range(2))
    for f in fields(a):
        assert np.array_equal(getattr(a, f.name), getattr(b, f.name)), f.name
        assert getattr(a, f.name).shape == (3,)


def test_doing_nothing_scores_nothing():
    scores = evaluate(stand_still, replace(SMALL, n_robots=2), EVAL_SEED_START + np.arange(3))
    assert (scores.robot_hits == 0).all()
    assert (scores.obstacle_hits == 0).all()
    assert (scores.steps == SMALL.max_steps).all()


def test_a_finished_world_stops_counting():
    cfg = SimConfig(n_robots=1, n_circles=0, n_boxes=0, n_light=1, n_heavy=0, max_steps=20)

    def finish_then_crash(sim, sensors, rng):
        if sim.tick[0] == 0:
            sim.carrying[:] = 1
            sim.pos[0, 0] = sim.nest[0]
            return np.full((1, 1), Action.STOP)
        sim.pos[0, 0] = [0.0, 0.0]
        return np.full((1, 1), Action.FORWARD)

    scores = evaluate(finish_then_crash, cfg, np.array([EVAL_SEED_START]))
    assert scores.success[0] == 1.0
    assert scores.steps[0] == 1
    assert scores.obstacle_hits[0] == 0


def test_confidence_interval_contains_the_mean_and_shrinks_with_data():
    rng = np.random.default_rng(0)
    few, many = rng.normal(5, 1, 10), rng.normal(5, 1, 1000)
    mean, low, high = mean_ci(few)
    assert low < mean < high
    _, low_many, high_many = mean_ci(many)
    assert high_many - low_many < high - low


# --- baselines ---


@pytest.mark.parametrize("policy", [random_policy, scripted_policy])
def test_baselines_return_valid_actions(policy):
    sim = make(SMALL)
    actions = policy(sim, sim.sense(), np.random.default_rng(0))
    assert actions.shape == (2, 4)
    assert ((actions >= 0) & (actions < len(Action))).all()


def test_scripted_robots_clearly_beat_random_on_unseen_maps():
    cfg = replace(SimConfig(), max_steps=300)
    seeds = EVAL_SEED_START + np.arange(16)
    scripted = evaluate(scripted_policy, cfg, seeds)
    random = evaluate(random_policy, cfg, seeds)
    assert mean_ci(scripted.success)[1] > mean_ci(random.success)[2]
