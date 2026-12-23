from dataclasses import replace

import numpy as np

from swarm.learn.baselines import scripted_policy
from swarm.learn.evaluate import EVAL_SEED_START, evaluate
from swarm.learn.reflexes import Reflexes
from swarm.sim import Action, SimConfig, SwarmSim
from swarm.sim.scenarios import scenario

BARE = SimConfig(n_robots=1, n_circles=0, n_boxes=0, n_light=1, n_heavy=0, sensor_noise=0.0)


def always(action):
    return lambda sim, sensors, rng: np.full(sim.battery.shape, action)


def drive(sim, agent, steps, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        sim.step(agent(sim, sim.sense(), rng))


def lone_robot(at, heading=0.0, **changes):
    sim = SwarmSim(replace(BARE, **changes))
    sim.reset(np.array([0]))
    sim.pos[0, 0], sim.heading[0, 0] = at, heading
    sim.nest[0], sim.resource_pos[0, 0] = [0.6, 0.6], [4.5, 0.5]
    return sim


def test_does_not_drive_into_a_wall_even_when_told_to():
    sim = lone_robot([4.0, 2.5])
    agent, rng = Reflexes(always(Action.FORWARD)), np.random.default_rng(0)
    hits = sum(
        sim.step(agent(sim, sim.sense(), rng)).hit_obstacle[0, 0] for _ in range(100)
    )
    assert hits <= 2


def test_gets_free_when_the_front_sensor_is_blind():
    sim = lone_robot([4.85, 2.5])
    sim.ray_dead[0, 0, 0] = True
    drive(sim, Reflexes(always(Action.FORWARD)), 60)
    assert np.linalg.norm(sim.pos[0, 0] - [4.85, 2.5]) > 0.5


def test_goes_home_to_charge_when_low_and_leaves_once_charged():
    sim = lone_robot([2.0, 2.0])
    sim.battery[:] = 0.2
    agent = Reflexes(always(Action.FORWARD))
    drive(sim, agent, 80)
    assert np.linalg.norm(sim.pos[0, 0] - sim.nest[0]) < 0.6
    drive(sim, agent, 150)
    assert sim.battery[0, 0] > 0.4


def test_leaves_a_restricted_zone():
    sim = lone_robot([2.5, 2.5], n_zones=1)
    sim.zone_pos[0, 0], sim.zone_half[0, 0] = [2.5, 2.5], [0.3, 0.3]
    drive(sim, Reflexes(always(Action.STOP)), 20)
    assert not sim.sense().in_zone[0, 0]


def test_passes_the_policy_through_when_nothing_is_wrong():
    sim = lone_robot([2.5, 2.5])
    for action in Action:
        chosen = Reflexes(always(action))(sim, sim.sense(), np.random.default_rng(0))
        assert chosen[0, 0] == action


def test_memory_clears_when_a_world_restarts():
    sim = lone_robot([2.5, 2.5])
    agent = Reflexes(always(Action.FORWARD))
    sim.battery[:] = 0.1
    agent(sim, sim.sense(), np.random.default_rng(0))
    assert agent.charging[0, 0]
    sim.reset(np.array([1]))
    agent(sim, sim.sense(), np.random.default_rng(0))
    assert not agent.charging[0, 0]


def test_reflexes_reduce_collisions_in_the_full_warehouse():
    from swarm.learn.baselines import random_policy

    cfg = scenario("everything", max_steps=200)
    seeds = EVAL_SEED_START + np.arange(8)
    plain = evaluate(random_policy, cfg, seeds)
    guarded = evaluate(Reflexes(random_policy), cfg, seeds)
    assert guarded.obstacle_hits.mean() < 0.7 * plain.obstacle_hits.mean()


def test_never_touches_a_person_walking_straight_at_it():
    touched = 0
    for gap in np.linspace(0.3, 1.2, 40):
        sim = lone_robot([2.0, 2.5], n_people=1)
        sim.mover_pos[0, 0], sim.mover_heading[0, 0] = [2.25 + gap, 2.5], np.pi
        agent, rng = Reflexes(always(Action.FORWARD)), np.random.default_rng(0)
        touched += sum(
            sim.step(agent(sim, sim.sense(), rng)).hit_person[0, 0] for _ in range(25)
        )
    assert touched == 0


def test_drives_the_other_way_round_when_the_front_sensor_dies():
    touched = 0
    for gap in np.linspace(1.6, 2.4, 10):
        sim = lone_robot([1.0, 2.5], arena_size=8.0, n_circles=1)
        sim.circle_pos[0, 0], sim.circle_radius[0, 0] = [1.0, 7.0], 0.1
        sim.ray_dead[0, 0, 0] = True
        agent, rng = Reflexes(scripted_policy), np.random.default_rng(0)
        drive(sim, agent, 60)
        assert agent.reversed[0, 0]
        # Put a pillar on whichever side the robot now treats as its front.
        sim.pos[0, 0], sim.heading[0, 0] = [4.0, 4.0], np.pi
        sim.circle_pos[0, 0] = [4.0 + gap, 4.0]
        agent.policy = always(Action.FORWARD)
        for _ in range(40):
            touched += sim.step(agent(sim, sim.sense(), rng)).hit_obstacle[0, 0]
    assert touched == 0
