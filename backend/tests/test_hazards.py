from dataclasses import replace

import numpy as np
import pytest

from swarm.sim import Action, SimConfig, SwarmSim
from swarm.sim.scenarios import SCENARIOS, scaled, scenario

BARE = SimConfig(n_robots=2, n_circles=0, n_boxes=0, n_light=1, n_heavy=0, sensor_noise=0.0)
ALWAYS = 1e9  # a rate this high happens on the first step


def make(cfg, seed=0):
    sim = SwarmSim(cfg)
    sim.reset(np.arange(cfg.n_worlds) + seed)
    return sim


def act(sim, action=Action.STOP):
    return sim.step(np.full(sim.battery.shape, action))


def arrange(sim, robots, resource=(4.0, 4.0), nest=(0.6, 0.6)):
    sim.pos[0] = robots
    sim.heading[0] = 0.0
    sim.resource_pos[0] = resource
    sim.nest[0] = nest


APART = [[2.5, 2.5], [2.5, 4.0]]


def test_broken_robot_stops_for_good_and_drops_its_load_for_others():
    sim = make(replace(BARE, breakdown_rate=ALWAYS))
    arrange(sim, APART, resource=(2.5, 2.6))
    sim.available[0, 0], sim.carrying[0, 0], sim.load[0, 0] = False, 1, 0
    assert act(sim).broke.all()
    assert sim.carrying[0, 0] == 0
    assert sim.available[0, 0]
    assert sim.resource_pos[0, 0] == pytest.approx([2.5, 2.5])
    before = sim.pos.copy()
    act(sim, Action.FORWARD)
    assert np.array_equal(before, sim.pos)


def test_empty_robot_releases_its_load():
    sim = make(BARE)
    arrange(sim, APART)
    sim.available[0, 0], sim.carrying[0, 0], sim.load[0, 0] = False, 1, 0
    sim.battery[0, 0] = 0.0
    act(sim)
    assert sim.available[0, 0] and sim.carrying[0, 0] == 0


def test_dropped_half_of_a_heavy_load_is_recoverable_and_total_stays_right():
    sim = make(replace(BARE, n_light=0, n_heavy=1))
    arrange(sim, [[2.5, 2.4], [2.5, 2.8]], resource=(2.5, 2.6))
    assert act(sim).lifted_heavy.all()
    sim.battery[0, 0] = 0.0  # first carrier dies
    act(sim)
    assert sim.available[0].sum() == 1
    sim.pos[0, 1] = sim.nest[0]
    act(sim)
    sim.pos[0, 1] = [2.5, 2.62]  # the other comes back for the abandoned half
    assert act(sim).picked_light[0, 1]
    sim.pos[0, 1] = sim.nest[0]
    act(sim)
    assert sim.delivered[0] == pytest.approx(1.0) and sim.done[0]


def test_random_drops_put_the_load_back_on_the_floor():
    sim = make(replace(BARE, drop_rate=ALWAYS))
    arrange(sim, APART)
    sim.available[0, 0], sim.carrying[0, 0], sim.load[0, 0] = False, 1, 0
    sim.can_grip[:] = False
    assert act(sim).dropped[0, 0]
    assert sim.available[0, 0]


def test_blind_sensor_reads_clear_even_at_a_wall():
    sim = make(replace(BARE, sensor_failure_rate=ALWAYS))
    arrange(sim, [[4.85, 2.5], [2.5, 4.0]])
    act(sim)
    dead = sim.ray_dead[0, 0]
    assert dead.sum() == 1
    assert sim.sense().obstacle_dist[0, 0][dead][0] == sim.cfg.ray_range


def test_faulty_wheels_make_a_straight_drive_curve():
    sim = make(replace(BARE, wheel_bias=0.2, wheel_slip=0.1))
    arrange(sim, APART)
    for _ in range(10):
        act(sim, Action.FORWARD)
    assert np.abs(sim.heading).max() > 0.02


def test_people_keep_moving_never_walk_into_robots_and_stay_out_of_shelves():
    cfg = replace(scenario("people"), n_worlds=4)
    sim = make(cfg)
    start = sim.mover_pos.copy()
    for _ in range(200):
        events = act(sim)  # robots stand still, so any contact is the person's fault
        assert not events.hit_person.any()
        out = np.abs(sim.mover_pos[:, :, None] - sim.box_pos[:, None]) - sim.box_half[:, None]
        gap = np.linalg.norm(np.maximum(out, 0), axis=-1)
        assert (gap >= sim.mover_radius[..., None] - 1e-9).all()
    assert np.linalg.norm(sim.mover_pos - start, axis=-1).max() > 0.5


def test_robot_sees_and_reports_touching_a_person():
    sim = make(replace(BARE, n_people=1, person_speed=0.0))
    arrange(sim, APART)
    sim.mover_pos[0, 0] = [3.0, 2.5]
    r = sim.cfg.robot_radius
    assert sim.sense().obstacle_dist[0, 0, 0] == pytest.approx(0.5 - r - sim.mover_radius[0, 0])
    for _ in range(10):
        events = act(sim, Action.FORWARD)
    assert events.hit_person[0, 0]
    assert sim.sense().bump[0, 0]


def test_spill_appears_later_and_never_on_top_of_a_robot():
    sim = make(replace(BARE, n_debris=1))
    arrange(sim, APART)
    sim.mover_from[0, 0] = 3
    sim.mover_pos[0, 0] = [2.5, 2.5]
    for _ in range(5):
        act(sim)
    assert not sim.mover_active[0, 0]  # robot is still in the way
    sim.pos[0, 0] = [1.5, 2.5]
    act(sim)
    assert sim.mover_active[0, 0]
    assert sim.sense().obstacle_dist[0, 0, 0] < 1.0


def test_navigation_drifts_and_the_nest_corrects_it():
    sim = make(replace(BARE, drift_rate=0.2))
    arrange(sim, APART)
    for _ in range(50):
        act(sim)
    true = sim.nest[0] - sim.pos[0, 0]
    assert not np.allclose(sim.sense().nest_vec[0, 0], true, atol=0.05)
    sim.pos[0, 0] = sim.nest[0] + [0.1, 0]
    act(sim)
    assert sim.sense().nest_vec[0, 0] == pytest.approx([-0.1, 0.0])


def test_restricted_zone_is_sensed_from_outside_and_reported_inside():
    sim = make(replace(BARE, n_zones=1))
    arrange(sim, APART)
    sim.zone_pos[0, 0], sim.zone_half[0, 0] = [3.0, 2.5], [0.2, 0.2]
    assert sim.sense().obstacle_dist[0, 0, 0] == pytest.approx(0.3 - sim.cfg.robot_radius)
    assert not act(sim).in_zone.any()
    sim.pos[0, 0] = [3.0, 2.5]
    assert act(sim).in_zone[0].tolist() == [True, False]
    assert sim.sense().obstacle_dist[0, 0, 0] > 0.5  # can still see the way out


def test_late_orders_appear_during_the_run():
    sim = make(replace(BARE, n_light=6, late_orders=0.5))
    assert sim.available[0].sum() == 3
    sim.pos[0] = [[0.3, 0.3], [0.3, 0.6]]
    sim.battery[:] = 0
    for _ in range(sim.cfg.max_steps // 2 + 1):
        act(sim)
    assert sim.available[0].sum() == 6


def test_robots_can_start_with_part_charged_batteries():
    sim = make(replace(BARE, n_robots=10, min_start_battery=0.3))
    assert sim.battery.min() < 0.9 and sim.battery.min() >= 0.3


def test_missed_detections_hide_resources_some_of_the_time():
    sim = make(replace(BARE, miss_rate=0.5))
    arrange(sim, APART, resource=(2.5, 3.0))
    seen = [sim.sense().resource_seen[0, 0] for _ in range(100)]
    assert 25 < sum(seen) < 75


@pytest.mark.parametrize("bad", [
    {"breakdown_rate": -1.0}, {"miss_rate": 1.5}, {"late_orders": 2.0},
    {"min_start_battery": 0.0}, {"layout": "maze"}, {"layout": "warehouse", "arena_size": 2.0},
])
def test_bad_hazard_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        replace(SimConfig(), **bad)


@pytest.mark.parametrize("name", SCENARIOS)
def test_every_scenario_runs_repeats_and_respects_walls(name):
    cfg = replace(scenario(name), n_worlds=2, max_steps=80)
    rng = np.random.default_rng(0)
    actions = rng.choice(5, (80, 2, cfg.n_robots), p=[0.7, 0.1, 0.1, 0.0, 0.1])
    ends = []
    for _ in range(2):
        sim = make(cfg, seed=5)
        for a in actions:
            sim.step(a)
            s = sim.sense()
            assert np.isfinite(sim.pos).all() and np.isfinite(s.obstacle_dist).all()
            out = np.abs(sim.pos[:, :, None] - sim.box_pos[:, None]) - sim.box_half[:, None]
            gap = np.linalg.norm(np.maximum(out, 0), axis=-1)
            assert (gap >= cfg.robot_radius - 1e-9).all()
            on_floor = np.where(sim.half, 0.5, 1.0) * sim.available
            held = np.array([0, 1, 0.5])[sim.carrying].sum(1)
            waiting = (sim.release > sim.tick[:, None]).sum(1)
            total = sim.delivered + on_floor.sum(1) + held + waiting
            assert total == pytest.approx(cfg.n_resources)  # nothing is lost or duplicated
        ends.append(sim)
    assert np.array_equal(ends[0].pos, ends[1].pos)
    assert np.array_equal(ends[0].mover_pos, ends[1].mover_pos)


def test_bigger_swarms_keep_the_same_space_and_work_per_robot():
    small, big = scaled("everything", 10), scaled("everything", 50)
    assert small == scenario("everything")
    assert big.n_resources == 5 * small.n_resources and big.n_people == 5 * small.n_people
    assert big.arena_size**2 == pytest.approx(5 * small.arena_size**2)
    act(make(big))


def test_a_person_can_step_away_from_a_robot_that_touches_them():
    sim = SwarmSim(scenario("people", n_worlds=1, n_people=1, n_robots=2, n_heavy=0))
    sim.reset([0])
    sim.mover_pos[0, 0] = [1.5, 3.5]
    sim.pos[0] = [[1.5, 3.25], [5.5, 0.3]]
    for _ in range(60):
        sim.step(np.full((1, 2), Action.STOP))
    assert np.linalg.norm(sim.mover_pos[0, 0] - sim.pos[0, 0]) > 0.35
