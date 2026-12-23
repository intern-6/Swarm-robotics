from dataclasses import replace

import numpy as np
import pytest

from swarm.sim import Action, SimConfig, SwarmSim
from swarm.sim import geometry as geo
from swarm.sim.layout import generate_layout

EMPTY = SimConfig(
    n_worlds=1, n_robots=1, n_circles=0, n_boxes=0, n_light=1, n_heavy=0, sensor_noise=0.0
)


def make(cfg, seed=0):
    sim = SwarmSim(cfg)
    sim.reset(np.arange(cfg.n_worlds) + seed)
    return sim


def stay(sim):
    return np.full((sim.cfg.n_worlds, sim.cfg.n_robots), Action.STOP)


def place(sim, robots, resources, nest=(0.6, 0.6)):
    """Put world 0 into a known arrangement."""
    sim.pos[0] = robots
    sim.heading[0] = 0.0
    sim.resource_pos[0] = resources
    sim.nest[0] = nest


# --- configuration and layout ---


@pytest.mark.parametrize(
    "bad",
    [
        {"n_robots": 0},
        {"n_worlds": 0},
        {"dt": 0.0},
        {"max_wheel_speed": 5.0},  # would jump through obstacles in one tick
        {"n_light": 0, "n_heavy": 0},
        {"n_robots": 1, "n_heavy": 1},  # nobody to help lift it
    ],
)
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        replace(SimConfig(), **bad)


def test_layout_that_cannot_fit_gives_a_clear_error():
    cfg = replace(SimConfig(), arena_size=2.0, n_circles=200)
    with pytest.raises(ValueError, match="could not fit"):
        generate_layout(cfg, np.random.default_rng(0))


@pytest.mark.parametrize("seed", range(10))
def test_layout_starts_with_nothing_overlapping(seed):
    sim = make(replace(SimConfig(), n_worlds=1), seed)
    before = sim.pos.copy()
    events = sim.step(stay(sim))
    assert not events.hit_robot.any()
    assert not events.hit_obstacle.any()
    assert np.array_equal(before, sim.pos)


# --- repeatability ---


def run(cfg, seeds, actions):
    sim = SwarmSim(cfg)
    sim.reset(seeds)
    for a in actions:
        sim.step(a)
    return sim


def test_same_seed_repeats_exactly_including_sensor_noise():
    cfg = replace(SimConfig(), n_worlds=3, sensor_noise=0.02)
    actions = np.random.default_rng(1).integers(0, 5, (200, 3, cfg.n_robots))
    a, b = (run(cfg, np.array([5, 6, 7]), actions) for _ in range(2))
    assert np.array_equal(a.pos, b.pos)
    assert np.array_equal(a.battery, b.battery)
    assert np.array_equal(a.carrying, b.carrying)
    assert np.array_equal(a.sense().obstacle_dist, b.sense().obstacle_dist)


def test_different_seeds_give_different_worlds():
    sim = make(replace(SimConfig(), n_worlds=2))
    assert not np.allclose(sim.pos[0], sim.pos[1])


def test_a_world_does_not_depend_on_its_neighbours():
    cfg = replace(SimConfig(), n_worlds=4)
    actions = np.random.default_rng(1).integers(0, 5, (100, 4, cfg.n_robots))
    many = run(cfg, np.arange(4), actions)
    one = run(replace(cfg, n_worlds=1), np.array([2]), actions[:, 2:3])
    np.testing.assert_allclose(many.pos[2], one.pos[0], atol=1e-9)


def test_partial_reset_leaves_other_worlds_alone():
    sim = make(replace(SimConfig(), n_worlds=3))
    for _ in range(5):
        sim.step(np.full((3, sim.cfg.n_robots), Action.FORWARD))
    before = sim.pos.copy()
    sim.reset(np.array([0, 99, 0]), mask=np.array([False, True, False]))
    assert np.array_equal(sim.pos[[0, 2]], before[[0, 2]])
    assert not np.allclose(sim.pos[1], before[1])
    assert sim.tick.tolist() == [5, 0, 5]


# --- movement and collisions ---


def test_actions_move_the_robot_as_named():
    sim = make(EMPTY)
    for action, dx, turn in [
        (Action.FORWARD, 1, 0),
        (Action.BACKWARD, -1, 0),
        (Action.LEFT, 0, 1),
        (Action.RIGHT, 0, -1),
        (Action.STOP, 0, 0),
    ]:
        place(sim, [[2.5, 2.5]], [[4.0, 4.0]])
        sim.step(np.array([[action]]))
        assert np.sign(round(sim.pos[0, 0, 0] - 2.5, 9)) == dx
        assert np.sign(round(sim.heading[0, 0], 9)) == turn


def test_invalid_actions_are_rejected():
    sim = make(EMPTY)
    with pytest.raises(ValueError):
        sim.step(np.array([[7]]))
    with pytest.raises(ValueError):
        sim.step(np.array([0]))


def test_driving_into_the_edge_stops_there_and_reports_a_hit():
    sim = make(EMPTY)
    place(sim, [[4.8, 2.5]], [[1.0, 4.0]])
    for _ in range(10):
        events = sim.step(np.array([[Action.FORWARD]]))
    assert events.hit_obstacle[0, 0]
    assert sim.pos[0, 0, 0] == pytest.approx(5.0 - sim.cfg.robot_radius)


@pytest.mark.parametrize("n_robots", [10, 50])
def test_crowds_never_end_up_inside_obstacles_or_outside(n_robots):
    cfg = replace(SimConfig(), n_worlds=4, n_robots=n_robots)
    sim = make(cfg)
    rng = np.random.default_rng(3)
    for _ in range(300):
        # mostly forward, so robots pile up against things
        sim.step(rng.choice(5, (4, n_robots), p=[0.8, 0.1, 0.1, 0.0, 0.0]))
        r = cfg.robot_radius
        assert np.isfinite(sim.pos).all()
        assert (sim.pos >= r - 1e-9).all() and (sim.pos <= cfg.arena_size - r + 1e-9).all()
        gap = np.linalg.norm(sim.pos[:, :, None] - sim.circle_pos[:, None], axis=-1)
        assert (gap >= sim.circle_radius[:, None] + r - 1e-9).all()
        out = np.abs(sim.pos[:, :, None] - sim.box_pos[:, None]) - sim.box_half[:, None]
        assert (np.linalg.norm(np.maximum(out, 0), axis=-1) >= r - 1e-9).all()


# --- battery ---


def test_moving_costs_more_than_waiting():
    cfg = replace(EMPTY, n_robots=2)
    sim = make(cfg)
    place(sim, [[2.5, 2.5], [2.5, 3.5]], [[4.0, 4.0]])
    sim.step(np.array([[Action.FORWARD, Action.STOP]]))
    assert sim.battery[0, 0] < sim.battery[0, 1] < 1.0


def test_empty_battery_stops_the_robot():
    sim = make(EMPTY)
    place(sim, [[2.5, 2.5]], [[4.0, 4.0]])
    sim.battery[:] = 0.0
    sim.step(np.array([[Action.FORWARD]]))
    assert sim.pos[0, 0] == pytest.approx([2.5, 2.5])
    assert sim.battery[0, 0] == 0.0


def test_nest_charges_the_battery_up_to_full():
    sim = make(EMPTY)
    place(sim, [[0.6, 0.6]], [[4.0, 4.0]])
    sim.battery[:] = 0.5
    sim.step(stay(sim))
    assert sim.battery[0, 0] > 0.5
    for _ in range(500):
        sim.step(stay(sim))
    assert sim.battery[0, 0] == pytest.approx(1.0)


# --- resources ---


def test_robot_collects_and_delivers_a_light_resource():
    sim = make(EMPTY)
    place(sim, [[2.5, 2.5]], [[2.5, 2.6]])
    events = sim.step(stay(sim))
    assert events.picked_light[0, 0]
    assert sim.carrying[0, 0] == 1
    sim.pos[0, 0] = sim.nest[0]
    events = sim.step(stay(sim))
    assert events.delivered[0, 0] == 1.0
    assert sim.carrying[0, 0] == 0
    assert sim.delivered[0] == 1.0
    assert sim.done[0]


def test_only_the_nearest_robot_gets_a_light_resource():
    sim = make(replace(EMPTY, n_robots=2))
    place(sim, [[2.5, 2.4], [2.5, 2.75]], [[2.5, 2.6]])
    events = sim.step(stay(sim))
    assert events.picked_light[0].tolist() == [False, True]


def test_a_carrying_robot_does_not_take_another():
    sim = make(replace(EMPTY, n_light=2))
    place(sim, [[2.5, 2.5]], [[2.5, 2.6], [2.5, 2.4]])
    sim.step(stay(sim))
    events = sim.step(stay(sim))
    assert not events.picked_light.any()
    assert sim.available[0].sum() == 1


def test_heavy_resource_needs_two_robots_and_counts_once():
    sim = make(replace(EMPTY, n_robots=3, n_light=0, n_heavy=1))
    far = [4.0, 1.0]
    place(sim, [[2.5, 2.4], far, [1.0, 4.0]], [[2.5, 2.6]])
    events = sim.step(stay(sim))
    assert not events.lifted_heavy.any()
    assert sim.available[0, 0]

    sim.pos[0, 1] = [2.5, 2.8]
    events = sim.step(stay(sim))
    assert events.lifted_heavy[0].tolist() == [True, True, False]
    assert not sim.available[0, 0]

    sim.pos[0, 0] = sim.nest[0]
    sim.step(stay(sim))
    assert sim.delivered[0] == pytest.approx(0.5)
    assert not sim.done[0]
    sim.pos[0, 0], sim.pos[0, 1] = [2.0, 2.0], sim.nest[0]
    sim.step(stay(sim))
    assert sim.delivered[0] == pytest.approx(1.0)
    assert sim.done[0]


def test_robot_with_empty_battery_cannot_help_lift():
    sim = make(replace(EMPTY, n_robots=2, n_light=0, n_heavy=1))
    place(sim, [[2.5, 2.4], [2.5, 2.8]], [[2.5, 2.6]])
    sim.battery[0, 1] = 0.0
    assert not sim.step(stay(sim)).lifted_heavy.any()


def test_episode_ends_at_the_step_limit():
    sim = make(replace(EMPTY, max_steps=3))
    place(sim, [[2.5, 2.5]], [[4.0, 4.0]])
    for expected in (False, False, True):
        sim.step(stay(sim))
        assert sim.done[0] == expected


def test_progress_counts_only_while_carrying_and_cancels_on_the_way_back():
    sim = make(replace(EMPTY, n_robots=2))
    place(sim, [[2.5, 0.6], [2.5, 2.6]], [[4.0, 4.0]])
    sim.carrying[0, 0] = 1
    away = sim.step(np.full((1, 2), Action.FORWARD)).progress[0]
    back = sim.step(np.full((1, 2), Action.BACKWARD)).progress[0]
    assert away[0] == pytest.approx(-0.06) and back[0] == pytest.approx(0.06)
    assert away[1] == back[1] == 0


# --- exploration ---


def test_new_cells_count_once_per_world():
    sim = make(replace(EMPTY, n_robots=2))
    place(sim, [[2.6, 2.6], [2.85, 2.6]], [[4.0, 4.0]])
    sim.visited[:] = False
    events = sim.step(stay(sim))  # both robots stand in the same 0.5 m cell
    assert events.new_cells[0].sum() == 1
    assert not sim.step(stay(sim)).new_cells.any()
    assert sim.coverage[0] == pytest.approx(1 / 100)


# --- sensors ---


def test_front_ray_reads_from_the_body_edge():
    sim = make(EMPTY)
    place(sim, [[4.0, 2.5]], [[1.0, 4.0]])
    s = sim.sense()
    assert s.obstacle_dist.shape == (1, 1, sim.cfg.n_rays)
    assert s.obstacle_dist[0, 0, 0] == pytest.approx(1.0 - sim.cfg.robot_radius)


def test_robots_and_obstacles_have_separate_readings_and_a_robot_ignores_itself():
    sim = make(replace(EMPTY, n_robots=2))
    place(sim, [[2.0, 2.5], [2.6, 2.5]], [[1.0, 4.0]])
    s = sim.sense()
    assert s.robot_dist[0, 0, 0] == pytest.approx(0.6 - 2 * sim.cfg.robot_radius)
    assert s.robot_dist[0, 1, 0] == sim.cfg.ray_range  # second robot faces away
    assert s.obstacle_dist[0, 0, 0] == sim.cfg.ray_range


def test_resource_is_seen_in_the_robots_own_frame_and_only_within_range():
    sim = make(EMPTY)
    place(sim, [[2.5, 2.5]], [[2.5, 3.0]])
    sim.heading[:] = np.pi / 2  # facing the resource
    s = sim.sense()
    assert s.resource_seen[0, 0]
    assert s.resource_vec[0, 0] == pytest.approx([0.5, 0.0])
    sim.resource_pos[0, 0] = [4.9, 4.9]
    s = sim.sense()
    assert not s.resource_seen[0, 0]
    assert s.resource_vec[0, 0] == pytest.approx([0.0, 0.0])


def test_noise_changes_readings_but_keeps_them_in_range():
    sim = make(replace(SimConfig(), sensor_noise=0.05))
    a, b = sim.sense().obstacle_dist, sim.sense().obstacle_dist
    assert not np.array_equal(a, b)
    assert (a >= 0).all() and (a <= sim.cfg.ray_range).all()


# --- whole task ---


def test_a_simple_scripted_robot_finishes_the_task():
    sim = make(replace(EMPTY, n_light=3))
    for _ in range(sim.cfg.max_steps):
        goal = sim.nest[0]
        if not sim.carrying[0, 0]:
            goal = sim.resource_pos[0][sim.available[0]][0]
        d = goal - sim.pos[0, 0]
        error = np.arctan2(d[1], d[0]) - sim.heading[0, 0]
        error = (error + np.pi) % (2 * np.pi) - np.pi
        action = Action.FORWARD if abs(error) < 0.2 else Action.LEFT if error > 0 else Action.RIGHT
        sim.step(np.array([[action]]))
        if sim.done[0]:
            break
    assert sim.delivered[0] == 3.0


def test_resting_against_something_is_not_a_new_contact():
    robots = np.array([[[1.0, 1.0]]])
    for angle in np.linspace(0, 2 * np.pi, 50):
        ball = robots + 0.2 * np.array([np.cos(angle), np.sin(angle)])
        pushed = robots
        for _ in range(5):  # settles where it touches without overlapping
            push, _ = geo.push_circles(pushed, 0.1, ball, np.array([[0.15]]))
            pushed = pushed + push
        assert not geo.push_circles(pushed, 0.1, ball, np.array([[0.15]]))[1].any()
        pair = np.concatenate([robots, robots + 2 * (ball - robots) * 0.5], axis=1)
        assert not geo.push_robots(pair, 0.1)[1].any()
