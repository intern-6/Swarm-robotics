import numpy as np
import pytest

from swarm.sim import geometry as g


def pose(x, y, heading):
    return np.array([[[x, y]]], float), np.array([[heading]], float)


def test_equal_wheels_drive_straight():
    pos, heading = pose(1.0, 1.0, 0.0)
    pos, heading = g.drive(pos, heading, np.array([[0.2]]), np.array([[0.2]]), 0.15, 0.5)
    assert pos[0, 0] == pytest.approx([1.1, 1.0])
    assert heading[0, 0] == pytest.approx(0.0)


def test_opposite_wheels_turn_on_the_spot():
    # omega = (vR - vL) / L = 0.3 / 0.15 = 2 rad/s
    pos, heading = pose(1.0, 1.0, 0.0)
    pos, heading = g.drive(pos, heading, np.array([[-0.15]]), np.array([[0.15]]), 0.15, 0.5)
    assert pos[0, 0] == pytest.approx([1.0, 1.0])
    assert heading[0, 0] == pytest.approx(1.0)


def test_constant_arc_returns_to_start_after_full_circle():
    pos, heading = pose(1.0, 1.0, 0.3)
    omega = (0.3 - 0.1) / 0.15
    steps = 100
    dt = 2 * np.pi / omega / steps
    for _ in range(steps):
        pos, heading = g.drive(pos, heading, np.array([[0.1]]), np.array([[0.3]]), 0.15, dt)
    assert pos[0, 0] == pytest.approx([1.0, 1.0], abs=1e-9)


def test_heading_stays_wrapped():
    pos, heading = pose(0.0, 0.0, 3.0)
    _, heading = g.drive(pos, heading, np.array([[-0.15]]), np.array([[0.15]]), 0.15, 0.5)
    assert heading[0, 0] == pytest.approx(4.0 - 2 * np.pi)


RIGHT = np.array([[[[1.0, 0.0]]]])  # one world, one robot, one ray
ORIGIN = np.array([[[1.0, 1.0]]])


def test_ray_hits_circle_in_front_and_ignores_one_behind():
    front = g.ray_circles(ORIGIN, RIGHT, np.array([[[3.0, 1.0]]]), np.array([[0.5]]))
    behind = g.ray_circles(ORIGIN, RIGHT, np.array([[[-1.0, 1.0]]]), np.array([[0.5]]))
    assert front[0, 0, 0] == pytest.approx(1.5)
    assert np.isinf(behind[0, 0, 0])


def test_ray_hits_box_and_misses_box_beside_it():
    hit = g.ray_boxes(ORIGIN, RIGHT, np.array([[[3.0, 1.0]]]), np.array([[[0.5, 0.2]]]))
    miss = g.ray_boxes(ORIGIN, RIGHT, np.array([[[3.0, 2.0]]]), np.array([[[0.5, 0.2]]]))
    assert hit[0, 0, 0] == pytest.approx(1.5)
    assert np.isinf(miss[0, 0, 0])


def test_ray_reaches_arena_edge():
    assert g.ray_arena(ORIGIN, RIGHT, 5.0)[0, 0, 0] == pytest.approx(4.0)


def test_rays_with_no_obstacles_return_infinity():
    assert np.isinf(g.ray_circles(ORIGIN, RIGHT, np.zeros((1, 0, 2)), np.zeros((1, 0)))).all()
    assert np.isinf(g.ray_boxes(ORIGIN, RIGHT, np.zeros((1, 0, 2)), np.zeros((1, 0, 2)))).all()


def test_overlapping_robots_separate_equally():
    pos = np.array([[[1.0, 1.0], [1.1, 1.0]]])
    push, touching = g.push_robots(pos, 0.1)
    assert touching.all()
    assert (pos + push)[0] == pytest.approx(np.array([[0.95, 1.0], [1.15, 1.0]]))


def test_robots_on_the_same_spot_still_separate():
    pos = np.array([[[1.0, 1.0], [1.0, 1.0]]])
    push, _ = g.push_robots(pos, 0.1)
    out = (pos + push)[0]
    assert np.linalg.norm(out[0] - out[1]) == pytest.approx(0.2)


def test_robot_is_pushed_out_of_circle_and_box():
    pos = np.array([[[1.0, 1.0]]])
    push, hit = g.push_circles(pos, 0.1, np.array([[[1.25, 1.0]]]), np.array([[0.2]]))
    assert hit[0, 0]
    assert (pos + push)[0, 0] == pytest.approx([0.95, 1.0])
    push, hit = g.push_boxes(pos, 0.1, np.array([[[1.25, 1.0]]]), np.array([[[0.2, 0.5]]]))
    assert hit[0, 0]
    assert (pos + push)[0, 0] == pytest.approx([0.95, 1.0])


def test_robot_centre_inside_box_leaves_by_the_nearest_side():
    pos = np.array([[[1.1, 1.0]]])
    push, _ = g.push_boxes(pos, 0.1, np.array([[[1.25, 1.0]]]), np.array([[[0.2, 0.5]]]))
    assert (pos + push)[0, 0] == pytest.approx([0.95, 1.0])
