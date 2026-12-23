"""Stateless geometry on batches.

Shapes: W worlds, N robots, R rays per robot, M obstacles.
Positions are [W, N, 2], ray directions are unit vectors [W, N, R, 2].
"""

import numpy as np

EPS = 1e-12
TOUCH = 1e-9  # overlap in metres that counts as contact; less is rounding


def wrap(angle):
    """Wrap to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def drive(pos, heading, v_left, v_right, wheel_base, dt):
    """Differential drive, exact for constant wheel speeds during `dt`."""
    v = (v_right + v_left) / 2
    turn = (v_right - v_left) / wheel_base * dt
    mid = heading + turn / 2
    chord = v * dt * np.sinc(turn / (2 * np.pi))
    step = np.stack([np.cos(mid), np.sin(mid)], axis=-1) * chord[..., None]
    return pos + step, wrap(heading + turn)


# --- ray casting: distance from the origin to the nearest hit, infinity if none ---


def ray_circles(pos, dirs, centres, radii, skip_self=False):
    """Circles are [W, M, 2] and [W, M]. `skip_self` ignores circle i for robot i."""
    if centres.shape[1] == 0:
        return np.full(dirs.shape[:3], np.inf)
    to = centres[:, None] - pos[:, :, None]  # W N M 2
    along = np.einsum("wnrk,wnmk->wnrm", dirs, to)
    outside = ((to**2).sum(-1) - radii[:, None] ** 2)[:, :, None]
    disc = along**2 - outside
    hit = (disc >= 0) & (along >= 0)
    t = np.where(hit, along - np.sqrt(np.maximum(disc, 0)), np.inf)
    t = np.where(outside < 0, 0.0, t)
    if skip_self:
        i = np.arange(pos.shape[1])
        t[:, i, :, i] = np.inf
    return np.maximum(t, 0).min(-1)


def _slabs(pos, dirs, centres, halves):
    inv = 1 / np.where(np.abs(dirs) < EPS, EPS, dirs)[:, :, :, None]
    to = (centres[:, None] - pos[:, :, None])[:, :, None]  # W N 1 M 2
    halves = halves[:, None, None]
    a, b = (to - halves) * inv, (to + halves) * inv
    return np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)


def ray_boxes(pos, dirs, centres, halves):
    """Axis-aligned boxes, centres and half sizes both [W, M, 2]."""
    if centres.shape[1] == 0:
        return np.full(dirs.shape[:3], np.inf)
    near, far = _slabs(pos, dirs, centres, halves)
    hit = (far >= near) & (far >= 0)
    return np.where(hit, np.maximum(near, 0), np.inf).min(-1)


def ray_arena(pos, dirs, size):
    """Distance to the edge of the square arena, from inside it."""
    centre = np.full((pos.shape[0], 1, 2), size / 2)
    return _slabs(pos, dirs, centre, centre)[1][..., 0]


# --- overlap: returns (push [W, N, 2], touching [W, N]) ---


def push_robots(pos, radius):
    """Each robot of an overlapping pair moves half of the overlap."""
    n = pos.shape[1]
    apart = pos[:, :, None] - pos[:, None]  # W N N 2, pointing away from the other robot
    dist = np.sqrt((apart**2).sum(-1))
    overlap = np.maximum(2 * radius - dist, 0)
    overlap[:, np.arange(n), np.arange(n)] = 0
    # Robots on the same spot have no direction to part in, so use index order.
    order = np.sign(np.arange(n)[:, None] - np.arange(n)[None])
    same = dist < EPS
    direction = apart / np.maximum(dist, EPS)[..., None]
    direction[..., 0] = np.where(same, order, direction[..., 0])
    push = (direction * (overlap / 2)[..., None]).sum(2)
    return push, (overlap > TOUCH).any(-1)


def push_circles(pos, radius, centres, radii):
    apart = pos[:, :, None] - centres[:, None]
    dist = np.sqrt((apart**2).sum(-1))
    overlap = np.maximum(radii[:, None] + radius - dist, 0)
    direction = apart / np.maximum(dist, EPS)[..., None]
    direction[..., 0] = np.where(dist < EPS, 1.0, direction[..., 0])
    return (direction * overlap[..., None]).sum(2), (overlap > TOUCH).any(-1)


def push_boxes(pos, radius, centres, halves):
    rel = pos[:, :, None] - centres[:, None]
    halves = halves[:, None]
    away = rel - np.clip(rel, -halves, halves)
    dist = np.sqrt((away**2).sum(-1))
    inside = dist < EPS
    overlap = np.where(inside, 0.0, np.maximum(radius - dist, 0))
    push = away / np.maximum(dist, EPS)[..., None] * overlap[..., None]
    if inside.any():
        depth = halves - np.abs(rel)
        axis = depth.argmin(-1)[..., None]
        side = np.where(np.take_along_axis(rel, axis, -1) < 0, -1.0, 1.0)
        out = np.zeros_like(rel)
        np.put_along_axis(out, axis, side * (np.take_along_axis(depth, axis, -1) + radius), -1)
        push = np.where(inside[..., None], out, push)
    return push.sum(2), (inside | (overlap > TOUCH)).any(-1)
