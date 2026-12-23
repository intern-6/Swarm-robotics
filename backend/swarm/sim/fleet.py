"""Warehouse traffic control, modelled on how Amazon's drive units are run.

- Floor markers on a road network; a robot corrects its position at each one.
- Aisles are one-way, alternating. Going against the arrow is possible but costly.
- A robot reserves the next marker before driving to it, so two never share a spot.
- A dispatcher that knows the orders gives each one to the nearest suitable robot.
- A robot waiting for its partner at a heavy load pulls over so others can pass.
- Robots charge in bays at the dock and park out of the way when there is nothing to do.

It only advises: `Sensors.route_vec` and `route_go` say where to go next and whether the way
is reserved. The policy still does the driving.

Shapes: W worlds, N robots, G markers, T targets (every item, each lane past the dock, then
parking spots).
"""

import numpy as np

SPACING = 0.45  # metres between markers, about
REACHED = 0.12
RELEASE = 0.3  # metres past a marker at which the robot gives it up
AGAINST = 8.0  # cost of a wrong-way hop; a normal hop costs 1
BLOCKED = 1000.0
SQUEEZE = 6.0  # passing a robot that has stopped for good
PATIENCE = 40  # steps of waiting before squeezing past
ASIDE = 0.17  # how far off the lane's middle a waiting robot stands
SEES = 1.0  # a robot this close reports a spill
RESERVE, MARGIN, CHARGED, TOP_UP = 0.1, 1.6, 0.8, 0.5
IDLE, FETCH, DELIVER, CHARGE = 0, 1, 2, 3
BAY = 0.32  # metres between charging bays


def charging_bays(radius):
    """Places in the lower half of the dock, relative to its centre."""
    rows = np.arange(0.12 - radius, 0.01, BAY)
    reach = np.arange(-int(radius / BAY), int(radius / BAY) + 1) * BAY
    return np.array([(x, y) for y in rows for x in reach if np.hypot(x, y) < radius - 0.06])


class Roads:
    """Markers and the directed hops between them; the same for every world of a config."""

    def __init__(self, cfg):
        shelves = np.array(cfg.shelves())
        xs = np.unique(shelves[:, 0].round(9))
        half = shelves[0, 2]
        inner = (xs[:-1] + xs[1:]) / 2
        size = cfg.arena_size
        self.aisles = np.array([(xs[0] - half) / 2, *inner, (size + xs[-1] + half) / 2])
        low = (shelves[:, 1] - shelves[:, 3]).min()
        high = (shelves[:, 1] + shelves[:, 3]).max()
        middle = (low + high) / 2
        self.shelf_span = (low, high)
        self.width = cfg.aisle / 2
        n = len(self.aisles)
        # Up, down, up... ending on down so the top street always has a way out.
        self.up = np.array([i % 2 == 0 and i < n - 1 for i in range(n)])
        # Streets past the dock cross its upper half, so loads drop while driving by.
        radius = cfg.nest_radius
        self.west = np.arange(2 * radius - 0.06, radius + 0.1, -0.5).round(6)
        east = low - 0.25

        points: list[tuple[float, float]] = []
        index: dict[tuple[float, float], int] = {}
        self.hops: list[tuple[int, int, float]] = []

        def marker(x, y):
            key = (round(float(x), 6), round(float(y), 6))
            if key not in index:
                index[key] = len(points)
                points.append(key)
            return index[key]

        def road(a, b):
            a, b = np.array(a, float), np.array(b, float)
            parts = max(1, round(np.linalg.norm(b - a) / SPACING))
            line = [marker(*(a + (b - a) * i / parts)) for i in range(parts + 1)]
            for p, q in zip(line[:-1], line[1:], strict=True):
                self.hops += [(p, q, 1.0), (q, p, AGAINST)]

        self.lines = []  # one-way roads, for drawing
        top = (high + size) / 2
        for i, x in enumerate(self.aisles):
            # One-way right down to the dock: a two-way link lets two robots block each other.
            stops = [*((x, y) for y in self.west[::-1]), (x, east), (x, middle), (x, top)]
            stops = stops if self.up[i] else stops[::-1]
            for a, b in zip(stops[:-1], stops[1:], strict=True):
                road(a, b)
            self.lines.append((stops[0], stops[-1]))
        streets = [(y, False) for y in self.west]
        for y, right in (*streets, (east, True), (middle, False), (top, True)):
            across = self.aisles if right else self.aisles[::-1]
            for a, b in zip(across[:-1], across[1:], strict=True):
                road((a, y), (b, y))
            self.lines.append(((across[0], y), (across[-1], y)))

        self.points = np.array(points)
        g = len(points)
        out = [[(q, c) for p, q, c in self.hops if p == i] for i in range(g)]
        most = max(map(len, out))
        self.next = np.array([[q for q, _ in o] + [i] * (most - len(o)) for i, o in enumerate(out)])
        self.cost = np.array([[c for _, c in o] + [np.inf] * (most - len(o)) for o in out])

        ahead = self.points[self.next[:, 0]] - self.points
        self.ahead = ahead / np.linalg.norm(ahead, axis=-1, keepdims=True)  # lane direction
        self.across = np.stack([-self.ahead[:, 1], self.ahead[:, 0]], axis=-1)

    def nearest(self, pos):
        return ((pos[..., None, :] - self.points) ** 2).sum(-1).argmin(-1)

    def wrong_way(self, pos, move):
        """Whether each robot drove against the arrow of the aisle it is in."""
        off = np.abs(pos[..., 0, None] - self.aisles)
        aisle = off.argmin(-1)
        inside = (off.min(-1) < self.width) & (pos[..., 1] > self.shelf_span[0])
        inside &= pos[..., 1] < self.shelf_span[1]
        return inside & (move[..., 1] * np.where(self.up[aisle], 1, -1) < -0.02)


class Fleet:
    def __init__(self, sim):
        self.sim, cfg = sim, sim.cfg
        self.roads = Roads(cfg)
        w, n, g = cfg.n_worlds, cfg.n_robots, len(self.roads.points)
        self.dock = cfg.n_items  # target number of the first lane past the dock
        self.lanes = len(self.roads.west)
        self.bays = charging_bays(cfg.nest_radius)
        self.first_spot = self.dock + self.lanes
        columns = np.arange(0.25, cfg.arena_size - 0.2, SPACING)
        self.n_spots = len(columns)
        self.columns = columns
        targets = self.first_spot + self.n_spots
        self.target_pos = np.zeros((w, targets, 2))
        self.target_node = np.zeros((w, targets), int)
        self.field = np.zeros((w, targets, g))  # cost from each marker to each target
        self.toll = np.zeros((w, g))  # extra cost of markers known to be blocked
        self.known = np.zeros((w, cfg.n_movers), bool)  # reported spills
        self.down = np.zeros((w, n), bool)  # robots known to have stopped
        self.job = np.zeros((w, n), int)
        self.target = np.zeros((w, n), int)
        self.routed = self.target.copy()  # what the current route was made for
        self.bay = np.full((w, n), -1)
        self.lane = np.full((w, n), -1)  # which lane past the dock to use
        self.at = np.zeros((w, n), int)
        self.to = np.zeros((w, n), int)
        self.granted = np.zeros((w, n), bool)
        self.holds = np.zeros((w, n), bool)  # owns the marker it was last at
        self.final = np.zeros((w, n), bool)  # past the last marker
        self.waited = np.zeros((w, n), int)
        self.left = np.zeros((w, n))  # metres still to go
        self.goal = np.zeros((w, n, 2))
        self.shift = np.zeros((w, n, 2))  # how far to swing out round a waiting robot
        self.parked = np.zeros((w, n), bool)
        self.worlds = np.arange(w)[:, None]

    # --- events ---

    def reset(self, w):
        sim = self.sim
        for state in (self.job, self.waited, self.known, self.down):
            state[w] = 0
        for state in (self.granted, self.holds, self.final):
            state[w] = False
        self.bay[w] = self.lane[w] = -1
        self.target[w] = -1
        nest = sim.nest[w]
        self.target_pos[w, : self.dock] = sim.resource_pos[w]
        lanes = slice(self.dock, self.first_spot)
        self.target_pos[w, lanes, 0] = nest[0]
        self.target_pos[w, lanes, 1] = self.roads.west
        self.target_pos[w, self.first_spot :, 0] = self.columns
        self.target_pos[w, self.first_spot :, 1] = 0.3
        self.target_node[w] = self.roads.nearest(self.target_pos[w])
        # Loads drop while driving west past the dock, so aim for the marker just beyond it.
        x, y = self.roads.points.T
        beyond = (y == self.roads.west[:, None]) & (x <= nest[0])
        self.target_node[w, lanes] = np.where(beyond, x, -1).argmax(-1)
        self._close_markers(w)
        self._solve(w, slice(None))
        self._dispatch(w)
        self._advance(np.arange(sim.cfg.n_worlds) == w)

    def _close_markers(self, w):
        """Raise the cost of markers under restricted areas, reported spills and dead robots."""
        sim, points = self.sim, self.roads.points
        r = sim.cfg.robot_radius
        away = np.abs(points[:, None] - sim.zone_pos[w]) - sim.zone_half[w]
        shut = (np.hypot(*np.maximum(away, 0).transpose(2, 0, 1)) < r).any(-1)
        gap = np.linalg.norm(points[:, None] - sim.mover_pos[w], axis=-1)
        shut |= (self.known[w] & (gap < sim.mover_radius[w] + 2 * r)).any(-1)
        gap = np.linalg.norm(points[:, None] - sim.pos[w], axis=-1)
        stopped = (self.down[w] & (gap < 3 * r)).any(-1)  # can be passed on the free side
        self.toll[w] = np.where(shut, BLOCKED, np.where(stopped, SQUEEZE, 0.0))

    def _solve(self, w, targets):
        """Cheapest cost from every marker to the given targets."""
        roads = self.roads
        node = np.atleast_1d(self.target_node[w, targets])
        cost = roads.cost + self.toll[w][roads.next]
        field = np.full((len(node), len(roads.points)), np.inf)
        rows = np.arange(len(node))
        field[rows, node] = 0.0
        while True:
            better = np.minimum(field, (field[:, roads.next] + cost).min(-1))
            if (better == field).all():
                break
            field = better
        self.field[w, targets] = field

    # --- every step ---

    def update(self):
        """Call after the robots moved. Returns metres gained on the route."""
        sim, cfg = self.sim, self.sim.cfg
        old_left, old_target, old_job = self.left.copy(), self.target.copy(), self.job.copy()
        marker = np.linalg.norm(
            sim.pos - self.roads.points[self.roads.nearest(sim.pos)], axis=-1
        )
        sim.drift[marker < REACHED] = 0.0

        stopped = ~sim.working
        changed = (stopped != self.down).any(1)
        self.down = stopped
        if cfg.n_debris:
            near = np.linalg.norm(sim.mover_pos[:, :, None] - sim.pos[:, None], axis=-1) < SEES
            spill = np.arange(cfg.n_movers) >= cfg.n_people
            seen = (near & sim.working[:, None]).any(-1) & spill & sim.mover_active
            changed |= (seen & ~self.known).any(1)
            self.known |= seen
        moved = (self.target_pos[:, : self.dock] != sim.resource_pos).any(-1) & sim.available
        for w in np.flatnonzero(changed | moved.any(1)):
            self.target_pos[w, : self.dock][moved[w]] = sim.resource_pos[w][moved[w]]
            self.target_node[w, : self.dock][moved[w]] = self.roads.nearest(
                sim.resource_pos[w][moved[w]]
            )
            if changed[w]:
                self._close_markers(w)
                self._solve(w, slice(None))
            else:
                self._solve(w, np.flatnonzero(moved[w]))

        self._finish_jobs()
        waiting = (self.job == IDLE) & sim.working
        for w in np.flatnonzero(waiting.any(1)):
            self._dispatch(w)
        self._advance()
        same = (self.target == old_target) & (self.job == old_job)
        return np.where(same, np.clip(old_left - self.left, -0.12, 0.12), 0.0)

    def _need(self, metres):
        cfg = self.sim.cfg
        return RESERVE + MARGIN * metres * (cfg.drive_drain + cfg.idle_drain) / cfg.max_wheel_speed

    def _finish_jobs(self):
        sim, job = self.sim, self.job
        node = np.where(self.final, self.at, self.to)
        home = np.minimum(self.field[self.worlds, self.dock, node], 60) * SPACING
        carrying = sim.carrying > 0
        item = np.maximum(self.target, 0)
        gone = ~np.take_along_axis(sim.available, np.minimum(item, self.dock - 1), 1)
        over = ~sim.working | ((job == FETCH) & gone) | ((job == DELIVER) & ~carrying)
        over |= (job == CHARGE) & (sim.battery >= CHARGED)
        job[over] = IDLE
        low = sim.working & ~carrying & (sim.battery < self._need(home)) & (job != CHARGE)
        job[low] = CHARGE
        job[carrying & sim.working] = DELIVER
        self.bay[job != CHARGE] = -1

    def _dispatch(self, w):
        """Give jobs to idle robots: nearest pair first, half-staffed heavy loads before new."""
        sim = self.sim
        job, field = self.job[w], self.field[w]
        node = self.roads.nearest(sim.pos[w])
        idle = (job == IDLE) & sim.working[w]
        if not idle.any():
            return
        crew = np.bincount(self.target[w][job == FETCH], minlength=self.dock)[: self.dock]
        wants = np.where(sim.available[w], np.where(sim.heavy, 2, 1) - crew, 0)
        if not (wants > 0).any() and (sim.battery[w][idle] >= CHARGED).all():
            return
        there = field[: self.dock, node].T  # N K
        back = field[self.dock, self.target_node[w, : self.dock]]
        trip = np.minimum(there + back, 60) * SPACING
        able = (sim.battery[w][:, None] >= self._need(trip)) | (sim.battery[w][:, None] >= CHARGED)
        price = np.where(idle[:, None] & able & (there < BLOCKED), there, np.inf)
        while idle.any() and (wants > 0).any():
            partial = sim.heavy & (wants == 1)
            open_ = partial if np.isfinite(price[:, partial]).any() else wants > 0
            if np.isfinite(price).any(1).sum() < 2 and (open_ & ~sim.heavy).any():
                open_ = open_ & ~sim.heavy  # nobody to share a heavy load with yet
            choice = np.where(open_, price, np.inf)
            n, k = np.unravel_index(choice.argmin(), choice.shape)
            if not np.isfinite(choice[n, k]):
                break
            job[n], self.target[w, n], idle[n], wants[k] = FETCH, k, False, wants[k] - 1
            price[n] = np.inf
        spare = idle & (sim.battery[w] < CHARGED) & ((sim.battery[w] < TOP_UP) | ~(wants > 0).any())
        job[spare] = CHARGE

    def _choose_goals(self):
        """Turn each job into a target number and an exact place to stand."""
        sim, cfg = self.sim, self.sim.cfg
        w_all, n = self.worlds, cfg.n_robots
        for w, i in zip(*np.nonzero((self.job == CHARGE) & (self.bay < 0)), strict=True):
            free = np.setdiff1d(np.arange(len(self.bays)), self.bay[w])
            if len(free):
                self.bay[w, i] = free[0]
        for w, i in zip(*np.nonzero((self.job == DELIVER) & (self.lane < 0)), strict=True):
            busy = np.bincount(self.lane[w][self.lane[w] >= 0], minlength=self.lanes)
            far = self.field[w, self.dock : self.first_spot, self.roads.nearest(sim.pos[w, i])]
            self.lane[w, i] = (far + 3 * busy).argmin()
        self.lane[self.job != DELIVER] = -1
        parked = (self.job == IDLE) | ((self.job == CHARGE) & (self.bay < 0))
        clear = np.abs(self.columns - sim.nest[:, None, 0]) > cfg.nest_radius + 0.25
        order = np.argsort(~clear, axis=1, kind="stable")
        spot = order[w_all, np.arange(n) % clear.sum(1, keepdims=True)]
        at_dock = (self.job == DELIVER) | ((self.job == CHARGE) & (self.bay >= 0))
        # Charging robots use the lane nearest the bays.
        lane = np.where(self.job == DELIVER, self.lane, self.lanes - 1)
        target = np.where(at_dock, self.dock + lane, self.target)
        target = np.where(parked, self.first_spot + spot, target)
        goal = self.target_pos[w_all, target]
        charging = (self.job == CHARGE) & (self.bay >= 0)
        goal = np.where(charging[..., None], sim.nest[:, None] + self.bays[self.bay], goal)

        # Two robots at a heavy load stand on either side of it, the first one further along.
        fetch = self.job == FETCH
        heavy = fetch & sim.heavy[np.minimum(target, self.dock - 1)]
        if heavy.any():
            gap = np.linalg.norm(goal - sim.pos, axis=-1)
            pair = heavy[:, :, None] & heavy[:, None] & (target[:, :, None] == target[:, None])
            tie = np.arange(n)[:, None] > np.arange(n)
            closer = (gap[:, None] < gap[:, :, None]) | ((gap[:, None] == gap[:, :, None]) & tie)
            second = (pair & closer).any(-1)
            node = self.target_node[w_all, target]
            across = self.roads.across[node]
            load = ((goal - self.roads.points[node]) * across).sum(-1)
            aside = np.clip(np.where(load < 0, -ASIDE, ASIDE), load - 0.15, load + 0.15) - load
            place = np.where(second, -0.16, 0.16)[..., None] * self.roads.ahead[node]
            goal = np.where(heavy[..., None], goal + place + aside[..., None] * across, goal)
        self.parked = heavy
        return target, goal

    def _advance(self, only=None):
        """Move each robot's route along and hand out reservations."""
        sim, roads, points = self.sim, self.roads, self.roads.points
        w_all = self.worlds
        old_target = self.routed
        target, self.goal = self._choose_goals()
        self.target, self.routed = target, target.copy()
        goal_node = self.target_node[w_all, target]
        fields = self.field[w_all, target]  # W N G

        gap = np.linalg.norm(sim.pos[:, :, None] - points, axis=-1)  # W N G
        lost = np.take_along_axis(gap, self.to[..., None], -1)[..., 0] > 1.6 * SPACING
        # With a new target, a robot on the road carries on from its marker; others join afresh.
        back = np.take_along_axis(gap, self.at[..., None], -1)[..., 0]
        self.holds &= back < RELEASE
        changed = target != old_target
        join = (changed & self.final & ~self.holds) | (lost & ~self.final)
        if only is not None:
            join |= only[:, None]
        self.final &= ~changed
        price = np.where(gap < 1.3 * SPACING, fields + 1.5 * gap / SPACING, 1e7 + gap)
        # Leave the dock downstream, not through the marker where others are arriving.
        doors = self.target_node[:, self.dock : self.first_spot]
        door = (doors[..., None] == np.arange(len(points))).any(1)[:, None]
        price += np.where(door & (goal_node[..., None] != np.arange(len(points))), 4, 0)
        entry = price.argmin(-1)
        self.at = np.where(join, entry, self.at)
        self.to = np.where(join, entry, self.to)
        self.granted &= ~join
        self.holds &= ~join
        self.final &= ~join

        there = np.linalg.norm(sim.pos - points[self.to] - self.shift, axis=-1) < REACHED
        # Close enough to the goal itself counts too, so nobody drives past it and back.
        to_goal = np.linalg.norm(self.goal - sim.pos, axis=-1)
        there &= self.granted  # only a reserved marker can be taken
        self.at = np.where(there, self.to, self.at)
        self.holds |= there
        self.final |= (there & (self.at == goal_node)) | ((to_goal < 0.3) & (self.job != DELIVER))
        pick = there | ~self.granted  # those still waiting may change their mind
        onward = roads.next[self.at]
        onward_cost = roads.cost[self.at] + self.toll[w_all[..., None], onward]
        onward_cost = onward_cost + np.take_along_axis(fields, onward, -1)
        best = np.take_along_axis(onward, onward_cost.argmin(-1)[..., None], -1)[..., 0]
        self.to = np.where(pick & self.holds & ~self.final, best, self.to)
        self.granted &= ~there

        self._pass_waiting()
        self._reserve(gap)
        rest = np.take_along_axis(fields, self.to[..., None], -1)[..., 0]
        hop = np.take_along_axis(gap, self.to[..., None], -1)[..., 0]
        self.left = np.where(self.final, to_goal, np.minimum(rest, 200) * SPACING + hop)

    def _pass_waiting(self):
        """Swing to the free side of the lane where another robot stands in it."""
        sim, roads = self.sim, self.roads
        stands = (self.parked & self.final) | ~sim.working
        apart = sim.pos[:, None] - roads.points[self.to][:, :, None]  # W N N 2
        side = (apart * roads.across[self.to][:, :, None]).sum(-1)
        near = np.linalg.norm(apart, axis=-1) < 0.42
        near &= stands[:, None] & (np.abs(side) < 0.33)
        near[:, np.arange(sim.cfg.n_robots), np.arange(sim.cfg.n_robots)] = False
        push = np.where(near, np.where(side > 0, -0.15, 0.15), 0).sum(-1)
        self.shift = np.clip(push, -0.15, 0.15)[..., None] * roads.across[self.to]

    def _reserve(self, gap):
        sim = self.sim
        w, n, g = gap.shape
        holder = np.full((w, g), -1)
        # A robot keeps its marker until it is past it, unless it pulled over or stopped for good.
        self.granted &= ~self.final & sim.working
        self.holds &= ~(self.parked & self.final) & sim.working
        for held, node in ((self.granted, self.to), (self.holds, self.at)):
            a, b = np.nonzero(held)
            holder[a, node[a, b]] = b
        travelling = ~self.final & sim.working
        asks = travelling & ~self.granted
        owner = holder[self.worlds, self.to]
        free = asks & ((owner < 0) | (owner == np.arange(n)))
        # Loaded robots go first, then whoever has waited longest.
        rank = self.waited + 1000 * (sim.carrying > 0) + np.arange(n)[::-1] / n
        a, b = np.nonzero(free)
        order = np.argsort(-rank[a, b], kind="stable")
        a, b = a[order], b[order]
        _, first = np.unique(a * g + self.to[a, b], return_index=True)
        self.granted[a[first], b[first]] = True
        self.waited = np.where(travelling & ~self.granted, self.waited + 1, 0)
        # Out of patience: squeeze in beside whoever is there, but only one robot per marker.
        crowd = np.zeros((w, g), int)
        for held, node in ((self.granted, self.to), (self.holds, self.at)):
            a, b = np.nonzero(held)
            np.add.at(crowd, (a, node[a, b]), 1)
        a, b = np.nonzero((self.waited > PATIENCE) & (crowd[self.worlds, self.to] < 2))
        _, first = np.unique(a * g + self.to[a, b], return_index=True)
        self.granted[a[first], b[first]] = True

    # --- advice ---

    def advice(self):
        """Vector to the next place to be, whether to go, and metres left on the route."""
        spot = np.where(self.final[..., None], self.goal, self.roads.points[self.to] + self.shift)
        return spot - self.sim.pos, self.granted | self.final, self.left
