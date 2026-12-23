"""Named warehouse situations. Each hazard can be tested alone, then all together."""

from dataclasses import replace

from swarm.sim.config import SimConfig

# Rates are per second; one run lasts up to 120 simulated seconds.
_HAZARDS = {
    "breakdowns": dict(breakdown_rate=1 / 600),  # about 1 robot in 6 per full run
    "blind_sensors": dict(sensor_failure_rate=1 / 120, miss_rate=0.2, sensor_noise=0.04),
    "bad_wheels": dict(wheel_bias=0.1, wheel_slip=0.15),
    "people": dict(n_people=3),
    "spills": dict(n_debris=4),
    "dropped_loads": dict(drop_rate=1 / 20),
    "navigation_drift": dict(drift_rate=0.08),
    "low_batteries": dict(min_start_battery=0.15, drive_drain=1 / 90),
    "restricted_zones": dict(n_zones=2),
    "late_orders": dict(late_orders=0.5),
}


def _merge(hazards):
    merged = {}
    for settings in hazards:
        merged |= settings
    return merged


_WAREHOUSE = dict(layout="warehouse", traffic=True, arena_size=6.0, n_circles=0, n_boxes=0)

SCENARIOS: dict[str, dict] = {
    "open_floor": {},
    "warehouse": _WAREHOUSE,
    **{name: _WAREHOUSE | settings for name, settings in _HAZARDS.items()},
    "everything": _WAREHOUSE | _merge(_HAZARDS.values()),
}


def scenario(name: str, **changes) -> SimConfig:
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose from {', '.join(SCENARIOS)}")
    return replace(SimConfig(), **(SCENARIOS[name] | changes))


def scaled(name: str, robots: int, **changes) -> SimConfig:
    """A bigger swarm in a building that grows with it: same floor space, loads and
    hazards per robot, and a dock that grows too, as the usual 10-robot scenario."""
    base = scenario(name)
    grow = robots / base.n_robots
    counts = ("n_circles", "n_boxes", "n_light", "n_heavy", "n_zones", "n_people", "n_debris")
    sizes = {c: round(getattr(base, c) * grow) for c in counts}
    return replace(
        base, n_robots=robots, arena_size=base.arena_size * grow**0.5,
        nest_radius=base.nest_radius * grow**0.5, **(sizes | changes)
    )
