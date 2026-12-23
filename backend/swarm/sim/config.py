from dataclasses import dataclass


@dataclass(frozen=True)
class SimConfig:
    """Settings for a batch of worlds. Metres, seconds, radians; battery runs 0 to 1."""

    n_worlds: int = 1
    n_robots: int = 10

    # world
    arena_size: float = 5.0
    n_circles: int = 3
    n_boxes: int = 2
    n_light: int = 8
    n_heavy: int = 3
    nest_radius: float = 0.5
    cell_size: float = 0.5  # grid used to measure exploration
    max_steps: int = 600

    # robot
    robot_radius: float = 0.1
    wheel_base: float = 0.15
    max_wheel_speed: float = 0.3
    pickup_radius: float = 0.25

    # time: one policy step is `ticks_per_step` physics ticks of `dt`
    dt: float = 0.1
    ticks_per_step: int = 2

    # battery, per second
    idle_drain: float = 1 / 600
    drive_drain: float = 1 / 150  # extra, at full speed
    charge_rate: float = 1 / 20

    # sensors
    n_rays: int = 8
    ray_range: float = 1.5
    resource_range: float = 1.0
    sensor_noise: float = 0.01  # standard deviation of distance readings

    # warehouse layout and hazards, all off by default; rates are per second
    layout: str = "random"  # or "warehouse": rows of shelves with aisles
    aisle: float = 0.7
    n_zones: int = 0  # restricted areas: passable, but robots must keep out
    n_people: int = 0  # walk about and stop for robots
    person_speed: float = 0.2
    n_debris: int = 0  # spills and fallen boxes that appear during the run
    breakdown_rate: float = 0.0  # robot stops for good
    sensor_failure_rate: float = 0.0  # one distance sensor goes blind
    miss_rate: float = 0.0  # chance per reading of not noticing a resource
    wheel_bias: float = 0.0  # lasting speed error of each wheel
    wheel_slip: float = 0.0  # momentary speed error
    drop_rate: float = 0.0  # carried load falls off
    drift_rate: float = 0.0  # nest direction error, rad per sqrt(second)
    min_start_battery: float = 1.0
    late_orders: float = 0.0  # share of resources that arrive during the run
    traffic: bool = False  # road network, reservations and a dispatcher; see fleet.py
    vary_hazards: bool = False  # each world gets its own severity, from none to full

    def __post_init__(self):
        for name in ("n_worlds", "n_robots", "max_steps", "ticks_per_step", "n_rays"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        for name in ("n_circles", "n_boxes", "n_light", "n_heavy", "sensor_noise",
                     "idle_drain", "drive_drain", "charge_rate",
                     "n_zones", "n_people", "person_speed", "n_debris", "breakdown_rate",
                     "sensor_failure_rate", "wheel_bias", "wheel_slip", "drop_rate",
                     "drift_rate"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        for name in ("arena_size", "nest_radius", "cell_size", "robot_radius", "wheel_base",
                     "max_wheel_speed", "pickup_radius", "dt", "ray_range", "resource_range"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("miss_rate", "late_orders"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 0 < self.min_start_battery <= 1:
            raise ValueError("min_start_battery must be above 0 and at most 1")
        if self.layout not in ("random", "warehouse"):
            raise ValueError("layout must be 'random' or 'warehouse'")
        if self.layout == "warehouse" and not self.shelves():
            raise ValueError("arena_size is too small for warehouse shelves")
        if self.traffic and self.layout != "warehouse":
            raise ValueError("traffic control needs the warehouse layout")
        if self.n_resources == 0:
            raise ValueError("at least one resource is needed")
        if self.n_heavy and self.n_robots < 2:
            raise ValueError("heavy resources need at least 2 robots")
        if self.top_speed * self.dt >= self.robot_radius:
            raise ValueError(
                "robots would move more than their own radius per tick and could pass through "
                "obstacles; lower max_wheel_speed or dt"
            )

    @property
    def top_speed(self) -> float:
        """Fastest a wheel can go, including wheel faults."""
        return self.max_wheel_speed * (1 + self.wheel_bias + 3 * self.wheel_slip)

    @property
    def n_resources(self) -> int:
        return self.n_light + self.n_heavy

    @property
    def n_items(self) -> int:
        """Resources, plus the two halves each heavy one can split into."""
        return self.n_resources + 2 * self.n_heavy

    @property
    def n_movers(self) -> int:
        return self.n_people + self.n_debris

    @property
    def box_count(self) -> int:
        return len(self.shelves()) + self.n_boxes

    def shelves(self) -> list[tuple[float, float, float, float]]:
        """Shelf rows as (x, y, half width, half length), with a dock area at the bottom."""
        if self.layout != "warehouse":
            return []
        depth, dock = 0.3, 2 * self.nest_radius + self.aisle
        rows = int((self.arena_size - self.aisle + 1e-9) / (depth + self.aisle))
        length = (self.arena_size - dock - 2 * self.aisle) / 2  # a cross aisle splits each row
        if rows < 1 or length < depth:
            return []
        side = (self.arena_size - rows * depth - (rows - 1) * self.aisle) / 2
        return [
            (side + depth / 2 + i * (depth + self.aisle), y, depth / 2, length / 2)
            for i in range(rows)
            for y in (dock + length / 2, dock + 1.5 * length + self.aisle)
        ]
