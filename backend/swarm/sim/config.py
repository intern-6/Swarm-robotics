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

    def __post_init__(self):
        for name in ("n_worlds", "n_robots", "max_steps", "ticks_per_step", "n_rays"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        for name in ("n_circles", "n_boxes", "n_light", "n_heavy", "sensor_noise",
                     "idle_drain", "drive_drain", "charge_rate"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        for name in ("arena_size", "nest_radius", "cell_size", "robot_radius", "wheel_base",
                     "max_wheel_speed", "pickup_radius", "dt", "ray_range", "resource_range"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.n_resources == 0:
            raise ValueError("at least one resource is needed")
        if self.n_heavy and self.n_robots < 2:
            raise ValueError("heavy resources need at least 2 robots")
        if self.max_wheel_speed * self.dt >= self.robot_radius:
            raise ValueError(
                "robots would move more than their own radius per tick and could pass through "
                "obstacles; lower max_wheel_speed or dt"
            )

    @property
    def n_resources(self) -> int:
        return self.n_light + self.n_heavy
