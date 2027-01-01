"""Simulated drone with noisy positioning, a battery and a radiation detector."""

from types import ModuleType

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from survey import lawnmower_waypoints


def _import_radiation() -> ModuleType:
    """Import radiation.py without showing the plot it draws at import time.

    radiation.py calls heatmap_check() at module level, which would block on a
    plot window. Once that call is under a __main__ guard, this function can be
    replaced by a plain `import radiation`.
    """
    original_show = plt.show
    scratch_figure = plt.figure()
    plt.show = lambda *args, **kwargs: None
    try:
        import radiation
    finally:
        plt.show = original_show
        plt.close(scratch_figure)
    return radiation


radiation = _import_radiation()
rng = np.random.default_rng()

ARRIVAL_TOLERANCE = 0.05  # meters


class SimDrone:
    """Drone simulator that separates true position from reported position."""

    def __init__(
        self,
        start_pos: np.ndarray,
        speed: float = 1.0,
        dt: float = 0.1,
        battery: float = 100.0,
        drain_per_s: float = 0.5,
        pos_noise_std: float = 0.1,
        dropout_prob: float = 0.02,
    ) -> None:
        """Set up the drone at start_pos (m); speed in m/s, dt in s, battery in %."""
        self.true_pos = np.array(start_pos, dtype=float)  # hidden ground truth
        self.speed = speed
        self.dt = dt
        self.battery = battery
        self.drain_per_s = drain_per_s
        self.pos_noise_std = pos_noise_std
        self.dropout_prob = dropout_prob
        self.time = 0.0
        self.last_reading: int | None = None

    def _spend_time(self, seconds: float) -> None:
        """Advance the clock and drain the battery, stopping at 0 %."""
        self.time += seconds
        self.battery = max(0.0, self.battery - self.drain_per_s * seconds)

    def step(self, target: np.ndarray) -> bool:
        """Move toward target for one time step; return True once it is reached.

        With an empty battery the drone does not move, so loops that wait for
        arrival should also check `battery`.
        """
        if self.battery > 0:
            offset = target - self.true_pos
            distance = np.linalg.norm(offset)
            max_move = self.speed * self.dt
            if distance <= max_move:
                self.true_pos = np.array(target, dtype=float)
            else:
                self.true_pos = self.true_pos + offset / distance * max_move
            self._spend_time(self.dt)
        return bool(np.linalg.norm(target - self.true_pos) <= ARRIVAL_TOLERANCE)

    def reported_position(self) -> np.ndarray | None:
        """Return a noisy position estimate, or None on signal loss."""
        if rng.random() < self.dropout_prob:
            return None
        return self.true_pos + rng.normal(0.0, self.pos_noise_std, size=3)

    def take_reading(self, source_pos: np.ndarray, s: float, b: float, t: float) -> int:
        """Hover for t seconds and return the detector count at the true position.

        Raises RuntimeError if the battery is already empty.
        """
        if self.battery <= 0:
            raise RuntimeError("cannot take a reading: battery is empty")
        lam = radiation.expected_rate(self.true_pos, source_pos, s, b, t)
        self.last_reading = int(radiation.detector_reading(lam))
        self._spend_time(t)
        return self.last_reading

    def get_state(self) -> dict:
        """Return what the drone knows; reported_pos is a fresh noisy sample."""
        return {
            "time": self.time,
            "reported_pos": self.reported_position(),
            "battery": self.battery,
            "last_reading": self.last_reading,
        }


def fly_survey(
    drone: SimDrone,
    waypoints: list[np.ndarray],
    source_pos: np.ndarray,
    s: float,
    b: float,
    t: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Fly the waypoints, reading at each one, until done or out of battery.

    Position is polled once per step. Returns (true path, reading positions,
    counts, number of dropouts).
    """
    path, reading_positions, counts = [drone.true_pos], [], []
    dropouts = 0
    for waypoint in waypoints:
        arrived = False
        while not arrived and drone.battery > 0:
            arrived = drone.step(waypoint)
            path.append(drone.true_pos)
            dropouts += drone.get_state()["reported_pos"] is None
        if drone.battery <= 0:
            break
        counts.append(drone.take_reading(source_pos, s, b, t))
        reading_positions.append(drone.true_pos)
    return np.array(path), np.array(reading_positions), np.array(counts), dropouts


def expected_grid(
    axis: np.ndarray, height: float, source_pos: np.ndarray, s: float, b: float, t: float
) -> np.ndarray:
    """Return expected counts on a square grid, indexed [y, x]."""
    return np.array([
        [radiation.expected_rate(np.array([x, y, height]), source_pos, s, b, t) for x in axis]
        for y in axis
    ])


def plot_survey(
    grid: np.ndarray,
    size: float,
    path: np.ndarray,
    reading_positions: np.ndarray,
    counts: np.ndarray,
    source_pos: np.ndarray,
) -> None:
    """Plot the heatmap, flown path and readings on one shared log color scale."""
    norm = LogNorm(vmin=grid.min(), vmax=grid.max())
    _, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(
        grid, origin="lower", extent=[0, size, 0, size], norm=norm, interpolation="bilinear"
    )
    ax.plot(path[:, 0], path[:, 1], color="white", linewidth=1, label="flown path")
    ax.scatter(
        reading_positions[:, 0], reading_positions[:, 1], c=counts, norm=norm,
        s=60, edgecolors="black", linewidths=0.8, label="readings", zorder=3, clip_on=False,
    )
    ax.plot(
        *source_pos[:2], "r*", markersize=7, label="source", zorder=4
    )
    ax.set(xlabel="x (m)", ylabel="y (m)", title="Survey readings over expected counts")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3, facecolor="lightgray")
    plt.colorbar(image, ax=ax, label="counts per reading (log scale)")
    plt.tight_layout()
    plt.show()


def main() -> None:
    """Fly a lawnmower survey over a known source, then print and plot results."""
    size, height = 10.0, 1.0
    source_pos = np.array([5.0, 5.0, 0.0])
    s, b, t = 1000, 1, 0.5

    waypoints = lawnmower_waypoints(0, size, 0, size, spacing=1.0, height=height)
    drone = SimDrone(start_pos=np.array([0.0, 0.0, 0.0]))
    path, reading_positions, counts, dropouts = fly_survey(drone, waypoints, source_pos, s, b, t)

    print(f"Readings taken: {len(counts)} of {len(waypoints)} waypoints")
    print(f"Final battery: {drone.battery:.1f} %")
    print(f"Dropouts: {dropouts}")

    grid = expected_grid(np.linspace(0, size, 100), height, source_pos, s, b, t)
    plot_survey(grid, size, path, reading_positions, counts, source_pos)


if __name__ == "__main__":
    main()
