"""Survey path planning for the radiation-search drone."""

import matplotlib.pyplot as plt
import numpy as np


def _axis_points(low: float, high: float, spacing: float) -> np.ndarray:
    """Return points from low to high, `spacing` apart, always including high.

    If spacing does not divide the range evenly, the last gap is shorter.
    """
    points = np.arange(low, high, spacing)
    if len(points) and np.isclose(points[-1], high):
        points = points[:-1]  # float rounding can leave a near-copy of high
    return np.append(points, high)


def lawnmower_waypoints(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    spacing: float,
    height: float,
) -> list[np.ndarray]:
    """Return [x, y, z] waypoints covering a rectangle in a back-and-forth path.

    Rows run along x and are `spacing` apart in y. Waypoints are also `spacing`
    apart within each row, so a reading at every waypoint samples the whole area
    and not just its edges.
    """
    if spacing <= 0:
        raise ValueError("spacing must be positive")
    if x_max < x_min or y_max < y_min:
        raise ValueError("max bounds must not be below min bounds")

    xs = _axis_points(x_min, x_max, spacing)
    waypoints = []
    for row, y in enumerate(_axis_points(y_min, y_max, spacing)):
        row_xs = xs if row % 2 == 0 else xs[::-1]
        waypoints.extend(np.array([x, y, height]) for x in row_xs)
    return waypoints


def plot_waypoints(waypoints: list[np.ndarray]) -> None:
    """Plot a top-down view of the waypoint path."""
    path = np.array(waypoints)
    _, ax = plt.subplots()
    ax.plot(path[:, 0], path[:, 1], "o-", markersize=4)
    ax.plot(*path[0, :2], "g^", markersize=11, label="start")
    ax.plot(*path[-1, :2], "rs", markersize=9, label="end")
    ax.set(xlabel="x (m)", ylabel="y (m)", title="Lawnmower survey path", aspect="equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_waypoints(lawnmower_waypoints(0, 10, 0, 10, spacing=1.0, height=1.0))
