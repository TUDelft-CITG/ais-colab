import numpy as np
import pytest
import shapely

from ais_colab import _hull


def shapely_area(points):
    hull = shapely.convex_hull(shapely.multipoints(points))
    area = shapely.area(hull)
    return area


def test_rolling_area_matches_shapely_at_projected_coordinates():
    rng = np.random.default_rng(0)
    # Rounding to whole metres produces duplicate and collinear points.
    xy = np.round(np.cumsum(rng.normal(0, 3, (500, 2)), axis=0)) + [600_000, 6_100_000]
    starts = np.maximum(np.arange(500) - 29, 0)
    expected = [shapely_area(xy[start : i + 1]) for i, start in enumerate(starts)]
    np.testing.assert_allclose(_hull.rolling_convex_hull_area(xy, starts), expected, atol=1e-6)


@pytest.mark.parametrize(
    "points, area",
    [
        ([], 0.0),
        ([[0, 0], [1, 1]], 0.0),
        ([[0, 0], [1, 1], [2, 2]], 0.0),
        ([[5, 5], [5, 5], [5, 5]], 0.0),
        ([[0, 0], [4, 0], [4, 3], [0, 3], [2, 1]], 12.0),
    ],
)
def test_area_of_degenerate_and_simple_sets(points, area):
    assert _hull.convex_hull_area(np.array(points, dtype=float).reshape(-1, 2)) == area


def test_rejects_a_start_after_its_own_index():
    with pytest.raises(ValueError, match="starts"):
        _hull.rolling_convex_hull_area(np.zeros((2, 2)), np.array([1, 1]))


@pytest.mark.parametrize("seed", range(5))
def test_matches_shapely_on_crowded_integer_grids(seed):
    # A small grid forces many duplicate points, collinear edges and ties in x.
    xy = np.random.default_rng(seed).integers(0, 5, (40, 2)).astype(float)
    for n in range(1, len(xy) + 1):
        assert _hull.convex_hull_area(xy[:n]) == pytest.approx(shapely_area(xy[:n]), abs=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_matches_shapely_on_nearly_collinear_points(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1000, 50)
    xy = np.column_stack([x, 0.3 * x + rng.normal(0, 1e-9, 50)]) + [600_000, 6_100_000]
    assert _hull.convex_hull_area(xy) == pytest.approx(shapely_area(xy), abs=1e-4)


def test_area_does_not_depend_on_order_rotation_or_position():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 100, (60, 2))
    area = _hull.convex_hull_area(xy)
    angle = 0.7
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for moved in (rng.permutation(xy), xy @ rotation.T, xy + [600_000, 6_100_000]):
        assert _hull.convex_hull_area(moved) == pytest.approx(area, rel=1e-8)
