import dask_geopandas
import geopandas as gpd
import pandas as pd
import pytest

from ais_colab.pipeline.trajectory.segmentation import trajectorize_dataframe


@pytest.mark.parametrize("partition_method", ["vessel", "spatiotemporal"])
def test_disk_shuffle_output_is_writable_geoparquet(tmp_path, partition_method):
    """The disk shuffle returns plain DataFrames; the result must still be GeoParquet (#46)."""
    n = 50
    points = pd.DataFrame(
        {
            "mmsi": [219000001] * n + [219000002] * n,
            "base_date_time": list(pd.date_range("2024-01-01", periods=n, freq="10s")) * 2,
            "longitude": [11.0 + i * 1e-4 for i in range(2 * n)],
            "latitude": [55.0 + i * 1e-4 for i in range(2 * n)],
            "cog": 90.0,
            "heading": 90.0,
            "sog": 5.0,
        }
    )
    gdf = gpd.GeoDataFrame(
        points,
        geometry=gpd.points_from_xy(points.longitude, points.latitude),
        crs="EPSG:4326",
    )
    ddf = dask_geopandas.from_geopandas(gdf, npartitions=2)

    result = trajectorize_dataframe(
        ddf,
        n_partitions=4,
        shuffle_backend="disk",
        partition_method=partition_method,
        global_bounds={
            "x_min": points.longitude.min(),
            "x_max": points.longitude.max(),
            "y_min": points.latitude.min(),
            "y_max": points.latitude.max(),
            "t_min": points.base_date_time.min(),
            "t_max": points.base_date_time.max(),
        },
    )
    output = tmp_path / "trajectories.parquet"
    result.reset_index(drop=True).to_parquet(output)

    written = gpd.read_parquet(output)
    assert len(written) == 2 * n
    assert written.crs == gdf.crs
