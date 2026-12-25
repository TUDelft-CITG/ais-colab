"""Commands to create and process trajectories."""
from pathlib import Path
import tomllib

import click

from ais_colab.dask_utils import get_dask_client
from ais_colab.pipeline.trajectory.compute import TrajectoryInputError, run_linestring_generation, run_outlier_filtering, run_segment_generation, run_trajectory_computation
from ..common import _default_output_path

@click.group(name="trajectory")
def trajectory():
    """
    Consolidated commands for AIS trajectory creation, segmentation, and feature engineering.
    """
    pass



@trajectory.command(name="filter-outliers")
@click.argument(
    "input-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to output cleaned GeoParquet file. Defaults to input file name with -cleaned.geoparquet extension.",
)
@click.option(
    "--config-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional path to a TOML config file with an [outlier] section (v_max, d_min). Falls back to defaults (v_max=50.0, d_min=300.0) if omitted.",
)
def filter_outliers(input_file, output_file, config_file):
    """
    Drop speed-implausible position outliers per vessel from preprocessed points.
    """
    output_file = output_file or _default_output_path(input_file, "-cleaned.geoparquet")
    v_max, d_min = None, None
    if config_file:
        with open(config_file, "rb") as f:
            config = tomllib.load(f)
        outlier_cfg = config.get("outlier", {})
        v_max = outlier_cfg.get("v_max")
        d_min = outlier_cfg.get("d_min")
    run_outlier_filtering(input_file, output_file, v_max=v_max, d_min=d_min)


@trajectory.command(name="compute")
@click.argument(
    "input-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to output trajectorized Parquet directory. Defaults to input file name with -trajectorized.geoparquet extension.",
)
@click.option(
    "--vessel-id-col",
    type=str,
    default="mmsi",
    help="Vessel identifier column name.",
)
@click.option(
    "--time-col",
    type=str,
    default="base_date_time",
    help="Timestamp column name.",
)
@click.option(
    "--x-col",
    type=str,
    default="longitude",
    help="Longitude column name.",
)
@click.option(
    "--y-col",
    type=str,
    default="latitude",
    help="Latitude column name.",
)
@click.option(
    "--scheduler",
    type=str,
    default=None,
    help="Dask scheduler URL.",
)
@click.option(
    "--shuffle-backend",
    type=click.Choice(["tasks", "p2p", "disk"]),
    default="disk",
    help="Shuffle backend to use for Dask.",
)
@click.option(
    "--n-partitions",
    type=int,
    default=128,
    help="Number of Dask partitions to split the dataset into.",
)
@click.option(
    "--gap-threshold-hours",
    type=float,
    default=1.0,
    help="Maximum time gap in hours to segment trips.",
)
@click.option(
    "--input-crs",
    type=str,
    default="EPSG:4326",
    help="Coordinate reference system of the input coordinates.",
)
@click.option(
    "--partition-method",
    type=click.Choice(["vessel", "spatiotemporal"]),
    default="vessel",
    help="Partitioning method to use.",
)
@click.option(
    "--hilbert-p",
    type=int,
    default=16,
    help="Hilbert curve resolution order.",
)
@click.option(
    "--epoch-time",
    is_flag=True,
    default=False,
    help="Represent timestamps as epoch-relative times (projected to 1970-01-01).",
)
@click.option(
    "--exclude-moored",
    is_flag=True,
    default=False,
    help="Drop points with AIS navigational status 'moored' (code 5) before segmentation. "
         "Off by default; moored vessels otherwise generate many spurious short trips from GPS jitter.",
)
@click.option(
    "--status-col",
    type=str,
    default="status",
    help="Navigational status column name, used with --exclude-moored.",
)
def compute(input_file, output_file, vessel_id_col, time_col, x_col, y_col, scheduler, shuffle_backend, n_partitions, input_crs, gap_threshold_hours, partition_method, hilbert_p, epoch_time, exclude_moored, status_col):
    """
    Voyage segmentation and feature engineering on Dask.
    """
    output_file = output_file or _default_output_path(input_file, "-trajectorized.geoparquet")

    with get_dask_client(scheduler):
        try:
            run_trajectory_computation(
                input_file,
                output_file,
                vessel_id_col=vessel_id_col,
                time_col=time_col,
                x_col=x_col,
                y_col=y_col,
                shuffle_backend=shuffle_backend,
                n_partitions=n_partitions,
                input_crs=input_crs,
                gap_threshold_hours=gap_threshold_hours,
                partition_method=partition_method,
                hilbert_p=hilbert_p,
                epoch_time=epoch_time,
                exclude_moored=exclude_moored,
                status_col=status_col,
            )
        except TrajectoryInputError as exc:
            raise click.ClickException(str(exc)) from exc


@trajectory.command(name="to-linestring")
@click.argument(
    "input-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to output GeoParquet file. Defaults to input file name with -lines.geoparquet extension.",
)
@click.option(
    "--vessel-codes-json",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to JSON mapping file for vessel type classification.",
)
@click.option(
    "--vessel-id-col",
    type=str,
    default=None,
    help="Vessel identifier column name. Defaults to auto-detection (mmsi, track_id, mmsi_hash).",
)
@click.option(
    "--time-col",
    type=str,
    default=None,
    help="Timestamp column name. Defaults to auto-detection (base_date_time, timestamp, timestamp_recv).",
)
def to_linestring(input_file, output_file, vessel_codes_json, vessel_id_col, time_col):
    """
    Aggregate points to LineString/MultiLineString trajectories matching Marine Cadastre schema.
    """
    output_file = output_file or _default_output_path(input_file, "-lines.geoparquet")
    run_linestring_generation(input_file, output_file, vessel_codes_json, time_col=time_col, vessel_id_col=vessel_id_col)


@trajectory.command(name="to-segment")
@click.argument(
    "input-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to output segments GeoParquet file. Defaults to input file name with -segments.geoparquet extension.",
)
@click.option(
    "--epoch-time",
    is_flag=True,
    default=False,
    help="Represent segment start/end timestamps as epoch-relative times.",
)
@click.option(
    "--vessel-codes-json",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to JSON mapping file for vessel type classification.",
)
@click.option(
    "--sog-raw-units/--sog-knots",
    "sog_raw_units",
    default=False,
    help="Whether the source 'sog' column is still in raw AIS units (0.1-knot "
         "steps, 0-1022, 1023='not available' -- needs /10) or already "
         "rescaled to knots (0.0-102.2, the default). Confirm from the "
         "source data rather than guessing. A warning is logged if the "
         "chosen setting looks implausible given the data, but it is not "
         "auto-corrected.",
)
@click.option(
    "--metric-crs",
    type=str,
    default=None,
    help="Optional target metric CRS (e.g. EPSG:32615) to project the generated segments into.",
)
@click.option(
    "--max-segment-duration-s",
    type=float,
    default=1800.0,
    help="Maximum tracking gap in seconds to bridge with a segment (default: 1800.0s = 30 min). Longer gaps are dropped.",
)
@click.option(
    "--vessel-id-col",
    type=str,
    default=None,
    help="Vessel identifier column name. Defaults to auto-detection (mmsi, track_id, mmsi_hash).",
)
@click.option(
    "--time-col",
    type=str,
    default=None,
    help="Timestamp column name. Defaults to auto-detection (base_date_time, timestamp, timestamp_recv).",
)
def to_segment(input_file, output_file, epoch_time, vessel_codes_json, sog_raw_units, metric_crs, max_segment_duration_s, vessel_id_col, time_col):
    """
    Generate point-pair line segments from trajectorized point trajectories.
    """
    output_file = output_file or _default_output_path(input_file, "-segments.geoparquet")
    run_segment_generation(
        input_file, output_file, sog_raw_units, epoch_time, vessel_codes_json, metric_crs=metric_crs,
        max_segment_duration_s=max_segment_duration_s, time_col=time_col, vessel_id_col=vessel_id_col
    )
