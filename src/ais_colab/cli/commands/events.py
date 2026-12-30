"""Vessel event detection commands."""
from pathlib import Path

import click

from ais_colab.pipeline.events import (
    run_encounter_detection,
    run_line_crossing_detection,
    run_polygon_entry_exit_detection,
)
from ais_colab.pipeline.lock_passages import run_lock_passages

from ..common import _default_output_path


@click.group(name="events")
def events():
    """Detect vessel events (line crossings, polygon entry/exit) from a segment table."""


@events.command(name="line-crossings")
@click.argument(
    "input-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--passage-file",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Path to a reference passage line GeoJSON/GPKG file.",
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to output GeoParquet/GPKG/GeoJSON file (format follows the extension). Defaults to input file name with -line-crossings.geoparquet extension.",
)
def line_crossings(input_file, passage_file, output_file):
    """
    Detect where AIS trajectory segments cross reference passage lines.
    """
    output_file = output_file or _default_output_path(input_file, "-line-crossings.geoparquet")
    run_line_crossing_detection(input_file, passage_file, output_file)


@events.command(name="polygon-entry-exit")
@click.argument(
    "input-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--polygons-file",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Path to a reference polygon GeoJSON/GPKG file.",
)
@click.option(
    "--polygon-id-col",
    type=str,
    default="name",
    help="Property in --polygons-file identifying each polygon.",
)
@click.option(
    "--merge-gap-minutes",
    type=float,
    default=None,
    help="Tie together consecutive entry/exit events for the same vessel and polygon when separated by a gap "
         "shorter than this many minutes (e.g. AIS flicker in a lock chamber). Off by default.",
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to output GeoParquet/GPKG/GeoJSON file (format follows the extension). Defaults to input file name with -polygon-events.geoparquet extension.",
)
def polygon_entry_exit(input_file, polygons_file, polygon_id_col, merge_gap_minutes, output_file):
    """
    Detect vessel entry into (and exit from) reference polygons.
    """
    output_file = output_file or _default_output_path(input_file, "-polygon-events.geoparquet")
    run_polygon_entry_exit_detection(input_file, polygons_file, output_file, polygon_id_col, merge_gap_minutes)


@events.command(name="lock-passages")
@click.argument("chamber-events-file", type=click.Path(exists=True, path_type=Path))
@click.option("--output-file", "-o", type=click.Path(path_type=Path), required=True, help="Output Parquet file.")
@click.option(
    "--arrivals-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Arrivals at the lock (MMSI, event_time) as Parquet; needed for the waiting times.",
)
@click.option("--chamber-col", default="name", show_default=True, help="Column naming the lock chamber.")
@click.option("--max-wait-s", type=float, default=12 * 3600, show_default=True, help="Ignore earlier arrivals.")
def lock_passages(chamber_events_file, output_file, arrivals_file, chamber_col, max_wait_s):
    """
    Lockages and lock passage times, from the polygon-entry-exit events of lock chambers.
    """
    run_lock_passages(
        chamber_events_file, output_file, arrivals_file=arrivals_file, chamber_col=chamber_col, max_wait_s=max_wait_s
    )


@events.command(name="encounters")
@click.argument(
    "input-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--max-distance",
    type=float,
    default=100.0,
    help="Maximum distance in meters between vessels at closest approach (default: 100m).",
)
@click.option(
    "--time-bin-minutes",
    type=float,
    default=60.0,
    help="Width of temporal index partitioning window in minutes (default: 60 min).",
)
@click.option(
    "--merge-gap-minutes",
    type=float,
    default=10.0,
    help="Merge consecutive proximity alerts between the same vessel pair separated by less than this many minutes (default: 10 min). Set to 0 to disable.",
)
@click.option(
    "--fairway-markers",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to river mile markers GeoPackage/GeoJSON/shapefile for fairway-aligned coordinate modeling and bend-invariant encounter detection.",
)
@click.option(
    "--river-name",
    type=str,
    default="MISSISSIPPI-LO",
    help="River name filter when loading from multi-river mile markers dataset (default: 'MISSISSIPPI-LO').",
)
@click.option(
    "--event-file",
    "--events-file",
    "--timeseries-file",
    "event_file",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional path to output dynamic encounter connecting line events time series (.geoparquet, .gpkg, or .geojson).",
)
@click.option(
    "--timeseries-step",
    type=float,
    default=30.0,
    help="Temporal sampling interval in seconds for encounter time series (default: 30s).",
)
@click.option(
    "--exclude-stationary",
    type=click.Choice(["both", "any", "none"], case_sensitive=False),
    default="both",
    help="Exclusion mode for stationary vessels: 'both' (default) drops pairs where both vessels are stationary (keeps stationary target vessels that moving ships can encounter); 'any' drops pairs where either vessel is stationary (moving-vs-moving only); 'none' keeps all pairs.",
)
@click.option(
    "--stationary-file",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional path to export stationary/anchored vessels to a separate GeoParquet table.",
)
@click.option(
    "--min-speed",
    type=float,
    default=0.5,
    help="Speed threshold in m/s below which a vessel is considered stationary (default: 0.5 m/s).",
)
@click.option(
    "--metric-crs",
    type=str,
    default=None,
    help="Projected metric coordinate reference system for CPA distance calculations (e.g. 'EPSG:32615'). Defaults to fairway metric CRS or auto-detected UTM zone.",
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to output GeoParquet file. Defaults to input file name with -encounters.geoparquet extension.",
)
@click.option(
    "--scheduler",
    type=str,
    default=None,
    help="Address of the Dask scheduler (e.g. 'tcp://host:8786').",
)
@click.option(
    "--start-time",
    type=str,
    default=None,
    help="Optional start timestamp (UTC, e.g. '2026-03-31 00:00:00') to filter input segments.",
)
@click.option(
    "--end-time",
    type=str,
    default=None,
    help="Optional end timestamp (UTC, e.g. '2026-03-31 03:00:00') to filter input segments.",
)
@click.option(
    "--max-segment-duration-s",
    type=float,
    default=1800.0,
    help="Maximum segment duration in seconds to consider for encounters (default: 1800.0s = 30 min). Longer gaps are ignored.",
)
def encounters(input_file, max_distance, time_bin_minutes, merge_gap_minutes, fairway_markers, river_name, event_file, timeseries_step, exclude_stationary, stationary_file, min_speed, metric_crs, output_file, scheduler, start_time, end_time, max_segment_duration_s):
    """
    Detect vessel encounters (crossings, overtakings, head-on meetings) from a segment table.
    """
    output_file = output_file or _default_output_path(input_file, "-encounters.geoparquet")
    gap = merge_gap_minutes if merge_gap_minutes > 0 else None
    run_encounter_detection(
        input_file,
        output_file,
        max_distance_m=max_distance,
        time_bin_minutes=time_bin_minutes,
        merge_gap_minutes=gap,
        exclude_stationary=exclude_stationary.lower(),
        min_moving_speed=min_speed,
        fairway_axis=fairway_markers,
        river_name=river_name,
        timeseries_file=event_file,
        timeseries_step_seconds=timeseries_step,
        stationary_file=stationary_file,
        metric_crs=metric_crs,
        scheduler=scheduler,
        start_time=start_time,
        end_time=end_time,
        max_segment_duration_s=max_segment_duration_s,
    )
