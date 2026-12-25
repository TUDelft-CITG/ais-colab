"""Commands that convert raw AIS data to GeoParquet."""
from pathlib import Path

import click

from ais_colab.pipeline.convert import run_csv_conversion, run_ndjson_conversion, run_wkb_conversion
from ..common import _default_output_path

@click.group(name="convert")
def convert():
    """
    Consolidated commands for converting different raw data formats to standard flat GeoParquet.
    """
    pass


@convert.command(name="wkb")
@click.argument(
    "input-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to output GeoParquet file. Defaults to input file name with .geoparquet extension.",
)
@click.option(
    "--partitions",
    type=int,
    default=None,
    help="Number of partitions to process (for testing).",
)
@click.option(
    "--scheduler",
    type=str,
    default=None,
    help="Address of the Dask scheduler. If None, starts a local cluster.",
)
def convert_wkb(input_file, output_file, partitions, scheduler):
    """
    Convert a WKB-based Parquet file (e.g. from marinecadastre.gov) to a standard GeoParquet file.
    """
    output_file = output_file or _default_output_path(input_file, ".geoparquet")
    run_wkb_conversion(input_file, output_file, partitions, scheduler)


@convert.command(name="ndjson")
@click.argument(
    "input-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to output GeoParquet file. Defaults to input file name with .geoparquet extension.",
)
@click.option(
    "--scheduler",
    type=str,
    default=None,
    help="Address of the Dask scheduler. If None, starts a local cluster.",
)
def convert_ndjson(input_file, output_file, scheduler):
    """
    Convert an NDJSON file (e.g. from Rijkswaterstaat) to a standard flat GeoParquet file using Dask Bag.
    """
    output_file = output_file or _default_output_path(input_file, ".geoparquet")
    run_ndjson_conversion(input_file, output_file, scheduler)


@convert.command(name="csv")
@click.argument(
    "input-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to output GeoParquet file. Defaults to input file name with .geoparquet extension.",
)
@click.option(
    "--scheduler",
    type=str,
    default=None,
    help="Address of the Dask scheduler. If None, starts a local cluster.",
)
@click.option(
    "--bbox",
    type=str,
    default=None,
    help="Spatial bounding box filter as 'min_lon,min_lat,max_lon,max_lat' (e.g. '-91.5,29.0,-89.0,31.0').",
)
@click.option(
    "--start-time",
    type=str,
    default=None,
    help="Optional start timestamp (UTC, e.g. '2026-03-31 00:00:00') to filter AIS points.",
)
@click.option(
    "--end-time",
    type=str,
    default=None,
    help="Optional end timestamp (UTC, e.g. '2026-03-31 03:00:00') to filter AIS points.",
)
def convert_csv(input_file, output_file, scheduler, bbox, start_time, end_time):
    """
    Convert a CSV (or zipped CSV) file (e.g. from aisdata.ais.dk or NOAA) to a standard flat GeoParquet file.
    """
    output_file = output_file or _default_output_path(input_file, ".geoparquet")
    run_csv_conversion(input_file, output_file, scheduler, bbox=bbox, start_time=start_time, end_time=end_time)
