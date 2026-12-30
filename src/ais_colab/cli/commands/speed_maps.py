"""Speed map commands."""
from pathlib import Path

import click

from ais_colab.pipeline.speed_profiles import run_cross_section_speed_profiles


@click.group(name="speed-maps")
def speed_maps():
    """Aggregate vessel events into speed maps."""
    pass


@speed_maps.command(name="cross-section")
@click.argument("events-file", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--passage-file",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="The passage lines the events were detected with.",
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    required=True,
    help="Output GeoPackage or GeoParquet file.",
)
@click.option("--bin-width-m", type=float, default=10.0, show_default=True, help="Bin width along the passage line.")
@click.option(
    "--stops-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Vessel stops (MMSI, start_time, end_time); passages during a stop are left out.",
)
def cross_section(events_file, passage_file, output_file, bin_width_m, stops_file):
    """
    Speed profiles across passage lines, from line-crossing events.
    """
    run_cross_section_speed_profiles(events_file, passage_file, output_file, bin_width_m=bin_width_m, stops_file=stops_file)
