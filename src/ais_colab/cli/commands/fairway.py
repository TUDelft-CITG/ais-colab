"""Fairway centerline commands."""
import logging
from pathlib import Path

import click

from ...vector_io import write_vector

logger = logging.getLogger(__name__)


@click.group(name="fairway")
def fairway():
    """Inland fairway centerline extraction and preprocessing."""
    pass


@fairway.command(name="build-us-centerline")
@click.argument(
    "markers-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    required=True,
    help="Path to output continuous fairway centerline GeoParquet or GeoPackage.",
)
@click.option(
    "--river-name",
    default="MISSISSIPPI-LO",
    help="Name of the river to extract from USACE mile markers (default: MISSISSIPPI-LO).",
)
@click.option(
    "--metric-crs",
    default="EPSG:32615",
    help="Target metric projected CRS (default: EPSG:32615 for Mississippi UTM 15N).",
)
@click.option(
    "--clip-bbox",
    type=str,
    default=None,
    help="Optional bounding box 'minx,miny,maxx,maxy' in EPSG:4326 to clip the centerline.",
)
@click.option(
    "--spline-sample-interval",
    type=float,
    default=50.0,
    help="Sample interval in meters along the fitted spline (default: 50.0m).",
)
@click.option(
    "--spline-smoothing",
    type=float,
    default=5000.0,
    help="Spline smoothing parameter (default: 5000.0).",
)
def build_us_centerline(
    markers_file, output_file, river_name, metric_crs, clip_bbox, spline_sample_interval, spline_smoothing
):
    """
    Fit a continuous, metric B-spline fairway centerline from USACE River Mile Markers and save to disk.
    """
    from .usace import build_usace_fairway
    logger.info(f"Loading USACE mile markers from {markers_file} (river={river_name})...")
    axis = build_usace_fairway(
        markers_file,
        river_name=river_name,
        metric_crs=metric_crs,
        spline_sample_interval_m=spline_sample_interval,
        spline_smoothing=spline_smoothing,
    )
    bbox = None
    if clip_bbox:
        coords = [float(x.strip()) for x in clip_bbox.split(",")]
        if len(coords) != 4:
            raise ValueError(f"clip-bbox must have 4 comma-separated values, got {clip_bbox}")
        bbox = tuple(coords)

    gdf = axis.to_geodataframe(crs=metric_crs, clip_bbox=bbox)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving continuous metric fairway centerline ({axis.fairway_name}, length={gdf['length_km'].iloc[0]} km) to {output_file}...")
    write_vector(gdf, output_file)
    logger.info("Fairway centerline preprocessing complete.")


# Backwards compatibility alias
fairway.add_command(build_us_centerline, name="build-centerline")


@fairway.command(name="build-rws-centerline")
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    required=True,
    help="Output metric fairway centerline file (.gpkg, .geoparquet, or .geojson).",
)
@click.option(
    "--fairway-id",
    type=int,
    default=None,
    help="RWS Fairway ID (e.g. 15384 for Amsterdam-Rijnkanaal, 27861 for Lek, 33192 for Waal).",
)
@click.option(
    "--river-name",
    type=str,
    default=None,
    help="Fairway name to query (e.g. 'Amsterdam-Rijnkanaal', 'Lek', 'Waal').",
)
@click.option(
    "--bbox",
    type=str,
    default=None,
    help="Optional bounding box 'minx,miny,maxx,maxy' in EPSG:4326.",
)
@click.option(
    "--metric-crs",
    default="EPSG:28992",
    help="Target metric CRS (default: EPSG:28992 for Amersfoort / RD New).",
)
@click.option(
    "--input-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional local GeoPackage/GeoJSON file of pre-downloaded RWS fairway sections.",
)
def build_rws_centerline(output_file, fairway_id, river_name, bbox, metric_crs, input_file):
    """
    Fetch Dutch fairway sections from Rijkswaterstaat FIS MapServer 58 and construct a metric FairwayAxis.
    """
    from .rws import build_rws_fairway
    bbox_tuple = None
    if bbox:
        coords = [float(x.strip()) for x in bbox.split(",")]
        if len(coords) != 4:
            raise ValueError(f"bbox must have 4 comma-separated values, got {bbox}")
        bbox_tuple = tuple(coords)

    axis = build_rws_fairway(
        data=input_file,
        fairway_id=fairway_id,
        river_name=river_name,
        bbox=bbox_tuple,
        metric_crs=metric_crs,
    )
    gdf = axis.to_geodataframe(crs=metric_crs)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving continuous metric fairway centerline ({axis.fairway_name}, length={gdf['length_km'].iloc[0]} km) to {output_file}...")
    write_vector(gdf, output_file)
    logger.info("RWS Fairway centerline processing complete.")
