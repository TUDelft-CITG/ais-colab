"""Tile rendering, preprocessing and passage analysis commands."""
from pathlib import Path

import click

from ais_colab.pipeline.analysis import run_passage_analysis
from ais_colab.pipeline.render.postprocessing import run_post_processing
from ais_colab.pipeline.render.preprocess import run_preprocessing
from ais_colab.pipeline.render.renderer import run_rendering
from ..common import _default_output_path

@click.command()
@click.option(
    "--config-file",
    type=click.Path(exists=True, path_type=Path),
    default=Path("config.toml"),
    help="Path to the configuration file.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=Path("rendered"),
    help="Base directory for output.",
)
@click.option(
    "--scheduler",
    type=str,
    default=None,
    help="Address of the Dask scheduler (e.g., tcp://127.0.0.1:8786). If None, starts a local cluster.",
)
@click.option(
    "--input-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to input Parquet file (overrides config.toml).",
)
@click.option(
    "--resume-dir",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to a run directory to resume.",
)
@click.option(
    "--bbox",
    nargs=4,
    type=float,
    default=None,
    help="Bounding box (minx miny maxx maxy) to override config.",
)
@click.option(
    "--zoom",
    type=int,
    default=None,
    help="Zoom level to override config.",
)
def render(config_file, output_dir, scheduler, input_file, resume_dir, bbox, zoom):
    """
    Render tiles from AIS data using Datashader.
    """
    run_rendering(config_file, output_dir, scheduler, input_file, resume_dir, bbox, zoom)

@click.command()
@click.option("--run-dir", type=click.Path(exists=True, path_type=Path), required=True, help="Path to the run directory.")
@click.option("--base-zoom", type=int, default=7, help="Base zoom level to render.")
@click.option("--scheduler", type=str, default=None, help="Address of the Dask scheduler (e.g., tcp://127.0.0.1:8786).")
@click.option("--clean-intermediate", is_flag=True, help="Delete intermediate NetCDF files (Zoom 0 to base-zoom-1) after processing.")
@click.option("--cogs", is_flag=True, help="Export Cloud Optimized GeoTIFFs for the base zoom level.")
@click.option("--config-file", type=click.Path(exists=True, path_type=Path), default=Path("config.toml"), help="Path to the configuration file.")
def postprocess(run_dir, base_zoom, scheduler, clean_intermediate, cogs, config_file):
    """
    Postprocess Zarr tiles to PNGs and COGs.
    """
    run_post_processing(run_dir, base_zoom, scheduler, clean_intermediate, cogs, config_file)

@click.command()
@click.argument(
    "input-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to output processed Parquet file. Defaults to input file name with -processed.geoparquet extension.",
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
    help="Address of the Dask scheduler (e.g., tcp://127.0.0.1:8786). If None, starts a local cluster.",
)
@click.option(
    "--spatial-index/--no-spatial-index",
    default=True,
    help="Calculate dask-geopandas spatial partitions. Only useful for "
         "country-scale datasets spanning many partitions/regions; skip it "
         "for small, single-region datasets to avoid needless overhead.",
)
def preprocess(input_file, output_file, partitions, scheduler, spatial_index):
    """
    Preprocess AIS data (GeoParquet/GPKG -> Reproject -> Spatial Partition).
    """
    output_file = output_file or _default_output_path(input_file, "-processed.parquet")
    run_preprocessing(input_file, output_file, partitions, scheduler, spatial_index)


@click.command()
@click.option(
    "--passage-file",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Path to the passage line GeoJSON file.",
)
@click.option(
    "--ais-dir",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Path to the AIS Parquet directory.",
)
@click.option(
    "--output-file",
    type=click.Path(path_type=Path),
    required=True,
    help="Path to output GeoJSON/GPKG file.",
)
@click.option(
    "--max-time-gap",
    type=float,
    default=7200.0,
    help="Maximum time gap between points to construct a segment (in seconds).",
)
@click.option(
    "--scheduler",
    type=str,
    default=None,
    help="Address of the Dask scheduler (e.g., tcp://127.0.0.1:8786). If None, starts a local cluster.",
)
def analyze_passage(passage_file, ais_dir, output_file, max_time_gap, scheduler):
    """
    Compute velocities along passage lines using AIS parquet files.
    """
    run_passage_analysis(passage_file, ais_dir, output_file, max_time_gap, scheduler)
