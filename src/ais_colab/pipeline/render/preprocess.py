"""Spatial partitioning of data before rendering."""
import logging
from pathlib import Path
import dask_geopandas
from ais_colab.dask_utils import get_dask_client
from ais_colab.data_loader import detect_hive_partitioning

logger = logging.getLogger(__name__)


def run_preprocessing(input_file: Path, output_file: Path, partitions: int, scheduler: str, spatial_index: bool = True):
    """
    Preprocess AIS data: GeoParquet/GPKG -> Reproject -> Spatial Partition -> Save.
    """
    with get_dask_client(scheduler):
        logger.info(f"Reading {input_file}...")
    
        if input_file.suffix == ".gpkg":
            logger.info("Detected GPKG format. Reading with dask_geopandas...")
            ddf_geo = dask_geopandas.read_file(input_file, npartitions=partitions if partitions else 4)
        else:
            logger.info("Reading as GeoParquet...")
            read_kwargs = {"categories": []}
            partitioning = detect_hive_partitioning(Path(input_file))
            if partitioning is not None:
                read_kwargs["dataset"] = {"partitioning": partitioning}
            ddf_geo = dask_geopandas.read_parquet(input_file, gather_spatial_partitions=False, **read_kwargs)
            if partitions:
                ddf_geo = ddf_geo.partitions[:partitions]
        
            # Drop Shape_bbox if present
            if "Shape_bbox" in ddf_geo.columns:
                ddf_geo = ddf_geo.drop(columns=["Shape_bbox"])

            # Rename Shape to geometry if present
            if "Shape" in ddf_geo.columns:
                ddf_geo = ddf_geo.rename(columns={"Shape": "geometry"})
                ddf_geo = ddf_geo.set_geometry("geometry")

        # Reproject
        logger.info("Reprojecting to EPSG:3857...")
        ddf_geo = ddf_geo.to_crs("EPSG:3857")

        if spatial_index:
            # Persist to ensure data is available for spatial partitioning calculation
            ddf_geo = ddf_geo.persist()

            # Calculate Spatial Partitions
            logger.info("Calculating spatial partitions...")
            ddf_geo.calculate_spatial_partitions()

            if ddf_geo.spatial_partitions is None:
                 logger.warning("Spatial partitions not set after call!")
        else:
            logger.info("Skipping spatial partition calculation (--no-spatial-index).")

        # Save
        logger.info(f"Saving to {output_file}...")
        ddf_geo.to_parquet(output_file)
        logger.info("Done!")
