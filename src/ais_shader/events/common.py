import logging
from pathlib import Path
import geopandas as gpd
import pandas as pd
import shapely
from shapely.geometry import Point
import numpy as np

logger = logging.getLogger(__name__)

SEGMENT_VESSEL_COLS = [
    'MMSI', 'trip_id', 'VesselType', 'VesselGroup', 'Length', 'Width', 'Draft', 'sog', 'speed_mps'
]


def _require_columns(gdf: gpd.GeoDataFrame, columns: list, label: str) -> None:
    missing = [c for c in columns if c not in gdf.columns]
    if missing:
        raise KeyError(f"{label} is missing required column(s) {missing}. Available: {list(gdf.columns)}")


def _to_crs_3857(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf if gdf.crs.to_epsg() == 3857 else gdf.to_crs("EPSG:3857")


def _segment_start_end_coords(geoms: np.ndarray) -> tuple:
    """Start/end coordinate arrays for an array of 2-point LineStrings, vectorized."""
    coords = shapely.get_coordinates(geoms)
    return coords[0::2], coords[1::2]


def _crossing_point_and_fraction(seg_geom, ref_geom) -> tuple:
    """Where a 2-point segment crosses a reference line/boundary, as (Point, fraction along segment).

    Mirrors process_partition's intersection handling (analysis.py, lines
    124-134): a straight 2-point segment against a straight reference line
    normally intersects at a single Point, but defensively falls back to the
    centroid for the rare non-Point result (e.g. the segment grazing a
    polygon corner). Callers only invoke this on segments already known to
    intersect ref_geom (via an `intersects` sjoin), so an empty intersection
    here indicates a bug rather than a real geometric case.
    """
    isect = seg_geom.intersection(ref_geom)
    if isect.is_empty:
        raise ValueError(f"Segment {seg_geom.wkt} does not intersect reference geometry {ref_geom.wkt}")
    point = isect if isinstance(isect, Point) else isect.centroid
    f_seg = seg_geom.project(point, normalized=True)
    return point, f_seg


def _interpolate_time(start_time, duration_s: float, f_seg: float) -> pd.Timestamp:
    return start_time + pd.to_timedelta(f_seg * duration_s, unit='s')



def _read_vector_file(path: Path) -> gpd.GeoDataFrame:
    """Read a reference vector file, dispatching to gpd.read_parquet for (Geo)Parquet and gpd.read_file otherwise."""
    if path.suffix.lower() in {".parquet", ".geoparquet"}:
        return gpd.read_parquet(path)
    return gpd.read_file(path)


