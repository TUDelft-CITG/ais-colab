import logging
from pathlib import Path
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import MultiPoint

from ais_colab.pipeline.crossings import (
    add_line_direction_vectors,
    classify_crossing_direction,
    crossing_points_and_fractions,
    fraction_along,
    interpolate_event_time,
    segment_vectors,
)
from ais_colab.vector_io import assume_lonlat, empty_geodataframe, read_vector, to_metric_crs, write_vector
from .common import SEGMENT_VESSEL_COLS, _require_columns

logger = logging.getLogger(__name__)

def detect_line_crossings(segments_gdf: gpd.GeoDataFrame, passage_lines_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Detect where AIS trajectory segments cross reference passage lines.

    One output row per crossing: vessel identity/dimensions (from the
    segment), the passage line crossed (PassageId), direction ('up'/'down',
    via the same normal-vector convention as process_partition/
    run_passage_analysis in analysis.py), the interpolated crossing time
    (segment_start_time + fraction-along-segment * segment_duration_s --
    process_partition never computes this, only an interpolated speed), and
    the exact intersection point as a 1-point MultiPoint (EPSG:4326), for
    schema parity with detect_polygon_entry_exit's 1-2 point events.
    """
    _require_columns(segments_gdf, SEGMENT_VESSEL_COLS + ['segment_start_time', 'segment_duration_s'], "segments_gdf")
    _require_columns(passage_lines_gdf, ['PassageId'], "passage_lines_gdf")

    empty_cols = SEGMENT_VESSEL_COLS + ['PassageId', 'direction', 'loc_fraction', 'event_time']
    if segments_gdf.empty:
        return empty_geodataframe(empty_cols)

    segments_3857 = to_metric_crs(segments_gdf)
    # Keep only the columns we need from the reference file: passage-line
    # datasets (e.g. EuRIS PassageLine exports) carry their own rich
    # property set, which can collide with segment column names (e.g. both
    # have a "Length" -- the passage line's own physical length vs. the
    # vessel's) and get silently suffixed by gpd.sjoin instead of erroring.
    passage_lines_3857 = to_metric_crs(passage_lines_gdf)[['PassageId', 'geometry']].reset_index(drop=True)

    # Precompute each passage line's own direction vector (line's own
    # start->end), used below to classify crossing direction.
    add_line_direction_vectors(passage_lines_3857)

    joined = gpd.sjoin(segments_3857, passage_lines_3857, predicate='intersects', how='inner')
    if joined.empty:
        return empty_geodataframe(empty_cols)

    seg_geoms = joined.geometry.values
    pass_geoms = passage_lines_3857.geometry.loc[joined['index_right']].values

    points_3857, f_seg_arr = crossing_points_and_fractions(seg_geoms, pass_geoms)
    loc_fraction_arr = np.array(
        [fraction_along(line, point) for line, point in zip(pass_geoms, points_3857)], dtype=float
    )

    S_x, S_y = segment_vectors(seg_geoms)
    direction = classify_crossing_direction(
        S_x=S_x,
        S_y=S_y,
        L_x=passage_lines_3857['L_x'].loc[joined['index_right']].values,
        L_y=passage_lines_3857['L_y'].loc[joined['index_right']].values,
    )

    segment_start_time = pd.to_datetime(joined['segment_start_time'].values)
    segment_duration_s = joined['segment_duration_s'].values
    event_time = interpolate_event_time(segment_start_time, segment_duration_s, f_seg_arr)

    points_4326 = gpd.GeoSeries(points_3857, crs="EPSG:3857").to_crs("EPSG:4326")
    geometry = [MultiPoint([pt]) for pt in points_4326]

    data = {col: joined[col].values for col in SEGMENT_VESSEL_COLS}
    data['PassageId'] = joined['PassageId'].values
    data['direction'] = direction
    data['loc_fraction'] = loc_fraction_arr
    data['event_time'] = event_time
    events_gdf = gpd.GeoDataFrame(data, geometry=geometry, crs="EPSG:4326")
    events_gdf = events_gdf.reset_index(drop=True)
    return events_gdf


def run_line_crossing_detection(segments_file: Path, passage_file: Path, output_file: Path) -> None:
    """CLI/script entry point: detect_line_crossings, reference and output format follow the file extension."""
    logger.info(f"Loading segments from {segments_file}...")
    segments_gdf = gpd.read_parquet(segments_file)

    logger.info(f"Loading passage lines from {passage_file}...")
    passage_lines_gdf = assume_lonlat(read_vector(passage_file), f"Passage lines at {passage_file}")

    logger.info("Detecting line crossings...")
    events_gdf = detect_line_crossings(segments_gdf, passage_lines_gdf)
    logger.info(f"Found {len(events_gdf):,} crossing events.")

    logger.info(f"Saving events to {output_file}...")
    write_vector(events_gdf, output_file)
