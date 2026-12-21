import logging
from pathlib import Path
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import MultiPoint

from .common import (
    SEGMENT_VESSEL_COLS,
    _require_columns,
    _to_crs_3857,
    _segment_start_end_coords,
    _crossing_point_and_fraction,
    _interpolate_time,
    _read_vector_file,
)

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
        return gpd.GeoDataFrame({c: [] for c in empty_cols}, geometry=[], crs="EPSG:4326")

    segments_3857 = _to_crs_3857(segments_gdf)
    # Keep only the columns we need from the reference file: passage-line
    # datasets (e.g. EuRIS PassageLine exports) carry their own rich
    # property set, which can collide with segment column names (e.g. both
    # have a "Length" -- the passage line's own physical length vs. the
    # vessel's) and get silently suffixed by gpd.sjoin instead of erroring.
    passage_lines_3857 = _to_crs_3857(passage_lines_gdf)[['PassageId', 'geometry']].reset_index(drop=True)

    # Precompute each passage line's own direction vector (line's own
    # start->end), used below to classify crossing direction.
    coords_list = [g.coords for g in passage_lines_3857.geometry]
    passage_lines_3857['L_x'] = np.array([c[-1][0] - c[0][0] for c in coords_list])
    passage_lines_3857['L_y'] = np.array([c[-1][1] - c[0][1] for c in coords_list])

    joined = gpd.sjoin(segments_3857, passage_lines_3857, predicate='intersects', how='inner')
    if joined.empty:
        return gpd.GeoDataFrame({c: [] for c in empty_cols}, geometry=[], crs="EPSG:4326")

    seg_geoms = joined.geometry.values
    pass_geoms = passage_lines_3857.geometry.loc[joined['index_right']].values

    points_3857, f_segs, loc_fractions = [], [], []
    for seg_geom, pass_geom in zip(seg_geoms, pass_geoms):
        point, f_seg = _crossing_point_and_fraction(seg_geom, pass_geom)
        points_3857.append(point)
        f_segs.append(f_seg)
        loc_fractions.append(float(pass_geom.project(point, normalized=True)))
    f_seg_arr = np.array(f_segs, dtype=float)
    loc_fraction_arr = np.array(loc_fractions, dtype=float)

    # Classify crossing direction via the sign of the cross product between
    # the segment's own vector (S) and each passage line's start->end vector
    # (L): rotating L by -90 degrees gives its right-hand normal, and the dot
    # of S with that normal is >=0 when the segment crosses left-to-right of
    # L's direction ('down'), negative when right-to-left ('up'). This is the
    # same normal-vector convention process_partition uses in analysis.py.
    starts, ends = _segment_start_end_coords(seg_geoms)
    S_x, S_y = ends[:, 0] - starts[:, 0], ends[:, 1] - starts[:, 1]
    L_x_val = passage_lines_3857['L_x'].loc[joined['index_right']].values
    L_y_val = passage_lines_3857['L_y'].loc[joined['index_right']].values
    dot_product = S_x * (-L_y_val) + S_y * L_x_val
    direction = np.where(dot_product >= 0, 'down', 'up')

    segment_start_time = pd.to_datetime(joined['segment_start_time'].values)
    segment_duration_s = joined['segment_duration_s'].values
    event_time = _interpolate_time(segment_start_time, segment_duration_s, f_seg_arr)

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
    """CLI/script entry point: detect_line_crossings, reading/writing GeoParquet/GeoJSON files."""
    logger.info(f"Loading segments from {segments_file}...")
    segments_gdf = gpd.read_parquet(segments_file)

    logger.info(f"Loading passage lines from {passage_file}...")
    passage_lines_gdf = _read_vector_file(passage_file)
    if passage_lines_gdf.crs is None:
        passage_lines_gdf = passage_lines_gdf.set_crs("EPSG:4326")

    logger.info("Detecting line crossings...")
    events_gdf = detect_line_crossings(segments_gdf, passage_lines_gdf)
    logger.info(f"Found {len(events_gdf):,} crossing events.")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving events to {output_file}...")
    events_gdf.to_parquet(output_file)


