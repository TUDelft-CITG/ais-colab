import logging
from pathlib import Path
from typing import Optional
import geopandas as gpd
import pandas as pd
import numpy as np
import shapely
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

def detect_polygon_entry_exit(
    segments_gdf: gpd.GeoDataFrame,
    polygons_gdf: gpd.GeoDataFrame,
    polygon_id_col: str = "name",
    merge_gap_minutes: float = None,
) -> gpd.GeoDataFrame:
    """
    Detect vessel entry into (and potential exit from) polygon "event polygons".

    A vessel may spend many consecutive segments inside a polygon; entry is the
    outside->inside transition of a single segment's endpoints, exit is the
    next inside->outside transition for the same trip_id within the same
    polygon. Segments that don't touch a polygon at all can't be part of a
    transition and are filtered out up front via `gpd.sjoin` (backed by each
    GeoDataFrame's spatial index), so only segments whose 2-point line
    intersects, enters, or exits a polygon are considered -- this also means we
    never need the full point-by-point trajectory, just the segments that
    already touch the polygon.

    One output row per entry: geometry is a MultiPoint with the entry point
    alone if no matching exit was found before the trip's segments ran out
    (e.g. the AIS window ends while the vessel is still inside), or the
    entry and exit points together (2 points) otherwise. A trip may produce
    several separate events per polygon if it enters and exits more than once.

    merge_gap_minutes : float, optional
        AIS reception inside enclosed spaces like lock chambers is often
        noisy: a vessel sitting still can flicker in and out of the polygon
        boundary many times in a few minutes as fixes jitter, producing a
        burst of short, spurious entry/exit pairs for what is really a
        single visit. If set, consecutive events for the same (MMSI,
        polygon) are merged whenever the gap between one event's exit_time
        and the next event's entry_time is within this many minutes -- the
        merged event keeps the first entry_time, the last exit_time, the
        entry point of the first visit, and the exit point of the last visit.
    """
    _require_columns(
        segments_gdf, SEGMENT_VESSEL_COLS + ['segment_start_time', 'segment_duration_s'], "segments_gdf"
    )
    _require_columns(polygons_gdf, [polygon_id_col], "polygons_gdf")

    empty_cols = SEGMENT_VESSEL_COLS + [polygon_id_col, 'entry_time', 'exit_time']
    if segments_gdf.empty:
        return gpd.GeoDataFrame({c: [] for c in empty_cols}, geometry=[], crs="EPSG:4326")

    segments_3857 = _to_crs_3857(segments_gdf)
    # As in detect_line_crossings: keep only the id + geometry columns from
    # the reference file to avoid gpd.sjoin silently suffixing any column
    # name shared with the segment table.
    polygons_3857 = _to_crs_3857(polygons_gdf)[[polygon_id_col, 'geometry']].reset_index(drop=True)
    boundaries = polygons_3857.geometry.boundary

    joined = gpd.sjoin(segments_3857, polygons_3857, predicate='intersects', how='inner')
    if joined.empty:
        return gpd.GeoDataFrame({c: [] for c in empty_cols}, geometry=[], crs="EPSG:4326")

    seg_geoms = joined.geometry.values
    polygon_geoms = polygons_3857.geometry.loc[joined['index_right']].values
    starts, ends = _segment_start_end_coords(seg_geoms)

    start_inside = shapely.covers(polygon_geoms, shapely.points(starts))
    end_inside = shapely.covers(polygon_geoms, shapely.points(ends))

    joined = joined.assign(
        _start_inside=start_inside,
        _end_inside=end_inside,
        _polygon_key=polygons_3857[polygon_id_col].loc[joined['index_right']].values,
    )
    # Only segments whose endpoints actually straddle the boundary are
    # transitions; fully-inside segments (mid-dwell) carry no new event.
    transitions = joined[joined['_start_inside'] != joined['_end_inside']].copy()
    if transitions.empty:
        return gpd.GeoDataFrame({c: [] for c in empty_cols}, geometry=[], crs="EPSG:4326")

    boundary_geoms = boundaries.loc[transitions['index_right']].values
    trans_seg_geoms = transitions.geometry.values
    points_3857, f_segs = [], []
    for seg_geom, boundary_geom in zip(trans_seg_geoms, boundary_geoms):
        point, f_seg = _crossing_point_and_fraction(seg_geom, boundary_geom)
        points_3857.append(point)
        f_segs.append(f_seg)
    transitions['_point_3857'] = points_3857
    transitions_start_time = pd.to_datetime(transitions['segment_start_time'].values)
    transitions_duration_s = transitions['segment_duration_s'].values
    f_seg_arr = np.array(f_segs, dtype=float)
    transitions['_event_time'] = _interpolate_time(transitions_start_time, transitions_duration_s, f_seg_arr)
    transitions['_is_entry'] = ~transitions['_start_inside'] & transitions['_end_inside']
    transitions = transitions.sort_values(['_polygon_key', 'trip_id', 'segment_start_time'])

    events = _pair_polygon_transitions(transitions)
    if not events:
        return gpd.GeoDataFrame({c: [] for c in empty_cols}, geometry=[], crs="EPSG:4326")

    data, geometry = _build_polygon_event_table(events, polygon_id_col)
    events_gdf = gpd.GeoDataFrame(data, geometry=geometry, crs="EPSG:4326")
    events_gdf = events_gdf.reset_index(drop=True)

    if merge_gap_minutes is not None:
        events_gdf = _merge_close_polygon_events(events_gdf, polygon_id_col, merge_gap_minutes)

    return events_gdf


def _pair_polygon_transitions(transitions: pd.DataFrame) -> list:
    """Pair each entry transition with the next matching exit for the same (polygon, trip).

    transitions must be sorted by (_polygon_key, trip_id, segment_start_time)
    and carry the _is_entry/_point_3857/_event_time columns computed above.
    """
    events = []
    open_entry = None
    for _, row in transitions.iterrows():
        key = (row['_polygon_key'], row['trip_id'])
        if open_entry is not None and open_entry['key'] != key:
            events.append(_finish_polygon_event(open_entry, exit_row=None))
            open_entry = None

        if row['_is_entry']:
            if open_entry is not None:
                # A second entry before an exit was seen for the same
                # trip/polygon (e.g. a concave polygon boundary graze) -- flush the
                # unmatched entry as entry-only before starting the new one.
                events.append(_finish_polygon_event(open_entry, exit_row=None))
            open_entry = {'key': key, 'row': row}
        else:
            if open_entry is not None and open_entry['key'] == key:
                events.append(_finish_polygon_event(open_entry, exit_row=row))
                open_entry = None
            else:
                # An exit with no open entry means the trip started already
                # inside the polygon (no earlier segment to detect entry from) --
                # nothing to pair it with, so it's dropped.
                pass

    if open_entry is not None:
        events.append(_finish_polygon_event(open_entry, exit_row=None))

    return events


def _finish_polygon_event(open_entry: dict, exit_row) -> tuple:
    entry_row = open_entry['row']
    points_3857 = [entry_row['_point_3857']]
    if exit_row is not None:
        points_3857.append(exit_row['_point_3857'])
    return entry_row, exit_row, points_3857


def _build_polygon_event_table(events: list, polygon_id_col: str) -> tuple:
    """Flatten (entry_row, exit_row, points_3857) events into GeoDataFrame data + geometry columns."""
    data = {col: [] for col in SEGMENT_VESSEL_COLS}
    data[polygon_id_col] = []
    data['entry_time'] = []
    data['exit_time'] = []
    geometry = []
    for entry_row, exit_row, points_3857_pair in events:
        for col in SEGMENT_VESSEL_COLS:
            data[col].append(entry_row[col])
        data[polygon_id_col].append(entry_row['_polygon_key'])
        data['entry_time'].append(entry_row['_event_time'])
        data['exit_time'].append(exit_row['_event_time'] if exit_row is not None else pd.NaT)
        points_4326 = gpd.GeoSeries(points_3857_pair, crs="EPSG:3857").to_crs("EPSG:4326")
        geometry.append(MultiPoint(list(points_4326)))
    return data, geometry


def _merge_close_polygon_events(
    events_gdf: gpd.GeoDataFrame, polygon_id_col: str, merge_gap_minutes: float
) -> gpd.GeoDataFrame:
    """Tie together consecutive same-vessel/same-polygon events separated by a short gap.

    Repeated brief entry/exit flicker (e.g. AIS jitter in a lock chamber
    while a vessel is actually sitting still) shows up as a run of
    short-lived events for the same (MMSI, polygon) in quick succession.
    Events are merged in chronological order whenever the previous event has
    a known exit_time and the next event's entry_time follows within
    merge_gap_minutes; an event left open (exit_time is NaT, e.g. the AIS
    window ended while still inside) can't be compared to what follows, so it
    always closes out the current merge run.
    """
    if events_gdf.empty:
        return events_gdf

    def _finalize(rec: dict) -> dict:
        points = [rec.pop('_first_point')]
        last_point = rec.pop('_last_point')
        if pd.notna(rec['exit_time']):
            points.append(last_point)
        rec['geometry'] = MultiPoint(points)
        return rec

    gap = pd.Timedelta(minutes=merge_gap_minutes)
    sortable = events_gdf.sort_values(['MMSI', polygon_id_col, 'entry_time'])

    merged_records = []
    current = None
    for _, row in sortable.iterrows():
        if (
            current is not None
            and row['MMSI'] == current['MMSI']
            and row[polygon_id_col] == current[polygon_id_col]
            and pd.notna(current['exit_time'])
            and (row['entry_time'] - current['exit_time']) <= gap
        ):
            current['exit_time'] = row['exit_time']
            current['_last_point'] = list(row['geometry'].geoms)[-1]
        else:
            if current is not None:
                merged_records.append(_finalize(current))
            current = row.to_dict()
            row_points = list(row['geometry'].geoms)
            current['_first_point'] = row_points[0]
            current['_last_point'] = row_points[-1]
    if current is not None:
        merged_records.append(_finalize(current))

    merged_gdf = gpd.GeoDataFrame(merged_records, columns=events_gdf.columns, crs=events_gdf.crs)
    return merged_gdf.reset_index(drop=True)



def run_polygon_entry_exit_detection(
    segments_file: Path,
    polygons_file: Path,
    output_file: Path,
    polygon_id_col: str = "name",
    merge_gap_minutes: float = None,
) -> None:
    """CLI/script entry point: detect_polygon_entry_exit, reading/writing GeoParquet/GeoJSON files."""
    logger.info(f"Loading segments from {segments_file}...")
    segments_gdf = gpd.read_parquet(segments_file)

    logger.info(f"Loading reference polygons from {polygons_file}...")
    polygons_gdf = _read_vector_file(polygons_file)
    if polygons_gdf.crs is None:
        polygons_gdf = polygons_gdf.set_crs("EPSG:4326")

    logger.info("Detecting polygon entry/exit events...")
    events_gdf = detect_polygon_entry_exit(
        segments_gdf, polygons_gdf, polygon_id_col=polygon_id_col, merge_gap_minutes=merge_gap_minutes
    )
    logger.info(f"Found {len(events_gdf):,} events.")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving events to {output_file}...")
    events_gdf.to_parquet(output_file)

