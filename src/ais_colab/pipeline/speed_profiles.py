"""
Cross-section speed profiles: aggregate line-crossing events per passage line,
direction, position bin and vessel group.
"""
import json
import logging
from pathlib import Path
from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.ops import substring

from ais_colab.pipeline.cleaning import to_utc_datetime
from ais_colab.vector_io import GPKG_SUFFIXES, PARQUET_SUFFIXES, read_table, read_vector, write_vector

logger = logging.getLogger(__name__)

# Lower edges of the classes in `speed_counts`, in knots; the last class is open-ended.
SPEED_CLASS_EDGES_KNOT = np.arange(0.0, 21.0, 1.0)
ALL_GROUPS = "all"
# Rounding noise allowed in loc_fraction, which runs from 0 to 1 along the line.
LOC_TOLERANCE = 1e-9
STOP_COLUMNS = ["MMSI", "start_time", "end_time"]
EVENT_COLUMNS = ["PassageId", "direction", "loc_fraction", "sog", "MMSI", "VesselGroup", "event_time"]
_KEYS = ["PassageId", "direction", "bin", "vessel_group"]


def _require(df: pd.DataFrame, columns: list, label: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{label} is missing required column(s) {missing}. Available: {list(df.columns)}")


def _metric_lines(passage_lines: gpd.GeoDataFrame, passage_ids: np.ndarray) -> gpd.GeoSeries:
    """The crossed passage lines, indexed by PassageId, in the local UTM zone (true metres)."""
    _require(passage_lines, ["PassageId"], "passage_lines")
    if passage_lines.crs is None:
        raise ValueError("passage_lines has no CRS.")
    lines = passage_lines.set_index("PassageId").geometry
    if not lines.index.is_unique:
        raise ValueError("passage_lines has duplicate PassageId values.")
    unknown = sorted(set(passage_ids) - set(lines.index))
    if unknown:
        raise KeyError(f"{len(unknown)} PassageId(s) in the events have no passage line, e.g. {unknown[:3]}")
    lines = lines.loc[passage_ids]
    if set(lines.geom_type) != {"LineString"}:
        raise ValueError(f"Passage lines must be LineStrings, got {sorted(set(lines.geom_type))}.")
    return lines.to_crs(lines.estimate_utm_crs())


def _during_stop(events: pd.DataFrame, stops: pd.DataFrame) -> np.ndarray:
    """Per event, whether it falls within a stop of the same vessel."""
    _require(stops, STOP_COLUMNS, "stops")
    if stops[STOP_COLUMNS].isna().any().any():
        raise ValueError(f"stops has missing values in {STOP_COLUMNS}.")
    stops = stops[STOP_COLUMNS].assign(
        MMSI=stops["MMSI"].astype("string"),
        start_time=to_utc_datetime(stops["start_time"]).astype("datetime64[ns]"),
        end_time=to_utc_datetime(stops["end_time"]).astype("datetime64[ns]"),
    ).sort_values("start_time")
    inverted = int((stops["end_time"] < stops["start_time"]).sum())
    if inverted:
        raise ValueError(f"stops has {inverted} row(s) with end_time before start_time.")
    # The latest end of any stop started so far, so that overlapping stops are covered.
    stops["end_time"] = stops.groupby("MMSI")["end_time"].cummax()

    times = pd.DataFrame({
        "MMSI": events["MMSI"].astype("string").array,
        "time": to_utc_datetime(events["event_time"]).astype("datetime64[ns]").to_numpy(),
        "row": np.arange(len(events)),
    }).sort_values("time")
    matched = pd.merge_asof(times, stops, left_on="time", right_on="start_time", by="MMSI")
    return (matched["time"] <= matched["end_time"]).to_numpy()[np.argsort(matched["row"].to_numpy())]


def _aggregate(events: pd.DataFrame) -> pd.DataFrame:
    """Counts, speed statistics and speed class counts per group."""
    grouped = events.groupby(_KEYS)
    table = grouped.agg(
        count=("MMSI", "size"),
        speed_count=("speed", "count"),
        unique_vessels=("MMSI", "nunique"),
        speed_mean=("speed", "mean"),
    )
    percentiles = grouped["speed"].quantile([0.05, 0.5, 0.95]).unstack()
    table[["speed_p05", "speed_p50", "speed_p95"]] = percentiles[[0.05, 0.5, 0.95]]

    n_classes = len(SPEED_CLASS_EDGES_KNOT)
    class_counts = np.zeros((len(table), n_classes), dtype=int)
    known = events["speed"].notna().to_numpy()
    speed_class = np.searchsorted(SPEED_CLASS_EDGES_KNOT, events["speed"].to_numpy()[known], side="right") - 1
    np.add.at(class_counts, (grouped.ngroup().to_numpy()[known], speed_class), 1)
    # JSON text rather than a list column, so GeoPackage can hold it too.
    table["speed_counts"] = [json.dumps(row) for row in class_counts.tolist()]
    return table.reset_index()


def cross_section_speed_profiles(
    events: pd.DataFrame,
    passage_lines: gpd.GeoDataFrame,
    bin_width_m: float = 10.0,
    stops: Optional[pd.DataFrame] = None,
) -> gpd.GeoDataFrame:
    """
    Speed profiles across passage lines, one row per line, direction, bin and vessel group.

    events is the output of detect_line_crossings; passage_lines must be the
    lines it was detected with, since loc_fraction and direction depend on
    their drawing direction. Bins start at the first point of the line. Every
    vessel group also contributes to the rows with vessel_group "all".

    Speeds are the events' `sog`, in knots. Events without
    a `sog` count in `count` but not in the speed statistics.

    A vessel lying still on a line produces false passages, because its
    reported position jumps back and forth across it. If stops (columns MMSI,
    start_time, end_time) is given, events during a stop of that vessel are
    left out.

    The geometry of a row is the piece of the passage line its bin covers, in
    the local UTM zone.
    """
    _require(events, EVENT_COLUMNS, "events")
    if bin_width_m <= 0:
        raise ValueError(f"bin_width_m must be positive, got {bin_width_m}.")
    if events.empty:
        raise ValueError("No events to aggregate.")
    incomplete = [c for c in ["PassageId", "direction", "loc_fraction", "MMSI", "VesselGroup", "event_time"]
                  if events[c].isna().any()]
    if incomplete:
        raise ValueError(f"events has missing values in {incomplete}.")
    if (events["sog"] < 0).any():
        raise ValueError("events has negative sog values.")
    outside = int((~events["loc_fraction"].between(-LOC_TOLERANCE, 1 + LOC_TOLERANCE)).sum())
    if outside:
        raise ValueError(f"events has {outside} loc_fraction value(s) outside 0 to 1.")

    period_start, period_end = events["event_time"].min(), events["event_time"].max()
    if stops is not None:
        stopped = _during_stop(events, stops)
        logger.info(f"Leaving out {stopped.sum():,} of {len(events):,} events during a stop.")
        events = events[~stopped]
        if events.empty:
            raise ValueError("All events fall within a stop.")

    lines = _metric_lines(passage_lines, events["PassageId"].unique())
    length = events["PassageId"].map(lines.length)
    last_bin = np.ceil(length / bin_width_m) - 1
    events = events[EVENT_COLUMNS].assign(
        speed=events["sog"],
        # A crossing at the very end of a line belongs to the last bin.
        bin=np.clip(np.floor(events["loc_fraction"] * length / bin_width_m), 0, last_bin).astype(int),
        vessel_group=events["VesselGroup"],
    )
    table = pd.concat(
        [_aggregate(events.assign(vessel_group=ALL_GROUPS)), _aggregate(events)], ignore_index=True
    )

    line_of_row = lines.loc[table["PassageId"]]
    table["bin_start_m"] = table["bin"] * bin_width_m
    table["bin_end_m"] = np.minimum(table["bin_start_m"] + bin_width_m, line_of_row.length.to_numpy())
    table["period_start"] = period_start
    table["period_end"] = period_end
    geometry = [
        substring(line, start, end)
        for line, start, end in zip(line_of_row, table["bin_start_m"], table["bin_end_m"])
    ]
    return gpd.GeoDataFrame(table.drop(columns="bin"), geometry=geometry, crs=lines.crs)


def run_cross_section_speed_profiles(
    events_file: Path,
    passage_file: Path,
    output_file: Path,
    bin_width_m: float = 10.0,
    stops_file: Optional[Path] = None,
) -> None:
    """CLI/script entry point: read events and passage lines, write GeoPackage or GeoParquet."""
    if output_file.suffix.lower() not in GPKG_SUFFIXES | PARQUET_SUFFIXES:
        raise ValueError(f"Output must be GeoPackage or GeoParquet (the CRS is metric), got {output_file.name}.")

    logger.info(f"Loading line-crossing events from {events_file}...")
    events = read_table(events_file, EVENT_COLUMNS)

    stops = None
    if stops_file is not None:
        logger.info(f"Loading stops from {stops_file}...")
        stops = read_table(stops_file, STOP_COLUMNS)

    logger.info(f"Loading passage lines from {passage_file}...")
    profiles = cross_section_speed_profiles(
        events, read_vector(passage_file), bin_width_m=bin_width_m, stops=stops
    )

    logger.info(f"Saving {len(profiles):,} rows to {output_file}...")
    write_vector(profiles, output_file)
