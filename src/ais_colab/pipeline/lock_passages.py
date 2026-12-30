"""
Lockages and the times of a lock passage, from lock chamber entry and exit events.

The terms follow Richtlijnen Vaarwegen 2020, see docs/lock_events.md.
"""
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from ais_colab.pipeline.cleaning import to_utc_datetime
from ais_colab.pipeline.edge_travel_times import _write_with_attributes
from ais_colab.vector_io import PARQUET_SUFFIXES, read_vector

logger = logging.getLogger(__name__)

ARRIVAL_COLUMNS = ["MMSI", "event_time"]

ATTRIBUTES = {
    "lockage_id": {"long_name": "Lockage: the vessels together in one chamber, sailing the same way"},
    "sailing_direction": {"units": "degree", "long_name": "Compass direction from chamber entry to chamber exit"},
    "vessel_count": {"units": "1", "long_name": "Number of vessels seen in the lockage"},
    "lockage_time": {"units": "s", "long_name": "Schuttijd: last chamber entry to last chamber exit of the lockage"},
    "waiting_time": {"units": "s", "long_name": "Wachttijd: arrival until the own or a missed lockage starts"},
    "left_behind_time": {"units": "s", "long_name": "Overligtijd: from a missed lockage to the own lockage"},
    "total_waiting_time": {"units": "s", "long_name": "Totale wachttijd: wachttijd plus overligtijd"},
    "passage_time": {"units": "s", "long_name": "Passeertijd: arrival to the end of the own lockage"},
}


def _require(df: pd.DataFrame, columns: list, label: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{label} is missing required column(s) {missing}. Available: {list(df.columns)}")


def _utc(times: pd.Series) -> pd.Series:
    converted = to_utc_datetime(times).astype("datetime64[ns]")
    return converted


def _transits(chamber_events: gpd.GeoDataFrame, chamber_col: str, min_sailed_m: float) -> pd.DataFrame:
    """The events in which a vessel went through a chamber, with the direction it sailed."""
    _require(chamber_events, ["MMSI", chamber_col, "entry_time", "exit_time", "geometry"], "chamber_events")
    if chamber_events.crs is None:
        raise ValueError("chamber_events has no CRS.")
    complete = chamber_events[chamber_events["exit_time"].notna()]
    if complete.empty:
        raise ValueError("No chamber event has both an entry and an exit.")
    metric = complete.geometry.to_crs(complete.geometry.estimate_utm_crs())
    first = metric.apply(lambda points: points.geoms[0])
    last = metric.apply(lambda points: points.geoms[-1])
    east, north = (last.x - first.x).to_numpy(), (last.y - first.y).to_numpy()
    # A vessel that leaves near where it came in did not pass the lock.
    through = np.hypot(east, north) >= min_sailed_m
    logger.info(
        f"{len(chamber_events):,} chamber events: {len(chamber_events) - len(complete):,} without exit, "
        f"{(~through).sum():,} not through the chamber."
    )
    if not through.any():
        raise ValueError(f"No vessel sailed {min_sailed_m} m or more between chamber entry and exit.")
    transits = pd.DataFrame({
        "MMSI": complete["MMSI"].astype("string").array,
        "chamber": complete[chamber_col].array,
        "chamber_entry_time": _utc(complete["entry_time"]).array,
        "chamber_exit_time": _utc(complete["exit_time"]).array,
        "sailing_direction": np.degrees(np.arctan2(east, north)) % 360,
    })[through]
    return transits.sort_values(["chamber", "chamber_entry_time"], ignore_index=True)


def _add_lockages(transits: pd.DataFrame) -> pd.DataFrame:
    """Group transits that overlap in time, in the same chamber and the same direction."""
    # The two directions of a chamber are opposite; its first transit tells them apart.
    reference = transits.groupby("chamber")["sailing_direction"].transform("first")
    way = np.cos(np.radians(transits["sailing_direction"] - reference)) > 0
    groups = [transits["chamber"], way]
    latest_exit = transits.groupby(groups)["chamber_exit_time"].cummax()
    new_lockage = ~(transits["chamber_entry_time"] <= latest_exit.groupby(groups).shift())
    lockage = new_lockage.astype(int).groupby(groups).cumsum()
    transits = transits.assign(way=way, lockage_id=transits.groupby(groups + [lockage]).ngroup())
    grouped = transits.groupby("lockage_id")
    transits["lockage_start_time"] = grouped["chamber_entry_time"].transform("max")
    transits["lockage_end_time"] = grouped["chamber_exit_time"].transform("max")
    transits["vessel_count"] = grouped["MMSI"].transform("nunique")
    transits["lockage_time"] = (transits["lockage_end_time"] - transits["lockage_start_time"]).dt.total_seconds()
    return transits


def _add_waiting(transits: pd.DataFrame, arrivals: pd.DataFrame, max_wait_s: float) -> pd.DataFrame:
    """Wachttijd, overligtijd and passeertijd for the transits with a known arrival."""
    _require(arrivals, ARRIVAL_COLUMNS, "arrivals")
    arrivals = pd.DataFrame({
        "MMSI": arrivals["MMSI"].astype("string").array,
        "arrival_time": _utc(arrivals["event_time"]).array,
    }).dropna().sort_values("arrival_time")
    transits = pd.merge_asof(
        transits.sort_values("chamber_entry_time"),
        arrivals,
        left_on="chamber_entry_time",
        right_on="arrival_time",
        by="MMSI",
        tolerance=pd.Timedelta(seconds=max_wait_s),
    )
    logger.info(f"{transits['arrival_time'].isna().sum():,} of {len(transits):,} transits have no arrival.")

    # The first lockage in the same chamber and direction that started after the vessel arrived.
    starts = transits[["chamber", "way", "lockage_start_time"]].drop_duplicates().sort_values("lockage_start_time")
    starts = starts.rename(columns={"lockage_start_time": "first_start_time"})
    known = transits[transits["arrival_time"].notna()].sort_values("arrival_time")
    first = pd.merge_asof(
        known[["MMSI", "lockage_id", "chamber", "way", "arrival_time"]],
        starts,
        left_on="arrival_time",
        right_on="first_start_time",
        by=["chamber", "way"],
        direction="forward",
    )
    transits = transits.merge(
        first[["MMSI", "lockage_id", "arrival_time", "first_start_time"]],
        on=["MMSI", "lockage_id", "arrival_time"],
        how="left",
    )
    since_arrival = transits["arrival_time"]
    transits["waiting_time"] = (transits["first_start_time"] - since_arrival).dt.total_seconds()
    left_behind = transits["lockage_start_time"] - transits["first_start_time"]
    transits["left_behind_time"] = left_behind.dt.total_seconds()
    transits["total_waiting_time"] = (transits["lockage_start_time"] - since_arrival).dt.total_seconds()
    transits["passage_time"] = (transits["lockage_end_time"] - since_arrival).dt.total_seconds()
    return transits.drop(columns="first_start_time")


def lock_passages(
    chamber_events: gpd.GeoDataFrame,
    arrivals: pd.DataFrame | None = None,
    chamber_col: str = "name",
    min_sailed_m: float = 50.0,
    max_wait_s: float = 12 * 3600,
) -> pd.DataFrame:
    """
    One row per vessel and passage of a lock chamber, with the lockage it was part of.

    chamber_events is the output of detect_polygon_entry_exit on lock chamber
    polygons. arrivals (columns MMSI, event_time) are the moments vessels
    arrived at the lock, for example passages of a line on the approach; with
    them the waiting times follow. The last arrival within max_wait_s before the
    chamber entry counts.

    A vessel without AIS is not seen, so lockage times and vessel counts are
    estimates. A missed lockage is only looked for in the chamber the vessel
    used in the end.
    """
    transits = _add_lockages(_transits(chamber_events, chamber_col, min_sailed_m))
    if arrivals is not None:
        transits = _add_waiting(transits, arrivals, max_wait_s)
    passages = transits.drop(columns="way").sort_values(["chamber", "lockage_start_time"], ignore_index=True)
    return passages


def run_lock_passages(
    chamber_events_file: Path,
    output_file: Path,
    arrivals_file: Path | None = None,
    chamber_col: str = "name",
    max_wait_s: float = 12 * 3600,
) -> None:
    """CLI/script entry point: read chamber events and arrivals, write a Parquet table."""
    if output_file.suffix.lower() not in PARQUET_SUFFIXES:
        raise ValueError(f"Output must be Parquet, got {output_file.name}.")
    logger.info(f"Loading chamber events from {chamber_events_file}...")
    chamber_events = read_vector(chamber_events_file)
    arrivals = None
    if arrivals_file is not None:
        logger.info(f"Loading arrivals from {arrivals_file}...")
        arrivals = pd.read_parquet(arrivals_file, columns=ARRIVAL_COLUMNS)
    passages = lock_passages(chamber_events, arrivals, chamber_col=chamber_col, max_wait_s=max_wait_s)
    logger.info(f"Saving {len(passages):,} lock passages to {output_file}...")
    _write_with_attributes(passages, output_file, ATTRIBUTES)
