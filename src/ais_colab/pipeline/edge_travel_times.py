"""
Travel times per network edge and direction, split into sailing and lying still.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ais_colab.pipeline.cleaning import to_utc_datetime
from ais_colab.pipeline.speed_profiles import ALL_GROUPS, STOP_COLUMNS
from ais_colab.vector_io import PARQUET_SUFFIXES, read_table, read_vector

logger = logging.getLogger(__name__)

NODE_EVENT_COLUMNS = ["MMSI", "node_id", "event_time", "VesselGroup"]
EDGE_COLUMNS = ["source", "target", "length_m"]
_KEYS = ["source", "target", "direction", "vessel_group"]

ATTRIBUTES = {
    "direction": {"long_name": "Sailing direction relative to the edge: forward is from source to target"},
    "count": {"units": "1", "long_name": "Number of passages"},
    "stopped_share": {"units": "1", "long_name": "Share of passages that include a stop"},
    "travel_time_p50": {"units": "s", "long_name": "Median travel time, stops included"},
    "travel_time_p95": {"units": "s", "long_name": "95th percentile of the travel time, stops included"},
    "travel_time_mean": {"units": "s", "long_name": "Mean travel time, stops included"},
    "stopped_time_mean": {"units": "s", "long_name": "Mean time lying still, over all passages"},
    "sailing_time_p50": {"units": "s", "long_name": "Median travel time without stops"},
    "sailing_time_mean": {"units": "s", "long_name": "Mean travel time without stops"},
    "edge_length": {"units": "m", "long_name": "Length of the edge"},
    "travel_speed": {
        "units": "m s-1",
        "standard_name": "platform_speed_wrt_ground",
        "long_name": "Edge length divided by the mean travel time, stops included",
    },
    "sailing_speed": {
        "units": "m s-1",
        "standard_name": "platform_speed_wrt_ground",
        "long_name": "Edge length divided by the mean travel time without stops",
    },
}


def _require(df: pd.DataFrame, columns: list, label: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{label} is missing required column(s) {missing}. Available: {list(df.columns)}")
    if df[columns].isna().any().any():
        raise ValueError(f"{label} has missing values in {columns}.")


def _utc(times: pd.Series) -> pd.Series:
    converted = to_utc_datetime(times).astype("datetime64[ns]")
    return converted


def _merged_stops(stops: pd.DataFrame) -> pd.DataFrame:
    """Non-overlapping stops per vessel, with the time stopped before each of them."""
    stops = pd.DataFrame({
        "MMSI": stops["MMSI"],
        "start": _utc(stops["start_time"]),
        "end": _utc(stops["end_time"]),
    }).sort_values(["MMSI", "start"])
    inverted = int((stops["end"] < stops["start"]).sum())
    if inverted:
        raise ValueError(f"stops has {inverted} row(s) with end_time before start_time.")
    latest_end = stops.groupby("MMSI")["end"].cummax()
    new_stop = ~(stops["start"] <= latest_end.groupby(stops["MMSI"]).shift())
    merged = stops.groupby(new_stop.cumsum()).agg(MMSI=("MMSI", "first"), start=("start", "first"), end=("end", "max"))
    duration = (merged["end"] - merged["start"]).dt.total_seconds()
    merged["stopped_before"] = duration.groupby(merged["MMSI"]).cumsum() - duration
    return merged.sort_values("start")


def _stopped_until(vessels: pd.Series, times: pd.Series, stops: pd.DataFrame) -> np.ndarray:
    """Per row, the total time the vessel has been lying still up to that moment, in seconds."""
    rows = pd.DataFrame({"MMSI": vessels.to_numpy(), "time": times.to_numpy(), "row": np.arange(len(times))})
    matched = pd.merge_asof(rows.sort_values("time"), stops, left_on="time", right_on="start", by="MMSI")
    matched = matched.sort_values("row")
    within = (matched[["time", "end"]].min(axis=1) - matched["start"]).dt.total_seconds()
    total = (matched["stopped_before"] + within).fillna(0.0).to_numpy()
    return total


def edge_passages(
    node_events: pd.DataFrame, stops: pd.DataFrame, edges: pd.DataFrame, max_duration_s: float
) -> pd.DataFrame:
    """
    One row per passage of an edge: two successive node events of a vessel at the
    two ends of the edge, also if the vessel stopped in between.

    Pairs of nodes that are not joined by an edge, and passages longer than
    max_duration_s, are left out.
    """
    _require(node_events, NODE_EVENT_COLUMNS, "node_events")
    _require(stops, STOP_COLUMNS, "stops")
    _require(edges, EDGE_COLUMNS, "edges")

    edges = edges[EDGE_COLUMNS].drop_duplicates()
    both_ways = pd.concat([
        edges.assign(from_node=edges["source"], to_node=edges["target"], direction="forward"),
        edges.assign(from_node=edges["target"], to_node=edges["source"], direction="reverse"),
    ])
    if both_ways.duplicated(["from_node", "to_node"]).any():
        raise ValueError("edges has several edges between the same two nodes.")

    # Vessels and nodes as integer codes: with strings, a month of events does not fit in memory.
    vessel, vessels = pd.factorize(node_events["MMSI"])
    node, nodes = pd.factorize(node_events["node_id"])
    vessels, nodes = pd.Index(vessels.astype(str)), pd.Index(nodes.astype(str))
    events = pd.DataFrame({
        "MMSI": vessel,
        "from_node": node,
        "start_time": _utc(node_events["event_time"]).to_numpy(),
        "VesselGroup": node_events["VesselGroup"].astype("category").array,
    }).sort_values(["MMSI", "start_time"], ignore_index=True)
    following = events.groupby("MMSI")[["from_node", "start_time"]].shift(-1)
    events["to_node"] = following["from_node"].fillna(-1).astype(node.dtype)
    events["end_time"] = following["start_time"]
    moves = events["end_time"].notna() & (events["to_node"] != events["from_node"])
    pairs = events[moves]

    both_ways = both_ways.assign(
        from_node=nodes.get_indexer(both_ways["from_node"].astype(str)),
        to_node=nodes.get_indexer(both_ways["to_node"].astype(str)),
    )
    both_ways = both_ways[(both_ways["from_node"] >= 0) & (both_ways["to_node"] >= 0)]
    passages = pairs.merge(both_ways, on=["from_node", "to_node"], how="inner").drop(columns=["from_node", "to_node"])
    travel_time = (passages["end_time"] - passages["start_time"]).dt.total_seconds()
    in_time = (travel_time > 0) & (travel_time <= max_duration_s)
    logger.info(
        f"{len(pairs):,} moves between nodes: {len(pairs) - len(passages):,} not along one edge, "
        f"{(~in_time).sum():,} longer than {max_duration_s:,.0f} s or without duration."
    )
    passages = passages[in_time].assign(travel_time=travel_time[in_time])

    stop_vessel = vessels.get_indexer(stops["MMSI"].astype(str))
    # Stops of vessels without node events (code -1) play no part.
    merged = _merged_stops(stops.assign(MMSI=stop_vessel)[stop_vessel >= 0])
    stopped = (_stopped_until(passages["MMSI"], passages["end_time"], merged)
               - _stopped_until(passages["MMSI"], passages["start_time"], merged))
    passages = passages.assign(
        MMSI=pd.Categorical.from_codes(passages["MMSI"], categories=vessels),
        stopped_time=stopped,
        sailing_time=passages["travel_time"] - stopped,
    )
    return passages


def _aggregate(passages: pd.DataFrame) -> pd.DataFrame:
    """Travel time statistics per edge, direction and vessel group."""
    grouped = passages.groupby(_KEYS, observed=True)
    table = grouped.agg(
        count=("travel_time", "size"),
        stopped_share=("has_stop", "mean"),
        travel_time_p50=("travel_time", "median"),
        travel_time_mean=("travel_time", "mean"),
        stopped_time_mean=("stopped_time", "mean"),
        sailing_time_p50=("sailing_time", "median"),
        sailing_time_mean=("sailing_time", "mean"),
        edge_length=("length_m", "first"),
    )
    table["travel_time_p95"] = grouped["travel_time"].quantile(0.95)
    aggregated = table.reset_index()
    return aggregated


def summarize_edge_passages(passages: pd.DataFrame) -> pd.DataFrame:
    """
    Travel time statistics per edge, direction and vessel group, plus the group "all".

    Speeds follow from the mean travel time, not from a mean of speeds.
    """
    if passages.empty:
        raise ValueError("No passages to summarize.")
    columns = ["source", "target", "direction", "travel_time", "stopped_time", "sailing_time", "length_m"]
    rows = passages[columns].assign(has_stop=passages["stopped_time"] > 0)
    per_group = _aggregate(rows.assign(vessel_group=passages["VesselGroup"]))
    per_group["vessel_group"] = per_group["vessel_group"].astype(str)
    table = pd.concat([_aggregate(rows.assign(vessel_group=ALL_GROUPS)), per_group], ignore_index=True)
    table["travel_speed"] = table["edge_length"] / table["travel_time_mean"]
    # A passage that is one long stop has no sailing time, and so no sailing speed.
    table["sailing_speed"] = table["edge_length"] / table["sailing_time_mean"].where(table["sailing_time_mean"] > 0)
    return table


def _write_with_attributes(table: pd.DataFrame, path: Path, attributes: dict) -> None:
    """Write Parquet with the variable attributes as field metadata."""
    arrow = pa.Table.from_pandas(table, preserve_index=False)
    fields = [field.with_metadata(attributes.get(field.name, {})) for field in arrow.schema]
    arrow = arrow.cast(pa.schema(fields, metadata=arrow.schema.metadata))
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(arrow, path)


def run_edge_travel_times(
    node_events_file: Path,
    stops_file: Path,
    edges_file: Path,
    output_file: Path,
    max_duration_s: float,
) -> None:
    """CLI/script entry point: read node events, stops and edges, write a Parquet table."""
    if output_file.suffix.lower() not in PARQUET_SUFFIXES:
        raise ValueError(f"Output must be Parquet, got {output_file.name}.")
    logger.info(f"Loading node events from {node_events_file}...")
    node_events = pq.read_table(
        node_events_file, columns=NODE_EVENT_COLUMNS, read_dictionary=["MMSI", "node_id", "VesselGroup"]
    ).to_pandas()
    logger.info(f"Loading stops from {stops_file}...")
    stops = read_table(stops_file, STOP_COLUMNS)
    logger.info(f"Loading edges from {edges_file}...")
    edges = read_vector(edges_file)

    passages = edge_passages(node_events, stops, edges, max_duration_s)
    table = summarize_edge_passages(passages)
    logger.info(f"Saving {len(table):,} rows to {output_file}...")
    _write_with_attributes(table, output_file, ATTRIBUTES)
