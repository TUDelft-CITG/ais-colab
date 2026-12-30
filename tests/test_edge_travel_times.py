import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner
from shapely.geometry import LineString

from ais_colab.cli import cli
from ais_colab.pipeline.edge_travel_times import edge_passages, summarize_edge_passages


def times(*minutes):
    stamps = pd.to_datetime("2026-01-01", utc=True) + pd.to_timedelta(list(minutes), unit="min")
    return stamps


def edges():
    return pd.DataFrame({"source": ["a"], "target": ["b"], "length_m": [1200.0]})


def node_events():
    # Vessel 1 sails a to b in 10 minutes; vessel 2 takes 70 minutes back, 60 of them stopped.
    return pd.DataFrame({
        "MMSI": ["1", "1", "2", "2"],
        "node_id": ["a", "b", "b", "a"],
        "event_time": times(0, 10, 0, 70),
        "VesselGroup": ["Cargo"] * 4,
    })


def stops():
    # Two overlapping stops, together from minute 5 to minute 65.
    return pd.DataFrame({"MMSI": ["2", "2"], "start_time": times(5, 20), "end_time": times(40, 65)})


def test_stopped_time_is_part_of_the_travel_time():
    passages = edge_passages(node_events(), stops(), edges(), max_duration_s=7200).set_index("direction")

    assert passages.loc["forward", ["travel_time", "stopped_time"]].tolist() == [600.0, 0.0]
    assert passages.loc["reverse", ["travel_time", "stopped_time", "sailing_time"]].tolist() == [4200.0, 3600.0, 600.0]


def test_speeds_follow_from_the_mean_travel_time():
    table = summarize_edge_passages(edge_passages(node_events(), stops(), edges(), max_duration_s=7200))
    back = table.set_index(["direction", "vessel_group"]).loc[("reverse", "all")]

    assert back["travel_speed"] == pytest.approx(1200 / 4200)
    assert back["sailing_speed"] == pytest.approx(2.0)
    assert back["stopped_share"] == 1.0


def test_long_passages_and_unconnected_nodes_are_left_out():
    events = node_events()
    events.loc[1, "node_id"] = "c"

    passages = edge_passages(events, stops(), edges(), max_duration_s=7200)

    assert passages["MMSI"].tolist() == ["2"]
    with pytest.raises(ValueError, match="No passages"):
        summarize_edge_passages(edge_passages(events, stops(), edges(), max_duration_s=60))


def test_cli_writes_attributes(tmp_path):
    node_events().to_parquet(tmp_path / "nodes.parquet")
    stops().to_parquet(tmp_path / "stops.parquet")
    gpd.GeoDataFrame(edges(), geometry=[LineString([(5, 52), (5.02, 52)])], crs=4326).to_parquet(
        tmp_path / "edges.parquet"
    )

    result = CliRunner().invoke(cli, [
        "speed-maps", "edges", str(tmp_path / "nodes.parquet"),
        "--stops-file", str(tmp_path / "stops.parquet"),
        "--edges-file", str(tmp_path / "edges.parquet"),
        "-o", str(tmp_path / "out.parquet"),
    ])

    assert result.exit_code == 0, result.output
    schema = pq.read_schema(tmp_path / "out.parquet")
    assert schema.field("travel_speed").metadata[b"units"] == b"m s-1"


@pytest.mark.parametrize("change, max_duration_s, message", [
    ({}, 0, "max_duration_s must be positive"),
    ({"length_m": 0.0}, 7200, "length_m"),
    ({"target": "a"}, 7200, "from a node to itself"),
])
def test_invalid_input_raises(change, max_duration_s, message):
    with pytest.raises(ValueError, match=message):
        edge_passages(node_events(), stops(), edges().assign(**change), max_duration_s=max_duration_s)


def test_stop_ending_before_it_starts_raises():
    inverted = stops().rename(columns={"start_time": "end_time", "end_time": "start_time"})

    with pytest.raises(ValueError, match="before start_time"):
        edge_passages(node_events(), inverted, edges(), max_duration_s=7200)
