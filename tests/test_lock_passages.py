import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner
from shapely.geometry import MultiPoint

from ais_colab.cli import cli
from ais_colab.pipeline.lock_passages import lock_passages


def times(*minutes):
    stamps = pd.to_datetime("2026-01-01", utc=True) + pd.to_timedelta(list(minutes), unit="min")
    return stamps


def chamber_events():
    # A north-south chamber of about 300 m. Vessels 1 and 2 go north together, vessel 3 goes
    # north in the next lockage, vessel 4 goes south and vessel 5 turns back.
    south, north = (4.4000, 51.6900), (4.4000, 51.6927)
    northbound, southbound = MultiPoint([south, north]), MultiPoint([north, south])
    return gpd.GeoDataFrame(
        {
            "MMSI": ["1", "2", "3", "4", "5"],
            "name": ["kolk"] * 5,
            "entry_time": times(10, 12, 50, 30, 90),
            "exit_time": times(30, 31, 70, 45, 95),
        },
        geometry=[northbound, northbound, northbound, southbound, MultiPoint([south, south])],
        crs=4326,
    )


def test_lockages_by_overlap_and_direction():
    passages = lock_passages(chamber_events()).set_index("MMSI")

    assert sorted(passages.index) == ["1", "2", "3", "4"]
    assert passages.loc["1", "lockage_id"] == passages.loc["2", "lockage_id"]
    assert passages["lockage_id"].nunique() == 3
    assert passages.loc["1", ["vessel_count", "lockage_time"]].tolist() == [2, 19 * 60]


def test_waiting_and_left_behind_time():
    # Vessel 3 arrived before the first lockage closed (minute 12), so it was left behind.
    arrivals = pd.DataFrame({"MMSI": ["1", "3"], "event_time": times(2, 5)})
    passages = lock_passages(chamber_events(), arrivals).set_index("MMSI")
    columns = ["waiting_time", "left_behind_time", "total_waiting_time", "passage_time"]

    assert passages.loc["1", columns].tolist() == [10 * 60, 0, 10 * 60, 29 * 60]
    assert passages.loc["3", columns].tolist() == [7 * 60, 38 * 60, 45 * 60, 65 * 60]
    assert passages.loc["2", columns].isna().all()


def test_cli_writes_attributes(tmp_path):
    chamber_events().to_parquet(tmp_path / "events.parquet")

    result = CliRunner().invoke(
        cli, ["events", "lock-passages", str(tmp_path / "events.parquet"), "-o", str(tmp_path / "out.parquet")]
    )

    assert result.exit_code == 0, result.output
    schema = pq.read_schema(tmp_path / "out.parquet")
    assert schema.field("lockage_time").metadata[b"units"] == b"s"


def test_a_vessel_seen_twice_in_a_lockage_keeps_one_row_per_event():
    events = chamber_events()
    again = events.iloc[[0]].assign(entry_time=times(15), exit_time=times(25))
    arrivals = pd.DataFrame({"MMSI": ["1"], "event_time": times(2)})

    passages = lock_passages(pd.concat([events, again], ignore_index=True), arrivals)

    first = passages[passages["MMSI"] == "1"]
    assert len(first) == 2
    assert sorted(first["waiting_time"]) == [13 * 60, 13 * 60]


def test_an_exit_without_entry_and_exit_points_raises():
    events = chamber_events()
    events.loc[0, "geometry"] = MultiPoint([(4.4, 51.69)])

    with pytest.raises(ValueError, match="MultiPoint"):
        lock_passages(events)
