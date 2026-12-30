import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from shapely.geometry import LineString

from ais_colab.cli import cli
from ais_colab.pipeline.speed_profiles import cross_section_speed_profiles


def passage_lines():
    # A 100 m west-to-east line in UTM 31N.
    return gpd.GeoDataFrame(
        {"PassageId": ["a"]}, geometry=[LineString([(600000, 5750000), (600100, 5750000)])], crs=32631
    ).to_crs(4326)


def events():
    return pd.DataFrame({
        "PassageId": ["a"] * 4,
        "direction": ["up", "up", "up", "down"],
        "loc_fraction": [0.05, 0.06, 1.0, 0.05],
        "sog": [2.0, 4.0, np.nan, 30.0],
        "MMSI": ["1", "1", "2", "3"],
        "VesselGroup": ["Cargo", "Tanker", "Cargo", "Cargo"],
        "event_time": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"], utc=True),
    })


def test_profile_statistics_per_bin_and_direction():
    result = cross_section_speed_profiles(events(), passage_lines())
    every = result[result["vessel_group"] == "all"].set_index(["direction", "bin_start_m"])

    first = every.loc[("up", 0.0)]
    assert (first["count"], first["speed_count"], first["unique_vessels"]) == (2, 2, 1)
    assert first["speed_p50"] == pytest.approx(3.0)
    counts = json.loads(first["speed_counts"])
    assert (counts[2], counts[4], sum(counts)) == (1, 1, 2)
    assert first.geometry.length == pytest.approx(10.0, abs=0.01)

    # The end of the line falls in the last bin; a missing sog only counts in `count`.
    last = every.loc[("up", 90.0)]
    assert (last["count"], last["speed_count"], sum(json.loads(last["speed_counts"]))) == (1, 0, 0)

    # 30 knots is beyond the last class edge.
    assert json.loads(every.loc[("down", 0.0)]["speed_counts"])[-1] == 1

    assert sorted(result.loc[result["direction"] == "up", "vessel_group"].unique()) == ["Cargo", "Tanker", "all"]
    assert result["period_start"].iloc[0] == pd.Timestamp("2026-01-01", tz="UTC")


def test_events_during_a_stop_are_left_out():
    stops = pd.DataFrame({
        "MMSI": ["1", "1", "3"],
        # The first stop of vessel 1 contains the second one and both of its events.
        "start_time": pd.to_datetime(["2025-12-31 00:00", "2026-01-01 12:00", "2026-02-01 00:00"]),
        "end_time": pd.to_datetime(["2026-01-03 00:00", "2026-01-01 13:00", "2026-02-02 00:00"]),
    })

    result = cross_section_speed_profiles(events(), passage_lines(), stops=stops)

    every = result[result["vessel_group"] == "all"]
    assert sorted(zip(every["direction"], every["count"])) == [("down", 1), ("up", 1)]
    assert result["period_start"].iloc[0] == pd.Timestamp("2026-01-01", tz="UTC")


def test_unknown_passage_line_raises():
    with pytest.raises(KeyError, match="no passage line"):
        cross_section_speed_profiles(events().assign(PassageId="b"), passage_lines())


def test_missing_column_raises():
    with pytest.raises(KeyError, match="VesselGroup"):
        cross_section_speed_profiles(events().drop(columns="VesselGroup"), passage_lines())


def test_cli_writes_geopackage(tmp_path):
    events().to_parquet(tmp_path / "events.parquet")
    passage_lines().to_file(tmp_path / "lines.geojson", driver="GeoJSON")

    result = CliRunner().invoke(cli, [
        "speed-maps", "cross-section", str(tmp_path / "events.parquet"),
        "--passage-file", str(tmp_path / "lines.geojson"), "-o", str(tmp_path / "profiles.gpkg"),
    ])

    assert result.exit_code == 0, result.output
    assert gpd.read_file(tmp_path / "profiles.gpkg").crs.to_epsg() == 32631


def test_stop_ending_before_it_starts_raises():
    stops = pd.DataFrame({
        "MMSI": ["1"],
        "start_time": pd.to_datetime(["2026-01-02"]),
        "end_time": pd.to_datetime(["2026-01-01"]),
    })

    with pytest.raises(ValueError, match="before start_time"):
        cross_section_speed_profiles(events(), passage_lines(), stops=stops)


def test_loc_fraction_outside_the_line_raises_but_rounding_noise_does_not():
    with pytest.raises(ValueError, match="outside 0 to 1"):
        cross_section_speed_profiles(events().assign(loc_fraction=-0.5), passage_lines())

    result = cross_section_speed_profiles(events().assign(loc_fraction=-1e-12), passage_lines())

    assert set(result["bin_start_m"]) == {0.0}


def test_cli_reads_stops_from_plain_parquet(tmp_path):
    events().to_parquet(tmp_path / "events.parquet")
    passage_lines().to_file(tmp_path / "lines.geojson", driver="GeoJSON")
    pd.DataFrame({
        "MMSI": ["3"],
        "start_time": pd.to_datetime(["2026-01-04"]),
        "end_time": pd.to_datetime(["2026-01-05"]),
    }).to_parquet(tmp_path / "stops.parquet")

    result = CliRunner().invoke(cli, [
        "speed-maps", "cross-section", str(tmp_path / "events.parquet"),
        "--passage-file", str(tmp_path / "lines.geojson"), "--stops-file", str(tmp_path / "stops.parquet"),
        "-o", str(tmp_path / "profiles.gpkg"),
    ])

    assert result.exit_code == 0, result.output
    assert set(gpd.read_file(tmp_path / "profiles.gpkg")["direction"]) == {"up"}
