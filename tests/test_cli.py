import pytest
from click.testing import CliRunner
from ais_colab.cli import cli
from ais_colab.cli.common import _default_output_path
from pathlib import Path

def test_default_output_path():
    assert _default_output_path(Path("foo.csv"), ".geoparquet") == Path("foo.geoparquet")
    assert _default_output_path(Path("foo.csv.zip"), ".geoparquet") == Path("foo.geoparquet")
    assert _default_output_path(Path("foo.geoparquet"), "-trajectorized.geoparquet") == Path("foo-trajectorized.geoparquet")
    assert _default_output_path(Path("foo-trajectorized.geoparquet"), "-lines.geoparquet") == Path("foo-lines.geoparquet")

def test_cli_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "trajectory" in result.output
    assert "convert" in result.output
    # Check that old root level commands are gone
    assert "trajectorize" not in result.output
    assert "generate-lines" not in result.output
    assert "generate-segments" not in result.output
    assert "convert-csv" not in result.output
    assert "convert-wkb" not in result.output
    assert "convert-ndjson" not in result.output

def test_convert_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["convert", "--help"])
    assert result.exit_code == 0
    assert "csv" in result.output
    assert "wkb" in result.output
    assert "ndjson" in result.output

def test_trajectory_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["trajectory", "--help"])
    assert result.exit_code == 0
    assert "compute" in result.output
    assert "to-linestring" in result.output
    assert "to-segment" in result.output

def test_trajectory_compute_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["trajectory", "compute", "--help"])
    assert result.exit_code == 0
    assert "--epoch-time" in result.output

def test_trajectory_to_segment_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["trajectory", "to-segment", "--help"])
    assert result.exit_code == 0
    assert "--epoch-time" in result.output

def test_events_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["events", "--help"])
    assert result.exit_code == 0
    assert "line-crossings" in result.output
    assert "polygon-entry-exit" in result.output
    assert "encounters" in result.output

def test_events_encounters_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["events", "encounters", "--help"])
    assert result.exit_code == 0
    assert "--max-distance" in result.output
    assert "--time-bin-minutes" in result.output
    assert "--merge-gap-minutes" in result.output
    assert "--metric-crs" in result.output
    assert "--event-file" in result.output

def test_behavior_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["behavior", "--help"])
    assert result.exit_code == 0
    assert "extract-windows" in result.output
    assert "compute-knn" in result.output
    assert "umap" in result.output
    assert "align" in result.output
    assert "export-pointcloud" in result.output

def test_behavior_extract_windows_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["behavior", "extract-windows", "--help"])
    assert result.exit_code == 0
    assert "--cluster-type" in result.output
    assert "--vessel-id-col" in result.output
    assert "--time-col" in result.output

def test_behavior_umap_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["behavior", "umap", "--help"])
    assert result.exit_code == 0
    assert "--cluster-method" in result.output
    assert "--fit-sample-size" in result.output
    assert "--compatibility-layout" in result.output
    assert "--contamination" in result.output
    assert "--output-dir" in result.output



@pytest.mark.parametrize(
    "command, target",
    [
        (["render"], "run_rendering"),
        (["preprocess", "{input}"], "run_preprocessing"),
        (["analyze-passage", "--passage-file", "{input}", "--ais-dir", "{dir}", "--output-file", "{dir}/out.gpkg"], "run_passage_analysis"),
    ],
)
def test_command_options_match_signature(command, target, tmp_path, monkeypatch):
    """Every declared option must be accepted by the command function."""
    input_file = tmp_path / "input.parquet"
    input_file.touch()
    calls = []
    monkeypatch.setattr(f"ais_colab.cli.commands.pipeline.{target}", lambda *args, **kwargs: calls.append(args))
    args = [a.format(input=input_file, dir=tmp_path) for a in command]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, (result.output, result.exception)
    assert len(calls) == 1


def test_fairway_build_us_centerline_writes_clipped_line(tmp_path):
    import geopandas as gpd

    markers = gpd.GeoDataFrame(
        {"RIVER_NAME": ["MOCK-RIVER"] * 5, "MILE": [10.0, 11.0, 12.0, 13.0, 14.0]},
        geometry=gpd.points_from_xy([-91.0, -91.0, -91.0, -91.0, -91.0], [30.00, 30.01, 30.02, 30.03, 30.04]),
        crs="EPSG:4326",
    )
    markers_file = tmp_path / "markers.gpkg"
    markers.to_file(markers_file)
    output = tmp_path / "out" / "centerline.gpkg"

    args = ["fairway", "build-us-centerline", str(markers_file), "-o", str(output),
            "--river-name", "MOCK-RIVER", "--clip-bbox=-92,29,-90,31"]
    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 0, (result.output, result.exception)
    assert len(gpd.read_file(output)) == 1


def test_fairway_build_us_centerline_rejects_short_bbox(tmp_path):
    markers_file = tmp_path / "markers.gpkg"
    markers_file.touch()
    args = ["fairway", "build-us-centerline", str(markers_file), "-o", str(tmp_path / "c.gpkg"), "--clip-bbox", "1,2,3"]
    result = CliRunner().invoke(cli, args)
    assert "clip-bbox must have 4" in str(result.exception)
