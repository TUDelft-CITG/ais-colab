import struct
from contextlib import nullcontext
from pathlib import Path

import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from ais_colab.cli import cli
from shapely.geometry import box

from ais_colab.pipeline.behavior.core import (
    BEHAVIOR_FEATURE_COLS,
    _resolve_lof_contamination,
    compute_and_save_knn,
    extract_behavior_windows,
    haversine_np,
    plot_behavior_and_anomalies,
    run_aligned_umap,
    run_umap_and_anomalies,
    run_umap_behavior,
)
from ais_colab.pipeline.behavior.pointcloud import export_behavior_pointcloud, write_las


def _make_synthetic_ais_points(n_vessels: int = 8, pings_per_vessel: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    base_time = pd.Timestamp("2024-05-01T10:00:00Z")
    for v in range(n_vessels):
        lon0 = 4.0 + v * 0.05
        lat0 = 52.0 + v * 0.02
        for p in range(pings_per_vessel):
            rows.append(
                {
                    "timestamp_recv": base_time + pd.Timedelta(seconds=p * 60),
                    "mmsi_hash": f"vessel_{v}",
                    "longitude": lon0 + p * 0.001,
                    "latitude": lat0 + p * 0.0005,
                    "sog": float(10.0 + (v % 3) * 2.0 + rng.normal(0, 0.2)),
                    "cog": float((45.0 + v * 15.0) % 360.0),
                    "heading": float((47.0 + v * 15.0) % 360.0),
                    "length": 100.0 + v * 5.0,
                    "beam": 16.0 + (v % 3),
                    "acceleration_mps2": float(rng.normal(0, 0.02)),
                    "turn_rate_from_cog": float(rng.normal(0, 0.5)),
                    "rolling_area_m2": float(500.0 + p * 50.0),
                    "shiptypeais": 70,
                }
            )
    return pd.DataFrame(rows)


def test_haversine_np():
    assert haversine_np(4.0, 52.0, 4.0, 52.0) == pytest.approx(0.0, abs=1e-6)
    dist = haversine_np(4.0, 52.0, 4.0, 53.0)
    assert 110_000.0 < dist < 112_000.0


def test_extract_behavior_windows_fails_on_untrajectorized_input(tmp_path: Path):
    raw_pts = _make_synthetic_ais_points(n_vessels=3, pings_per_vessel=6).drop(
        columns=["acceleration_mps2", "turn_rate_from_cog", "rolling_area_m2"]
    )
    parquet_path = tmp_path / "raw_ais.parquet"
    raw_pts.to_parquet(parquet_path, index=False)

    with pytest.raises(ValueError, match="trajectory compute"):
        extract_behavior_windows(parquet_path)


def test_umap_fails_on_unprepared_input(tmp_path: Path):
    raw_pts = _make_synthetic_ais_points(n_vessels=3, pings_per_vessel=6)
    with pytest.raises(ValueError, match="extract-windows"):
        run_umap_and_anomalies(raw_pts)


def test_two_step_extract_windows_and_umap_pipeline(tmp_path: Path):
    df_pts = _make_synthetic_ais_points(n_vessels=15, pings_per_vessel=7)
    traj_path = tmp_path / "trajectorized.parquet"
    df_pts.to_parquet(traj_path, index=False)

    windows_df = extract_behavior_windows(traj_path, min_pings=5)
    assert len(windows_df) == 15
    for col in BEHAVIOR_FEATURE_COLS:
        assert col in windows_df.columns
    assert (windows_df["n_pings"] >= 5).all()
    assert (windows_df["in_anchorage_area"] == 0).all()

    windows_path = tmp_path / "windows.parquet"
    windows_df.to_parquet(windows_path, index=False)

    gdf = run_umap_behavior(
        windows_file=windows_path,
        output_dir=tmp_path / "umap_out",
        cluster_method="agglomerative",
        n_clusters=3,
        contamination=0.1,
        fit_sample_size=10,
        compatibility_layout=False,
        plot=True,
    )
    assert isinstance(gdf, gpd.GeoDataFrame)
    assert gdf.crs.to_epsg() == 4326
    assert {"umap_1", "umap_2", "cluster", "anomaly_type"}.issubset(gdf.columns)
    assert set(gdf["anomaly_type"]).issubset({"normal", "local_outlier", "global_outlier", "extreme_both"})
    assert (tmp_path / "umap_out" / "umap_behavior.geoparquet").exists()
    assert (tmp_path / "umap_out" / "umap_behavior_map.png").exists()


def test_precomputed_knn_and_model_reuse_and_aligned_umap(tmp_path: Path):
    df_pts = _make_synthetic_ais_points(n_vessels=15, pings_per_vessel=7)
    traj_path = tmp_path / "trajectorized.parquet"
    df_pts.to_parquet(traj_path, index=False)

    windows_df = extract_behavior_windows(traj_path, min_pings=5)
    windows_m1 = tmp_path / "m01_windows.parquet"
    windows_m2 = tmp_path / "m02_windows.parquet"
    windows_df.to_parquet(windows_m1, index=False)
    windows_df.to_parquet(windows_m2, index=False)

    # 1. Precomputed KNN + save model (k=16 > default n_neighbors=15 exercises slicing & contiguity)
    knn_path = compute_and_save_knn(windows_m1, tmp_path / "m01_knn.npz", n_neighbors=16)
    assert knn_path.exists()

    model_path = tmp_path / "umap_model.joblib"
    gdf_m1 = run_umap_behavior(
        windows_file=windows_m1,
        output_dir=tmp_path / "m01_umap",
        cluster_method="agglomerative",
        n_clusters=3,
        contamination=0.1,
        knn_file=knn_path,
        save_model=model_path,
        plot=False,
    )
    assert model_path.exists()
    assert len(gdf_m1) == 15

    # 2. Transform month 2 using saved model
    gdf_m2 = run_umap_behavior(
        windows_file=windows_m2,
        output_dir=tmp_path / "m02_umap",
        model_file=model_path,
        plot=False,
    )
    assert len(gdf_m2) == 15
    assert {"umap_1", "umap_2", "cluster", "anomaly_type"}.issubset(gdf_m2.columns)

    # 3. AlignedUMAP across time slices
    aligned_paths = run_aligned_umap(
        [windows_m1, windows_m2],
        output_dir=tmp_path / "aligned",
        n_neighbors=5,
    )
    assert len(aligned_paths) == 2
    assert all(p.exists() for p in aligned_paths)

    # 4. Export point clouds (LAS 1.2 & Gaussian Splat PLY)
    m1_parquet = tmp_path / "m01_umap" / "umap_behavior.geoparquet"
    las_path = export_behavior_pointcloud(m1_parquet, tmp_path / "m01_geo.las", space="geo", color_by="anomaly")
    ply_path = export_behavior_pointcloud(m1_parquet, tmp_path / "m01_umap.ply", space="umap", color_by="cluster")
    assert las_path.exists() and las_path.read_bytes()[:4] == b"LASF"
    assert ply_path.exists() and ply_path.read_bytes().startswith(b"ply\n")


def test_las_header_fields(tmp_path: Path):
    path = write_las(tmp_path / "p.las", positions=np.zeros((1000, 3)), rgb_colors=np.zeros((1000, 3)))
    header = path.read_bytes()[:227]
    vlr_count, point_format, record_length, n_points = struct.unpack_from("<IBHI", header, 100)
    assert (vlr_count, point_format, record_length, n_points) == (0, 2, 26, 1000)
    assert struct.unpack_from("<I", header, 96)[0] == 227


@pytest.mark.parametrize("column, value", [("heading", 511.0), ("cog", 360.0)])
def test_unavailable_angles_give_no_drift(tmp_path: Path, column: str, value: float):
    points = _make_synthetic_ais_points(n_vessels=1, pings_per_vessel=6)
    points[column] = value
    path = tmp_path / "points.parquet"
    points.to_parquet(path, index=False)

    windows = extract_behavior_windows(path)
    assert windows["drift_angle_mean"].tolist() == [0.0]
    assert windows["drift_angle_max"].tolist() == [0.0]


def _write_track(path: Path, latitudes: list[float], step_s: int, order=None, npartitions: int = 1) -> Path:
    points = _make_synthetic_ais_points(n_vessels=1, pings_per_vessel=len(latitudes))
    start = pd.Timestamp("2024-05-01T10:00:00Z")
    points["timestamp_recv"] = [start + pd.Timedelta(seconds=i * step_s) for i in range(len(latitudes))]
    points["longitude"] = 4.0
    points["latitude"] = latitudes
    points["sog"] = 10.0
    if order is not None:
        points = points.iloc[order]
    dd.from_pandas(points, npartitions=npartitions, sort=False).to_parquet(path, write_index=False)
    return path


def test_window_endpoints_do_not_depend_on_row_order(tmp_path: Path):
    latitudes = [52.0 + 0.005 * i for i in range(6)]
    path = _write_track(tmp_path / "shuffled", latitudes, 60, order=[3, 5, 0, 4, 1, 2], npartitions=3)

    window = extract_behavior_windows(path).iloc[0]
    assert window["lat_start"] == pytest.approx(52.0)
    assert window["lat_end"] == pytest.approx(52.025)


def test_tortuosity_uses_the_observed_time_span(tmp_path: Path):
    # 30 minutes out and most of the way back at 10 knots: far from a straight line
    latitudes = [52.0, 52.04, 52.08, 52.12, 52.09, 52.06]
    path = _write_track(tmp_path / "back", latitudes, 360)

    window = extract_behavior_windows(path, window="60min").iloc[0]
    expected = haversine_np(4.0, 52.0, 4.0, 52.06) / (10.0 * 0.514444 * 1800.0)
    assert window["tortuosity"] == pytest.approx(expected)


def test_polygons_file_must_exist_and_is_reprojected(tmp_path: Path):
    points = _make_synthetic_ais_points(n_vessels=1, pings_per_vessel=6)
    path = tmp_path / "points.parquet"
    points.to_parquet(path, index=False)

    with pytest.raises(FileNotFoundError):
        extract_behavior_windows(path, polygons_file=tmp_path / "missing.geojson")

    anchorage = tmp_path / "anchorage.gpkg"
    area = gpd.GeoSeries([box(3.9, 51.9, 4.1, 52.1)], crs="EPSG:4326").to_crs("EPSG:3857")
    gpd.GeoDataFrame(geometry=area).to_file(anchorage)
    windows = extract_behavior_windows(path, polygons_file=anchorage)
    assert windows["in_anchorage_area"].tolist() == [1]


def _make_windows(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    windows = pd.DataFrame(rng.random((n, len(BEHAVIOR_FEATURE_COLS))), columns=BEHAVIOR_FEATURE_COLS)
    windows["lon_start"] = 4.0 + rng.random(n)
    windows["lat_start"] = 52.0 + rng.random(n)
    windows["lon_end"] = windows["lon_start"] + 0.01
    windows["lat_end"] = windows["lat_start"] + 0.01
    windows["shiptypeais"] = 70
    return windows


def test_model_from_precomputed_knn_transforms_large_data(tmp_path: Path):
    # UMAP only uses the precomputed graph from 4096 rows on
    path = tmp_path / "windows.parquet"
    _make_windows(4200).to_parquet(path, index=False)
    knn = compute_and_save_knn(path, tmp_path / "knn.npz", n_neighbors=16)
    model = tmp_path / "model.joblib"
    options = dict(cluster_method="agglomerative", n_clusters=3, plot=False)
    run_umap_behavior(path, tmp_path / "fit", knn_file=knn, save_model=model, **options)

    other = tmp_path / "other.parquet"
    _make_windows(50).to_parquet(other, index=False)
    assert len(run_umap_behavior(other, tmp_path / "apply", model_file=model, plot=False)) == 50


def test_knn_file_must_match_features_and_data(tmp_path: Path):
    path = tmp_path / "windows.parquet"
    windows = _make_windows(40)
    windows.to_parquet(path, index=False)
    knn = compute_and_save_knn(path, tmp_path / "knn.npz", n_neighbors=16)

    with pytest.raises(ValueError, match="different features"):
        run_umap_behavior(path, tmp_path / "out", knn_file=knn, include_vessel_type=False, plot=False)

    changed = tmp_path / "changed.parquet"
    windows.assign(sog_mean=windows["sog_mean"] + 1).to_parquet(changed, index=False)
    with pytest.raises(ValueError, match="different data"):
        run_umap_behavior(changed, tmp_path / "out", knn_file=knn, plot=False)


def test_lof_contamination_can_be_set_for_large_fits():
    assert _resolve_lof_contamination(0.015, 100_000, None) == 0.002
    assert _resolve_lof_contamination(0.015, 1_000, None) == 0.015
    assert _resolve_lof_contamination(0.015, 100_000, 0.05) == 0.05


def test_pointcloud_slices_share_one_frame(tmp_path: Path):
    def write(name: str, u1: list[float]) -> Path:
        frame = gpd.GeoDataFrame(
            {"umap_1": u1, "umap_2": [0.0, 0.0], "sog_mean": [5.0, 5.0], "anomaly_type": ["normal", "normal"]},
            geometry=gpd.points_from_xy([4.0, 4.1], [52.0, 52.1]),
            crs="EPSG:4326",
        )
        path = tmp_path / f"{name}.geoparquet"
        frame.to_parquet(path)
        return path

    slices = [write("a", [1.0, 2.0]), write("b", [1.0, 9.0])]
    first_points = []
    for path in slices:
        out = export_behavior_pointcloud(path, path.with_suffix(".las"), space="umap", reference_files=slices)
        first_points.append(struct.unpack_from("<3i", out.read_bytes(), 227))
        offset = struct.unpack_from("<3d", out.read_bytes(), 155)
        first_points[-1] = tuple(round(o + i * 1e-4, 3) for o, i in zip(offset, first_points[-1]))
    assert first_points[0] == first_points[1]


def test_align_rejects_unknown_vessel_column(tmp_path: Path):
    path = tmp_path / "windows.parquet"
    _make_windows(20).assign(mmsi_hash="v").to_parquet(path, index=False)
    with pytest.raises(ValueError, match="no vessel identifier column"):
        run_aligned_umap([path, path], tmp_path / "out", vessel_id_col="mmsi_hsah")


def test_extract_windows_passes_slurm_settings(tmp_path: Path, monkeypatch):
    path = tmp_path / "points.parquet"
    path.touch()
    calls = []
    monkeypatch.setattr("ais_colab.cli.commands.behavior.get_dask_client", lambda scheduler, **kwargs: calls.append(kwargs) or nullcontext())
    monkeypatch.setattr("ais_colab.cli.commands.behavior.run_extract_windows", lambda **kwargs: None)
    args = ["behavior", "extract-windows", str(path), "-o", str(tmp_path / "w.parquet"), "--queue", "genoa", "--interface", "eth0"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert (calls[0]["queue"], calls[0]["interface"]) == ("genoa", "eth0")
