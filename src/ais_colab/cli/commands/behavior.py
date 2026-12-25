"""Behavioral analysis commands."""
from pathlib import Path

import click

from ais_colab.pipeline.behavior.core import compute_and_save_knn, run_aligned_umap, run_extract_windows, run_umap_behavior
from ais_colab.dask_utils import get_dask_client
from ais_colab.pipeline.behavior.pointcloud import export_behavior_pointcloud

@click.group()
def behavior():
    """
    Behavioral window extraction, UMAP clustering, and anomaly detection commands.
    """
    pass


@behavior.command(name="extract-windows")
@click.argument(
    "input-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    required=True,
    help="Output Parquet file for extracted behavioral window features.",
)
@click.option(
    "--scheduler",
    type=str,
    default=None,
    help="Address of the Dask scheduler (e.g., tcp://127.0.0.1:8786). If None, starts a local or Slurm cluster.",
)
@click.option(
    "--cluster-type",
    type=click.Choice(["local", "slurm"]),
    default="local",
    help="Dask cluster type when --scheduler is not set (default: local).",
)
@click.option(
    "--n-workers",
    type=int,
    default=4,
    help="Number of Slurm worker jobs when --cluster-type=slurm (default: 4).",
)
@click.option(
    "--cores-per-worker",
    type=int,
    default=16,
    help="Cores per Slurm worker job (default: 16).",
)
@click.option(
    "--memory-per-worker",
    type=str,
    default="28GB",
    help="Memory per Slurm worker job (default: 28GB).",
)
@click.option(
    "--walltime",
    type=str,
    default="01:00:00",
    help="Walltime for Slurm worker jobs (default: 01:00:00).",
)
@click.option(
    "--queue",
    type=str,
    default="rome",
    help="Slurm partition when --cluster-type=slurm (default: rome).",
)
@click.option(
    "--interface",
    type=str,
    default="ib0",
    help="Network interface for Slurm workers (default: ib0).",
)
@click.option(
    "--polygons-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional path to anchorage areas GeoJSON/GeoPackage.",
)
@click.option(
    "--window",
    type=str,
    default="10min",
    help="Time window for behavioral aggregation (default: 10min).",
)
@click.option(
    "--min-pings",
    type=int,
    default=5,
    help="Minimum pings per window (default: 5).",
)
@click.option(
    "--vessel-id-col",
    type=str,
    default="mmsi_hash",
    help="Vessel identifier column name (default: mmsi_hash).",
)
@click.option(
    "--time-col",
    type=str,
    default="timestamp_recv",
    help="Timestamp column name (default: timestamp_recv).",
)
def behavior_extract_windows(
    input_file,
    output_file,
    scheduler,
    cluster_type,
    n_workers,
    cores_per_worker,
    memory_per_worker,
    walltime,
    queue,
    interface,
    polygons_file,
    window,
    min_pings,
    vessel_id_col,
    time_col,
):
    """
    Extract 10-minute behavioral window features from trajectorized AIS Parquet.
    """
    with get_dask_client(
        scheduler,
        cluster_type=cluster_type,
        n_workers=n_workers,
        cores_per_worker=cores_per_worker,
        memory_per_worker=memory_per_worker,
        walltime=walltime,
        queue=queue,
        interface=interface,
    ):
        run_extract_windows(
            input_file=input_file,
            output_file=output_file,
            polygons_file=polygons_file,
            window=window,
            min_pings=min_pings,
            vessel_id_col=vessel_id_col,
            time_col=time_col,
        )


@behavior.command(name="compute-knn")
@click.argument(
    "windows-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    required=True,
    help="Output .npz file for precomputed KNN indices and distances.",
)
@click.option(
    "--n-neighbors",
    type=int,
    default=50,
    help="Number of nearest neighbors to precompute (default: 50).",
)
@click.option(
    "--compatibility-layout/--no-compatibility-layout",
    default=False,
    help="Use legacy UMAP 0.5.x KNN backend (default: False).",
)
@click.option(
    "--include-vessel-type/--no-include-vessel-type",
    default=True,
    help="Include vessel group features; must match the `umap` run (default: True).",
)
def behavior_compute_knn(windows_file, output_file, n_neighbors, compatibility_layout, include_vessel_type):
    """
    Precompute and store the k-nearest-neighbor graph for UMAP.
    """
    compute_and_save_knn(
        windows_file=windows_file,
        output_file=output_file,
        n_neighbors=n_neighbors,
        compatibility_layout=compatibility_layout,
        include_vessel_type=include_vessel_type,
    )


@behavior.command(name="umap")
@click.argument(
    "windows-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    default=Path("output/umap"),
    help="Directory to save output GeoParquet and dashboard figure.",
)
@click.option(
    "--polygons-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional path to anchorage areas GeoJSON/GeoPackage for map plotting.",
)
@click.option(
    "--cluster-method",
    type=click.Choice(["hdbscan", "agglomerative"]),
    default="hdbscan",
    help="Hierarchical clustering method (default: hdbscan).",
)
@click.option(
    "--n-clusters",
    type=int,
    default=8,
    help="Number of clusters for agglomerative clustering (default: 8).",
)
@click.option(
    "--contamination",
    type=float,
    default=0.015,
    help="Contamination fraction for IsolationForest and LOF (default: 0.015).",
)
@click.option(
    "--lof-contamination",
    type=float,
    default=None,
    help="Contamination for LOF. Default: --contamination, capped at 0.002 when fitting on more than 50000 windows.",
)
@click.option(
    "--fit-sample-size",
    type=int,
    default=100_000,
    help="Subsample size for fitting UMAP/clustering/LOF/IsolationForest before batched transform (default: 100000).",
)
@click.option(
    "--compatibility-layout/--no-compatibility-layout",
    default=False,
    help="Use legacy UMAP 0.5.x layout pipeline instead of UMAP 0.6+ recursive/Adam pipeline (default: False).",
)
@click.option(
    "--by-vessel-category/--no-by-vessel-category",
    default=True,
    help="Fit global anomaly detection (IsolationForest) per Marine Cadastre vessel group (default: True).",
)
@click.option(
    "--include-vessel-type/--no-include-vessel-type",
    default=True,
    help="Include one-hot Marine Cadastre vessel group features in UMAP embedding so behavior is conditional on ship type (default: True).",
)
@click.option(
    "--knn-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional precomputed KNN .npz file from `behavior compute-knn`.",
)
@click.option(
    "--save-model",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional path to save fitted UMAP/clustering/anomaly model (.joblib) for transforming other months.",
)
@click.option(
    "--model-file",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional path to a saved .joblib model to transform windows without re-fitting.",
)
@click.option(
    "--no-plot",
    is_flag=True,
    default=False,
    help="Skip generating the 4-panel PNG dashboard.",
)
def behavior_umap(
    windows_file,
    output_dir,
    polygons_file,
    cluster_method,
    n_clusters,
    contamination,
    lof_contamination,
    fit_sample_size,
    compatibility_layout,
    by_vessel_category,
    include_vessel_type,
    knn_file,
    save_model,
    model_file,
    no_plot,
):
    """
    Run UMAP behavioral clustering and anomaly detection on extracted windows.
    """
    run_umap_behavior(
        windows_file=windows_file,
        output_dir=output_dir,
        polygons_file=polygons_file,
        cluster_method=cluster_method,
        n_clusters=n_clusters,
        contamination=contamination,
        lof_contamination=lof_contamination,
        fit_sample_size=fit_sample_size,
        compatibility_layout=compatibility_layout,
        by_vessel_category=by_vessel_category,
        include_vessel_type=include_vessel_type,
        knn_file=knn_file,
        save_model=save_model,
        model_file=model_file,
        plot=not no_plot,
    )


@behavior.command(name="align")
@click.argument(
    "windows-files",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    required=True,
    help="Directory to save aligned per-slice GeoParquet embeddings.",
)
@click.option(
    "--vessel-id-col",
    type=str,
    default="mmsi_hash",
    help="Vessel identifier column used to link slices across time (default: mmsi_hash).",
)
@click.option(
    "--sample-per-slice",
    type=int,
    default=50_000,
    help="Maximum windows sampled per time slice (default: 50000).",
)
@click.option(
    "--alignment-regularisation",
    type=float,
    default=0.01,
    help="AlignedUMAP regularization strength across adjacent time slices (default: 0.01).",
)
@click.option(
    "--alignment-window-size",
    type=int,
    default=3,
    help="AlignedUMAP temporal alignment window size (default: 3).",
)
def behavior_align(
    windows_files,
    output_dir,
    vessel_id_col,
    sample_per_slice,
    alignment_regularisation,
    alignment_window_size,
):
    """
    Jointly embed time-ordered behavioral window slices using AlignedUMAP.
    """
    run_aligned_umap(
        windows_files=list(windows_files),
        output_dir=output_dir,
        vessel_id_col=vessel_id_col,
        sample_per_slice=sample_per_slice,
        alignment_regularisation=alignment_regularisation,
        alignment_window_size=alignment_window_size,
    )


@behavior.command(name="export-pointcloud")
@click.argument(
    "input-file",
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    required=True,
    help="Output point cloud file (.las or .ply).",
)
@click.option(
    "--space",
    type=click.Choice(["geo", "umap"]),
    default="geo",
    help="Coordinate space: 'geo' (geographic km + SOG z) or 'umap' (normalized UMAP + SOG z).",
)
@click.option(
    "--color-by",
    type=click.Choice(["anomaly", "cluster", "sog"]),
    default="anomaly",
    help="Color points by anomaly_type, cluster, or sog (default: anomaly).",
)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["las", "ply"]),
    default=None,
    help="Override output format (inferred from extension by default).",
)
@click.option(
    "--reference-file",
    "reference_files",
    type=click.Path(exists=True, path_type=Path),
    multiple=True,
    help="File(s) that set center and scale; repeat with all slices of an animation (default: the input file).",
)
def behavior_export_pointcloud(input_file, output_file, space, color_by, fmt, reference_files):
    """
    Export UMAP behavioral GeoParquet to LAS 1.2 or 3D Gaussian Splat PLY (for Blender 5.3+).
    """
    export_behavior_pointcloud(
        input_file=input_file,
        output_file=output_file,
        space=space,
        color_by=color_by,
        fmt=fmt,
        reference_files=list(reference_files),
    )
