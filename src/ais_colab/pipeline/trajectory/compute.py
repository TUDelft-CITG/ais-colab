"""Trajectory computation from and to files."""
import logging
from pathlib import Path
from typing import Optional
import dask_geopandas
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString
from ais_colab.data_loader import detect_hive_partitioning
from ais_colab.vector_io import write_vector
from ais_colab.pipeline.trajectory.segmentation import filter_speed_outliers, trajectorize_dataframe, DEFAULT_OUTLIER_V_MAX, DEFAULT_OUTLIER_D_MIN
from ais_colab.pipeline.vessels import build_vessel_mapping, get_vessel_group
from ais_colab.pipeline.cleaning import clean_sog, normalize_to_epoch, strip_tz_and_epoch_seconds, to_utc_datetime

logger = logging.getLogger(__name__)


def run_linestring_generation(
    input_file: Path,
    output_file: Path,
    vessel_codes_json: Path = None,
    time_col: Optional[str] = None,
    vessel_id_col: Optional[str] = None,
):
    """
    Aggregate point pings from trajectorized parquet into LineString GeoParquet with optional vessel codes config.
    """
    logger.info(f"Loading trajectorized points from {input_file}...")
    gdf = gpd.read_parquet(input_file)
    
    # Auto-detect time and vessel columns if not explicitly passed via CLI.
    # Explanation of next((c for c in candidates if c in columns), None):
    # 1. (c for c in candidates if c in columns) is a lazy generator expression.
    # 2. next(..., None) retrieves the first matching candidate in priority order
    #    and short-circuits immediately without checking remaining candidates.
    # 3. If no candidate matches, the default value None is returned safely.
    time_col = time_col or next((c for c in ['base_date_time', 'timestamp', 'timestamp_recv'] if c in gdf.columns), None)
    vessel_col = vessel_id_col or next((c for c in ['mmsi', 'track_id', 'mmsi_hash'] if c in gdf.columns), None)
    if not time_col or not vessel_col:
        raise KeyError(
            f"Could not find time column or vessel ID column in dataset schema.\n"
            f"Available columns: {list(gdf.columns)}\n"
            f"Hint: Specify them explicitly using --time-col and --vessel-id-col."
        )

    logger.info("Sorting data chronologically per trip...")
    gdf = gdf.sort_values(by=['trip_id', time_col])
    
    logger.info("Aggregating points to linestrings...")
    grouped = gdf.groupby('trip_id')
    
    mmsis = grouped[vessel_col].first()
    start_times = grouped[time_col].min()
    end_times = grouped[time_col].max()
    shiptype_col = next((c for c in ['shiptypeAIS', 'shiptypeais', 'VesselType', 'vessel_type'] if c in gdf.columns), None)
    vessel_types = grouped[shiptype_col].first() if shiptype_col else np.nan
    lengths = grouped['length'].first() if 'length' in gdf.columns else np.nan
    widths = grouped['beam'].first() if 'beam' in gdf.columns else np.nan
    draft_col = next((c for c in ['draught', 'draft'] if c in gdf.columns), None)
    drafts = grouped[draft_col].first() if draft_col else np.nan
    
    geoms = []
    valid_trip_ids = []
    
    for trip_id, group in grouped:
        if len(group) < 2:
            continue
            
        coords = np.column_stack((group['longitude'].values, group['latitude'].values))
        # Remove consecutive duplicate coordinates
        mask = np.ones(len(coords), dtype=bool)
        mask[1:] = np.any(coords[1:] != coords[:-1], axis=1)
        clean_coords = coords[mask]
        
        if len(clean_coords) < 2:
            continue
            
        line = LineString(clean_coords)
        geoms.append(line)
        valid_trip_ids.append(trip_id)
        
    logger.info(f"Created {len(geoms)} valid linestrings out of {len(grouped)} trips.")
    
    df_attrs = pd.DataFrame({
        'MMSI': mmsis.loc[valid_trip_ids].values,
        'TrackStartTime': start_times.loc[valid_trip_ids].values,
        'TrackEndTime': end_times.loc[valid_trip_ids].values,
        'VesselType': vessel_types.loc[valid_trip_ids].values if hasattr(vessel_types, 'loc') else [vessel_types]*len(valid_trip_ids),
        'Length': lengths.loc[valid_trip_ids].values if hasattr(lengths, 'loc') else [lengths]*len(valid_trip_ids),
        'Width': widths.loc[valid_trip_ids].values if hasattr(widths, 'loc') else [widths]*len(valid_trip_ids),
        'Draft': drafts.loc[valid_trip_ids].values if hasattr(drafts, 'loc') else [drafts]*len(valid_trip_ids),
    }, index=valid_trip_ids)
    
    durations = (df_attrs['TrackEndTime'] - df_attrs['TrackStartTime']).dt.total_seconds() / 60.0
    df_attrs['DurationMinutes'] = durations.round().astype(int)
    
    vessel_mapping = build_vessel_mapping(vessel_codes_json)
    df_attrs['VesselGroup'] = df_attrs['VesselType'].apply(lambda st: get_vessel_group(st, vessel_mapping))
    
    gdf_lines = gpd.GeoDataFrame(df_attrs, geometry=geoms, crs="EPSG:4326")
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving GeoParquet to: {output_file}...")
    gdf_lines.to_parquet(output_file)
    
    logger.info("Line generation complete!")


def run_outlier_filtering(input_file: Path, output_file: Path, v_max: float = None, d_min: float = None):
    """
    Drop speed-implausible position outliers per vessel from a preprocessed point
    dataset, using a vectorized re-implementation of movingpandas.OutlierCleaner
    with a joint speed-and-distance gate: a point is dropped only if its jump from
    the last kept point exceeds both v_max (m/s) and d_min (meters).
    """
    v_max = DEFAULT_OUTLIER_V_MAX if v_max is None else v_max
    d_min = DEFAULT_OUTLIER_D_MIN if d_min is None else d_min

    logger.info(f"Loading points from {input_file}...")
    gdf = gpd.read_parquet(input_file)

    time_col = 'base_date_time' if 'base_date_time' in gdf.columns else ('timestamp' if 'timestamp' in gdf.columns else None)
    vessel_col = 'mmsi' if 'mmsi' in gdf.columns else ('track_id' if 'track_id' in gdf.columns else None)
    if not time_col or not vessel_col:
        raise KeyError(f"Could not find time column or vessel ID column in dataset schema. Available columns: {list(gdf.columns)}")

    logger.info("Sorting data chronologically per vessel...")
    gdf = gdf.sort_values(by=[vessel_col, time_col]).reset_index(drop=True)

    lon_all = gdf['longitude'].values
    lat_all = gdf['latitude'].values
    t_all = strip_tz_and_epoch_seconds(gdf[time_col])
    keep_mask = np.ones(len(gdf), dtype=bool)

    logger.info(f"Detecting speed-implausible position outliers per vessel (v_max={v_max} m/s, d_min={d_min} m)...")
    for _, group in gdf.groupby(vessel_col, sort=False):
        pos = group.index.values
        if len(pos) < 2:
            continue
        lon, lat, t = lon_all[pos], lat_all[pos], t_all[pos]
        mask = filter_speed_outliers(lon, lat, t, v_max=v_max, d_min=d_min)
        if not mask.all():
            keep_mask[pos[~mask]] = False

    n_dropped = int((~keep_mask).sum())
    logger.info(f"Dropped {n_dropped} outlier point(s) out of {len(gdf)}.")
    gdf_clean = gdf[keep_mask]

    output_file.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving cleaned points to {output_file}...")
    gdf_clean.to_parquet(output_file)
    logger.info("Outlier filtering complete!")


def run_segment_generation(
    input_file: Path,
    output_file: Path,
    sog_raw_units: bool,
    epoch_time: bool = False,
    vessel_codes_json: Path = None,
    metric_crs: Optional[str] = None,
    max_segment_duration_s: float = 1800.0,
    time_col: Optional[str] = None,
    vessel_id_col: Optional[str] = None,
):
    """
    Generate point-pair line segments from trajectorized point dataset,
    with option to use epoch-normalized timestamps and project to a metric CRS.
    """
    logger.info(f"Loading trajectorized points from {input_file}...")
    gdf = gpd.read_parquet(input_file)
    
    # Auto-detect time and vessel columns if not explicitly passed via CLI.
    # Explanation of next((c for c in candidates if c in columns), None):
    # 1. (c for c in candidates if c in columns) is a lazy generator expression.
    # 2. next(..., None) retrieves the first matching candidate in priority order
    #    and short-circuits immediately without checking remaining candidates.
    # 3. If no candidate matches, the default value None is returned safely.
    time_col = time_col or next((c for c in ['base_date_time', 'timestamp', 'timestamp_recv'] if c in gdf.columns), None)
    vessel_col = vessel_id_col or next((c for c in ['mmsi', 'track_id', 'mmsi_hash'] if c in gdf.columns), None)
    if not time_col or not vessel_col:
        raise KeyError(
            f"Could not find time column or vessel ID column in dataset schema.\n"
            f"Available columns: {list(gdf.columns)}\n"
            f"Hint: Specify them explicitly using --time-col and --vessel-id-col."
        )

    logger.info("Sorting data chronologically per trip...")
    gdf = gdf.sort_values(by=['trip_id', time_col])
    
    if epoch_time:
        logger.info("Calculating trip start times and epoch-normalized timestamps...")
        gdf = normalize_to_epoch(gdf, time_col)
        
    # Decompose into 2-point Line Segments (Pairs)
    logger.info("Generating point-pair line segments...")
    shifted = gdf.groupby('trip_id').shift(-1)
    mask = shifted[time_col].notna()
    p1 = gdf[mask]
    p2 = shifted[mask]
    
    x1 = p1['longitude'].values
    y1 = p1['latitude'].values
    x2 = p2['longitude'].values
    y2 = p2['latitude'].values

    coords = np.column_stack([x1, y1, x2, y2]).reshape(-1, 2, 2)
    logger.info("Creating LineString geometries...")
    geoms = shapely.linestrings(coords)

    # Find vessel type column (handle case variations like shiptypeAIS vs shiptypeais)
    shiptype_col = next((c for c in ['shiptypeAIS', 'shiptypeais', 'VesselType', 'vessel_type'] if c in p1.columns), None)
    if not shiptype_col:
        raise KeyError(
            "Expected a vessel type column ('shiptypeAIS' or 'shiptypeais') for vessel-group classification; "
            f"not found in dataset schema. Available columns: {list(p1.columns)}"
        )
    vessel_mapping = build_vessel_mapping(vessel_codes_json)
    vessel_groups = pd.Series(p1[shiptype_col].values).apply(lambda st: get_vessel_group(st, vessel_mapping)).values

    draft_col = next((c for c in ['draught', 'draft'] if c in p1.columns), None)
    df_segments = pd.DataFrame({
        'MMSI': p1[vessel_col].values,
        'trip_id': p1['trip_id'].values,
        'VesselType': p1[shiptype_col].values,
        'VesselGroup': vessel_groups,
        'Length': p1['length'].values if 'length' in p1.columns else np.nan,
        'Width': p1['beam'].values if 'beam' in p1.columns else np.nan,
        'Draft': p1[draft_col].values if draft_col else np.nan,
        'segment_start_time': to_utc_datetime(p1[time_col]).values,
        'segment_end_time': to_utc_datetime(p2[time_col]).values,
        'speed_mps': p1['speed_mps'].values if 'speed_mps' in p1.columns else np.nan,
        'acceleration_mps2': p1['acceleration_mps2'].values if 'acceleration_mps2' in p1.columns else np.nan,
    })

    # Extract and clean SOG variable
    if 'sog' not in p1.columns:
        raise KeyError(f"Expected a 'sog' column in the trajectorized dataset. Available columns: {list(p1.columns)}")
    df_segments['sog'] = clean_sog(p1['sog'].values, raw_units=sog_raw_units)

    df_segments['segment_duration_s'] = (df_segments['segment_end_time'] - df_segments['segment_start_time']).dt.total_seconds()
    if max_segment_duration_s is not None:
        valid_dur = (df_segments['segment_duration_s'] <= max_segment_duration_s) & (df_segments['segment_duration_s'] >= 0)
        n_dropped = int((~valid_dur).sum())
        if n_dropped > 0:
            logger.info(f"Filtered out {n_dropped:,} segments with tracking gaps > {max_segment_duration_s}s.")
            df_segments = df_segments[valid_dur].reset_index(drop=True)
            geoms = geoms[valid_dur.values]

    gdf_segments = gpd.GeoDataFrame(df_segments, geometry=geoms, crs="EPSG:4326")
    
    if metric_crs:
        logger.info(f"Projecting segments to metric CRS ({metric_crs})...")
        gdf_segments = gdf_segments.to_crs(metric_crs)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving segments to: {output_file}...")
    write_vector(gdf_segments, output_file)
    logger.info("Segment generation complete!")


class TrajectoryInputError(ValueError):
    """The input of a trajectory computation is not usable."""


def run_trajectory_computation(
    input_file: Path,
    output_file: Path,
    vessel_id_col: str = "mmsi",
    time_col: str = "base_date_time",
    x_col: str = "longitude",
    y_col: str = "latitude",
    shuffle_backend: str = "disk",
    n_partitions: int = 128,
    input_crs: str = "EPSG:4326",
    gap_threshold_hours: float = 1.0,
    partition_method: str = "vessel",
    hilbert_p: int = 16,
    epoch_time: bool = False,
    exclude_moored: bool = False,
    status_col: str = "status",
) -> None:
    """
    Segment the points of a GeoParquet dataset into trips, add kinematic features
    and write the result to GeoParquet. Uses the active Dask scheduler.
    """
    logger.info(f"Reading input from {input_file}...")
    read_kwargs = {
        "gather_spatial_partitions": False,
        "calculate_divisions": False,
        "split_row_groups": 250,
    }
    partitioning = detect_hive_partitioning(Path(input_file))
    if partitioning is not None:
        read_kwargs["dataset"] = {"partitioning": partitioning}

    try:
        ddf = dask_geopandas.read_parquet(input_file, **read_kwargs)
    except Exception as exc:
        raise TrajectoryInputError(
            f"Input {input_file} must be a GeoParquet dataset readable by dask_geopandas."
        ) from exc

    if not isinstance(ddf, dask_geopandas.GeoDataFrame):
        raise TrajectoryInputError(
            f"Input {input_file} must be a GeoParquet dataset readable by dask_geopandas."
        )

    # Standardize geometry column name to 'geometry' if a different name (e.g. 'geom') was used
    if hasattr(ddf, "geometry") and ddf.geometry.name != "geometry":
        ddf = ddf.rename_geometry("geometry")

    # Drop empty coordinates immediately so they don't distort spatial partitioning/Hilbert divisions
    ddf = ddf.dropna(subset=[x_col, y_col])

    if exclude_moored:
        if status_col not in ddf.columns:
            raise TrajectoryInputError(
                f"--exclude-moored requires a '{status_col}' column, which was not found in the input."
            )
        logger.info(f"Excluding moored points (status column '{status_col}' == '5')...")
        ddf = ddf[ddf[status_col].astype(str) != "5"]

    # Run pipeline
    res_ddf = trajectorize_dataframe(
        ddf=ddf,
        vessel_id_col=vessel_id_col,
        time_col=time_col,
        x_col=x_col,
        y_col=y_col,
        gap_threshold_hours=gap_threshold_hours,
        shuffle_backend=shuffle_backend,
        n_partitions=n_partitions,
        input_crs=input_crs,
        partition_method=partition_method,
        hilbert_p=hilbert_p,
        dataset_path=input_file
    )

    if epoch_time:
        logger.info("Normalizing timestamps to epoch-relative (start at 1970-01-01)...")
        res_ddf = res_ddf.map_partitions(normalize_to_epoch, time_col=time_col, meta=res_ddf._meta)

    logger.info(f"Saving trajectorized dataset to {output_file}...")
    res_ddf = res_ddf.reset_index(drop=True)
    res_ddf.to_parquet(output_file, overwrite=True)
    logger.info("Trajectorization complete!")
