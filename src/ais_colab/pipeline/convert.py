"""Conversion of raw AIS data to GeoParquet."""
import logging
import functools
import json
import shutil
import zipfile
from pathlib import Path
from typing import Optional
import dask.bag as db
import dask.dataframe as dd
import dask_geopandas
import geopandas as gpd
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from ais_colab.archive import is_encrypted_zip, find_zip_password, iter_zip_member_lines
from ais_colab.dask_utils import get_dask_client
from ais_colab.pipeline.cleaning import to_utc_datetime

logger = logging.getLogger(__name__)


def convert_to_gdf(df: pd.DataFrame) -> gpd.GeoDataFrame:
    """Convert WKB to GeoDataFrame, preserving all non-Shape columns."""
    if "Shape" not in df.columns:
        raise KeyError("Required column 'Shape' (WKB format) not found in DataFrame.")
    df_copy = df.copy()
    gs = gpd.GeoSeries.from_wkb(df_copy.pop("Shape"))
    gdf = gpd.GeoDataFrame(df_copy, geometry=gs, crs="EPSG:4269")
    return gdf


def run_wkb_conversion(input_file: Path, output_file: Path, partitions: int, scheduler: str):
    """
    Convert a WKB-based Parquet file (containing a 'Shape' WKB column)
    to a standard GeoParquet file.
    """
    with get_dask_client(scheduler):
        logger.info(f"Reading WKB Parquet from {input_file}...")
    
        ddf = dd.read_parquet(input_file, engine="pyarrow")
    
        if partitions:
            logger.info(f"Using first {partitions} partitions...")
            ddf = ddf.partitions[:partitions]

        # Convert to GeoDataFrame
        logger.info("Converting WKB to GeoDataFrame...")
        df_meta_copy = ddf._meta.copy()
        if "Shape" in df_meta_copy.columns:
            df_meta_copy = df_meta_copy.drop(columns=["Shape"])
        meta_gdf = gpd.GeoDataFrame(df_meta_copy, geometry=gpd.GeoSeries([], dtype="object"), crs="EPSG:4269")
        ddf_geo = ddf.map_partitions(convert_to_gdf, meta=meta_gdf)
        ddf_geo = dask_geopandas.from_dask_dataframe(ddf_geo, geometry="geometry")

        logger.info(f"Saving converted GeoParquet to {output_file}...")
        ddf_geo.to_parquet(output_file)
        logger.info("Done!")


def add_date_partitions(df: pd.DataFrame, time_col: str = "base_date_time") -> pd.DataFrame:
    """Add year/month/day string columns derived from time_col, for Hive-style partitioning on write."""
    df["year"] = df[time_col].dt.strftime("%Y")
    df["month"] = df[time_col].dt.strftime("%m")
    df["day"] = df[time_col].dt.strftime("%d")
    return df


def make_points(df: pd.DataFrame) -> gpd.GeoDataFrame:
    """Flat AIS DataFrame -> GeoDataFrame with Point geometry and year/month/day columns."""
    df['base_date_time'] = to_utc_datetime(df['base_date_time'], format='ISO8601')

    # Map standard AIS missing coordinate sentinels (91.0 / 181.0) to NaN
    # This generates POINT EMPTY geometries without discarding any raw rows
    df.loc[df['latitude'] == 91.0, 'latitude'] = np.nan
    df.loc[df['longitude'] == 181.0, 'longitude'] = np.nan

    geometry = gpd.points_from_xy(df['longitude'], df['latitude'])
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    return add_date_partitions(gdf)


def _write_gdf_partitioned(gdf: gpd.GeoDataFrame, output_file: Path, batch_idx: int) -> None:
    """Append one batch to a year=/month=/day= hive-partitioned GeoParquet directory."""
    for (year, month, day), group in gdf.groupby(["year", "month", "day"], sort=False):
        partition_dir = output_file / f"year={year}" / f"month={month}" / f"day={day}"
        partition_dir.mkdir(parents=True, exist_ok=True)
        group.drop(columns=["year", "month", "day"]).to_parquet(
            partition_dir / f"part-{batch_idx}.parquet"
        )


NDJSON_STREAM_BATCH_SIZE = 250_000
"""Rows per batch in run_ndjson_conversion_streaming. Sized to keep peak
memory (batch of dicts + DataFrame + GeoDataFrame all resident at once)
comfortably above ~300MB per batch, measured against realistic
"aggregated"-profile rows (the heaviest, with imo/name/callsign columns)."""


def _has_identification_block(row: dict) -> bool:
    """True if row carries the "aggregated" profile's data.identification block (see flatten_row)."""
    return isinstance(row.get('data', {}).get('identification'), dict)


def _flush_batch(batch: list, output_file: Path, batch_idx: int, progress: tqdm) -> int:
    """Write one batch to its hive partitions and report progress. Returns the next batch index."""
    _write_gdf_partitioned(make_points(pd.DataFrame(batch)), output_file, batch_idx)
    progress.set_postfix(batches_written=batch_idx + 1)
    return batch_idx + 1


def run_ndjson_conversion_streaming(input_file: Path, output_file: Path, password: str = None) -> None:
    """
    Convert NDJSON AIS data from a zip archive to GeoParquet without Dask.

    A zip's compressed (and possibly AES-encrypted) stream can't be split
    across Dask partitions, so `dask.bag.read_text` used to fall back to
    reading the whole decrypted archive into a single partition/worker's
    memory. This streams it through `7z e -so` (see iter_zip_member_lines)
    and writes fixed-size batches straight to the partitioned GeoParquet
    output, so memory use stays bounded by NDJSON_STREAM_BATCH_SIZE rather
    than the archive size, without ever materializing the decrypted archive
    on disk either. Relies on input rows being ordered by time, so each
    batch only ever touches a small, contiguous set of day partitions.
    """
    output_file.mkdir(parents=True, exist_ok=True)

    batch = []
    include_identification = None
    batch_idx = 0

    with tqdm(desc="Streaming NDJSON via 7z", unit=" rows", unit_scale=True) as progress:
        for line in iter_zip_member_lines(input_file, password=password):
            row = json.loads(line)
            if include_identification is None:
                include_identification = _has_identification_block(row)

            batch.append(flatten_row(row, include_identification=include_identification))
            progress.update(1)

            if len(batch) >= NDJSON_STREAM_BATCH_SIZE:
                batch_idx = _flush_batch(batch, output_file, batch_idx, progress)
                batch = []

        if batch:
            batch_idx = _flush_batch(batch, output_file, batch_idx, progress)
            batch_idx += 1
            progress.set_postfix(batches_written=batch_idx)


def unwrap_field(obj):
    if obj is None:
        return None
    if isinstance(obj, dict):
        if 'value' in obj:
            return obj['value']
        if 'code' in obj:
            return obj['code']
        return None
    return obj


def to_float(val):
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _dig(row, path):
    """Follow a dotted path of dict keys (e.g. 'data.casco.to_bow') and
    return the unwrapped {"value"|"code": ...} leaf, or None."""
    node = row
    for key in path.split('.'):
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return unwrap_field(node)


def _first(row, *paths):
    """First non-None value among candidate paths, in priority order.

    RWS delivers ndjson in (at least) two profiles: a flat one, where AIS
    fields are top-level siblings of track_id/timestamp, and an "aggregated"
    one, where they're nested under a top-level "data" key (and, for a few
    fields, nested further still). Listing both paths here is what lets
    flatten_row support either profile transparently.
    """
    for path in paths:
        value = _dig(row, path)
        if value is not None:
            return value
    return None


def flatten_row(row, include_identification: bool = False):
    """Flatten a single AIS ndjson record.

    include_identification: also extract imo/name/callsign from
    data.identification. Only meaningful for the "aggregated" profile, which
    is the only one that carries this block -- callers should detect the
    profile once per file and pass this consistently for every row, so the
    resulting dask bag has a uniform schema.
    """
    # Prefer the real AIS MMSI (present in the "aggregated" profile);
    # fall back to track_id for the flat profile, which has no mmsi field.
    mmsi = _first(row, 'mmsi', 'track_id')
    track_id = row.get('track_id')
    timestamp = row.get('timestamp')

    longitude = to_float(_first(row, 'longitude', 'data.longitude'))
    latitude = to_float(_first(row, 'latitude', 'data.latitude'))

    cog = to_float(_first(row, 'cog', 'data.cog'))
    sog = to_float(_first(row, 'sog', 'data.sog'))
    heading = to_float(_first(row, 'heading', 'data.heading'))

    beam = to_float(_first(row, 'beam', 'data.beam'))
    if beam is None:
        to_port = to_float(_dig(row, 'data.casco.to_port'))
        to_starboard = to_float(_dig(row, 'data.casco.to_starboard'))
        if to_port is not None and to_starboard is not None:
            beam = to_port + to_starboard

    length = to_float(_first(row, 'length', 'data.length'))
    if length is None:
        to_bow = to_float(_dig(row, 'data.casco.to_bow'))
        to_stern = to_float(_dig(row, 'data.casco.to_stern'))
        if to_bow is not None and to_stern is not None:
            length = to_bow + to_stern

    draught = to_float(_first(row, 'draught', 'data.draught', 'data.casco.draught'))

    status = _first(row, 'status', 'data.status')
    if status is not None:
        status = str(status)

    shiptypeAIS = _first(row, 'shiptypeAIS', 'data.shiptypeAIS', 'data.identification.shiptypeAIS')
    if shiptypeAIS is not None:
        shiptypeAIS = str(shiptypeAIS)

    result = {
        'mmsi': mmsi,
        'track_id': track_id,
        'base_date_time': timestamp,
        'longitude': longitude,
        'latitude': latitude,
        'cog': cog,
        'sog': sog,
        'heading': heading,
        'beam': beam,
        'length': length,
        'draught': draught,
        'status': status,
        'shiptypeAIS': shiptypeAIS
    }

    if include_identification:
        imo = _first(row, 'imo', 'data.identification.imo')
        if imo is not None:
            imo = str(imo)

        name = _first(row, 'name', 'data.identification.name')
        if isinstance(name, str):
            name = name.strip()

        callsign = _first(row, 'callsign', 'data.identification.callsign')
        if isinstance(callsign, str):
            callsign = callsign.strip()

        result['imo'] = imo
        result['name'] = name
        result['callsign'] = callsign

    return result


def _require_7z(input_file: Path) -> None:
    if shutil.which("7z") is None:
        raise RuntimeError(
            f"'{input_file}' is a zip archive, but the '7z' command-line tool "
            "is required to read it and was not found on PATH. Install p7zip "
            "(e.g. `brew install p7zip` or `apt install p7zip-full`) and retry."
        )


def _convert_zip_ndjson(input_file: Path, output_file: Path) -> None:
    """Route a zip (encrypted or plain) NDJSON input through the 7z-streaming path.

    A zip's compressed (and possibly AES-encrypted) stream can't be split
    across Dask partitions, so handing it to dask.bag.read_text forces the
    whole decrypted archive into one partition/worker's memory. Stream it
    through the `7z` CLI instead (see run_ndjson_conversion_streaming) --
    no Dask cluster needed here.
    """
    _require_7z(input_file)
    if is_encrypted_zip(input_file):
        logger.info(f"Detected AES-encrypted zip archive at {input_file}, streaming via 7z...")
        password = find_zip_password(input_file)
    else:
        logger.info(f"Detected zip archive at {input_file}, streaming via 7z...")
        password = None
    run_ndjson_conversion_streaming(input_file, output_file, password=password)


def run_ndjson_conversion(input_file: Path, output_file: Path, scheduler: str):
    """
    Convert NDJSON AIS data to standard flat GeoParquet.
    """
    if is_encrypted_zip(input_file) or zipfile.is_zipfile(input_file):
        _convert_zip_ndjson(input_file, output_file)
        return

    with get_dask_client(scheduler):
        logger.info(f"Reading NDJSON from {input_file} using Dask Bag...")
        text_bag = db.read_text(str(input_file), compression="infer", blocksize="64MB").filter(
            lambda line: line.strip()
        )

        # Peek at the first record to detect the "aggregated" profile
        # (nested under "data", carrying an identification block), so the
        # dataframe schema stays uniform across every row in this file.
        first_lines = text_bag.take(1)
        if not first_lines:
            raise ValueError(f"'{input_file}' contains no NDJSON records.")
        first_record = json.loads(first_lines[0])
        include_identification = _has_identification_block(first_record)

        bag = text_bag.map(json.loads).map(
            functools.partial(flatten_row, include_identification=include_identification)
        )

        # Meta schema for mapping to dataframe
        meta = {
            'mmsi': 'object',
            'track_id': 'object',
            'base_date_time': 'object',
            'longitude': 'float64',
            'latitude': 'float64',
            'cog': 'float64',
            'sog': 'float64',
            'heading': 'float64',
            'beam': 'float64',
            'length': 'float64',
            'draught': 'float64',
            'status': 'object',
            'shiptypeAIS': 'object'
        }
        if include_identification:
            meta['imo'] = 'object'
            meta['name'] = 'object'
            meta['callsign'] = 'object'

        logger.info("Converting Dask Bag to DataFrame...")
        ddf = bag.to_dataframe(meta=meta)

        # Convert to GeoDataFrame
        logger.info("Converting DataFrame to GeoDataFrame with Point geometry...")
        meta_gdf = gpd.GeoDataFrame(
            ddf._meta.assign(base_date_time=pd.to_datetime([])),
            geometry=gpd.GeoSeries([], dtype="object"),
            crs="EPSG:4326"
        )
        meta_gdf = add_date_partitions(meta_gdf)

        ddf_geo = ddf.map_partitions(make_points, meta=meta_gdf)
        ddf_geo = dask_geopandas.from_dask_dataframe(ddf_geo, geometry="geometry")

        # Make sure directory exists
        output_file.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving GeoParquet to {output_file}, partitioned by year/month/day...")
        ddf_geo.to_parquet(output_file, partition_on=["year", "month", "day"])
        logger.info("NDJSON conversion complete!")


def run_csv_conversion(
    input_file: Path,
    output_file: Path,
    scheduler: str = None,
    bbox: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
):
    """
    Convert CSV AIS data (standard or zipped) to standard flat GeoParquet.
    """
    with get_dask_client(scheduler):
        logger.info(f"Reading CSV from {input_file} using Dask DataFrame...")
        # Peek at header to auto-detect CSV flavor (Danish vs NOAA / Marine Cadastre)
        if input_file.suffix == ".zip":
            with zipfile.ZipFile(input_file, 'r') as z:
                first_member = z.namelist()[0]
                with z.open(first_member) as f:
                    header_line = f.readline().decode('utf-8', errors='ignore')
        else:
            with open(input_file, "r", encoding="utf-8", errors="ignore") as f:
                header_line = f.readline()

        header_lower = header_line.lower()
        is_noaa = ("base_date_time" in header_lower) or ("vessel_type" in header_lower)

        if is_noaa:
            needed_src_cols = [
                'mmsi', 'base_date_time', 'latitude', 'longitude', 'sog', 'cog',
                'heading', 'vessel_name', 'imo', 'call_sign', 'vessel_type',
                'status', 'length', 'width', 'draft', 'cargo'
            ]
            dtype_spec = {
                'mmsi': 'int64',
                'base_date_time': 'object',
                'latitude': 'float64',
                'longitude': 'float64',
                'sog': 'float64',
                'cog': 'float64',
                'heading': 'float64',
                'status': 'object',
                'length': 'float64',
                'width': 'float64',
                'draft': 'float64',
                'cargo': 'object',
                'vessel_name': 'object',
                'imo': 'object',
                'call_sign': 'object',
                'vessel_type': 'object',
            }
            rename_map = {
                'width': 'beam',
                'draft': 'draught',
                'vessel_type': 'shiptypeAIS',
                'vessel_name': 'name',
                'imo': 'imo',
                'call_sign': 'callsign',
                'cargo': 'cargo',
            }
            date_format = None
        else:
            # Standard Danish AIS CSV files
            needed_src_cols = [
                '# Timestamp', 'MMSI', 'Latitude', 'Longitude', 'SOG', 'COG', 
                'Heading', 'Width', 'Length', 'Draught', 'Navigational status', 'Ship type'
            ]
            dtype_spec = {
                '# Timestamp': 'object',
                'MMSI': 'int64',
                'Latitude': 'float64',
                'Longitude': 'float64',
                'SOG': 'float64',
                'COG': 'float64',
                'Heading': 'float64',
                'Width': 'float64',
                'Length': 'float64',
                'Draught': 'float64',
                'Navigational status': 'object',
                'Ship type': 'object'
            }
            rename_map = {
                '# Timestamp': 'base_date_time',
                'MMSI': 'mmsi',
                'Latitude': 'latitude',
                'Longitude': 'longitude',
                'SOG': 'sog',
                'COG': 'cog',
                'Heading': 'heading',
                'Width': 'beam',
                'Length': 'length',
                'Draught': 'draught',
                'Navigational status': 'status',
                'Ship type': 'shiptypeAIS'
            }
            date_format = "%d/%m/%Y %H:%M:%S"

        df = dd.read_csv(
            input_file,
            compression="zip" if input_file.suffix == ".zip" else None,
            blocksize=None if input_file.suffix == ".zip" else "64MB",
            usecols=needed_src_cols,
            dtype=dtype_spec,
        )
    
        df = df.rename(columns=rename_map)
    
        if is_noaa:
            needed_cols = [
                'mmsi', 'base_date_time', 'longitude', 'latitude', 'cog', 'sog', 
                'heading', 'beam', 'length', 'draught', 'status', 'shiptypeAIS',
                'name', 'imo', 'callsign', 'cargo'
            ]
        else:
            needed_cols = [
                'mmsi', 'base_date_time', 'longitude', 'latitude', 'cog', 'sog', 
                'heading', 'beam', 'length', 'draught', 'status', 'shiptypeAIS'
            ]
        df = df[needed_cols]

        if bbox:
            parts = [float(x.strip()) for x in bbox.split(",")]
            if len(parts) != 4:
                raise ValueError(f"Invalid bbox format '{bbox}'. Expected 4 comma-separated values: min_lon,min_lat,max_lon,max_lat")
            min_lon, min_lat, max_lon, max_lat = parts
            logger.info(f"Filtering coordinates within bounding box [{min_lon}, {min_lat}, {max_lon}, {max_lat}]...")
            df = df[
                (df['longitude'] >= min_lon) & (df['longitude'] <= max_lon) &
                (df['latitude'] >= min_lat) & (df['latitude'] <= max_lat)
            ]

        if start_time:
            logger.info(f"Filtering records >= start_time '{start_time}'...")
            df = df[df['base_date_time'] >= str(start_time)]
        if end_time:
            logger.info(f"Filtering records < end_time '{end_time}'...")
            df = df[df['base_date_time'] < str(end_time)]

        logger.info("Converting DataFrame to GeoDataFrame with Point geometry...")
        def make_points(df):
            df['base_date_time'] = to_utc_datetime(df['base_date_time'], format=date_format)
        
            # Map standard AIS missing coordinate sentinels (91.0 / 181.0) to NaN
            # This generates POINT EMPTY geometries without discarding any raw rows
            df.loc[df['latitude'] == 91.0, 'latitude'] = np.nan
            df.loc[df['longitude'] == 181.0, 'longitude'] = np.nan
        
            geometry = gpd.points_from_xy(df['longitude'], df['latitude'])
            gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
            return add_date_partitions(gdf)

        meta_df = pd.DataFrame(columns=needed_cols)
        meta_df = meta_df.astype({
            'mmsi': 'int64',
            'base_date_time': 'datetime64[ns]',
            'longitude': 'float64',
            'latitude': 'float64',
            'cog': 'float64',
            'sog': 'float64',
            'heading': 'float64',
            'beam': 'float64',
            'length': 'float64',
            'draught': 'float64',
            'status': 'object',
            'shiptypeAIS': 'object'
        })
        meta_gdf = gpd.GeoDataFrame(meta_df, geometry=gpd.GeoSeries([], dtype="object"), crs="EPSG:4326")
        meta_gdf = add_date_partitions(meta_gdf)

        ddf_geo = df.map_partitions(make_points, meta=meta_gdf)
        ddf_geo = dask_geopandas.from_dask_dataframe(ddf_geo, geometry="geometry")

        output_file.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving GeoParquet to {output_file}, partitioned by year/month/day...")
        ddf_geo.to_parquet(output_file, partition_on=["year", "month", "day"])
        logger.info("CSV conversion complete!")
