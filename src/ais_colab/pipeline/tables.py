"""Small helpers for the event and result tables of the pipeline."""
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ais_colab.pipeline.cleaning import to_utc_datetime


def require_columns(df: pd.DataFrame, columns: list, label: str, complete: bool = False) -> None:
    """Raise if columns are absent or, with complete, have missing values."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{label} is missing required column(s) {missing}. Available: {list(df.columns)}")
    if complete and df[columns].isna().any().any():
        raise ValueError(f"{label} has missing values in {columns}.")


def utc_nanoseconds(times: pd.Series) -> pd.Series:
    """Times as naive UTC in one resolution, so that they can be merged and compared."""
    converted = to_utc_datetime(times).astype("datetime64[ns]")
    return converted


def write_with_attributes(table: pd.DataFrame, path: Path, attributes: dict) -> None:
    """Write Parquet with the variable attributes as field metadata."""
    arrow = pa.Table.from_pandas(table, preserve_index=False)
    fields = [field.with_metadata(attributes.get(field.name, {})) for field in arrow.schema]
    arrow = arrow.cast(pa.schema(fields, metadata=arrow.schema.metadata))
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(arrow, path)
