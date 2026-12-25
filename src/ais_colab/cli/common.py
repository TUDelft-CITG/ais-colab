"""Helpers shared by the command modules."""
from pathlib import Path


def _default_output_path(input_path: Path, suffix: str) -> Path:
    stem = input_path.name
    # Strip common suffixes sequentially (e.g., .csv.zip -> .csv -> base) using pathlib
    while True:
        ext = Path(stem).suffix
        if ext.lower() in {".zip", ".7z", ".csv", ".ndjson", ".parquet", ".geoparquet"}:
            stem = stem[:-len(ext)]
        else:
            break
    # Strip trailing trajectory processing suffixes to avoid accumulation
    for s in ["-trajectorized", "-lines", "-segments", "-cleaned"]:
        if stem.endswith(s):
            stem = stem[:-len(s)]
    return input_path.with_name(f"{stem}{suffix}")
