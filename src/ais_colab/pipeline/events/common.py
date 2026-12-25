import logging
import geopandas as gpd

logger = logging.getLogger(__name__)

SEGMENT_VESSEL_COLS = [
    'MMSI', 'trip_id', 'VesselType', 'VesselGroup', 'Length', 'Width', 'Draft', 'sog', 'speed_mps'
]


def _require_columns(gdf: gpd.GeoDataFrame, columns: list, label: str) -> None:
    missing = [c for c in columns if c not in gdf.columns]
    if missing:
        raise KeyError(f"{label} is missing required column(s) {missing}. Available: {list(gdf.columns)}")
