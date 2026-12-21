"""Event detection and fairway projection submodules for ais-shader."""

from .common import SEGMENT_VESSEL_COLS
from .line_crossings import (
    detect_line_crossings,
    run_line_crossing_detection,
)
from .polygon_entry_exit import (
    detect_polygon_entry_exit,
    run_polygon_entry_exit_detection,
)
from .encounters import (
    check_abaft_the_beam,
    classify_encounter,
    compute_segment_cpa,
    compute_proximity_interval,
    detect_encounters,
    generate_encounter_timeseries,
    extract_stationary_vessels,
    run_encounter_detection,
)

__all__ = [
    "SEGMENT_VESSEL_COLS",
    "detect_line_crossings",
    "run_line_crossing_detection",
    "detect_polygon_entry_exit",
    "run_polygon_entry_exit_detection",
    "check_abaft_the_beam",
    "classify_encounter",
    "compute_segment_cpa",
    "compute_proximity_interval",
    "detect_encounters",
    "generate_encounter_timeseries",
    "extract_stationary_vessels",
    "run_encounter_detection",
]
