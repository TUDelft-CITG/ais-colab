"""Vessel type classification."""
import logging
import json
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)


VESSEL_CODE_RANGE_SEPARATOR = " to "
"""Range syntax accepted for a 'vessel_code' string in the vessel-codes JSON,
e.g. "70 to 79" -- expanded to individual int keys 70, 71, ..., 79. Any string
containing this separator is parsed as a range and must be exactly two
"start to end" numbers; any other string is treated as a plain string-label
key (see build_vessel_mapping)."""


def build_vessel_mapping(vessel_codes_json: Path = None) -> dict:
    """
    Build a {AIS ship type code or label: vessel group name} mapping from an
    optional JSON file: a list of {"vessel_code": ..., "vessel_group": ...}
    entries, where vessel_code is exactly one of:
      - a numeric AIS code, e.g. 80 (int or float-as-string)
      - a numeric range using VESSEL_CODE_RANGE_SEPARATOR, e.g. "70 to 79"
        (expanded to individual int keys)
      - a string label, e.g. "Tanker" (for datasets like the Danish AIS
        Denmark open data whose 'Ship type' column is already decoded to a
        string rather than a numeric code) -- stored as a lowercased string
        key

    Any entry that doesn't meet this format raises immediately -- a
    vessel-codes file the caller explicitly supplied is expected to be
    well-formed, so a malformed entry is a configuration error to surface,
    not something to skip past silently.
    """
    vessel_mapping = {}
    if not vessel_codes_json:
        return vessel_mapping

    vessel_codes_json = Path(vessel_codes_json)
    if not vessel_codes_json.exists():
        raise FileNotFoundError(f"Vessel codes JSON file not found: {vessel_codes_json}")

    logger.info(f"Loading vessel codes mapping from: {vessel_codes_json}...")
    with open(vessel_codes_json, "r") as f:
        data = json.load(f)

    for item in data:
        code = item.get("vessel_code")
        group = item.get("vessel_group")
        if code is None or group is None:
            raise ValueError(f"Malformed vessel code entry (needs 'vessel_code' and 'vessel_group'): {item}")

        try:
            vessel_mapping[int(float(code))] = group
            continue
        except (ValueError, TypeError):
            pass

        if isinstance(code, str) and VESSEL_CODE_RANGE_SEPARATOR in code:
            parts = code.split(VESSEL_CODE_RANGE_SEPARATOR)
            if len(parts) != 2:
                raise ValueError(
                    f"'vessel_code' range must be exactly 'start{VESSEL_CODE_RANGE_SEPARATOR}end': {code!r}"
                )
            start, end = int(float(parts[0])), int(float(parts[1]))
            for c in range(start, end + 1):
                vessel_mapping[c] = group
        elif isinstance(code, str):
            vessel_mapping[code.strip().lower()] = group
        else:
            raise ValueError(f"Unrecognized 'vessel_code' format: {code!r}")

    return vessel_mapping


def get_vessel_group(shiptype, vessel_mapping: dict) -> str:
    """
    Recode an AIS ship type into a Marine Cadastre-style vessel group.

    Handles both raw numeric AIS ship type codes (e.g. RWS datasets) and
    datasets that already provide a decoded string label (e.g.
    the Danish AIS Denmark open data's 'Ship type' column, which arrives as
    values like "Tanker" or "HSC" rather than a numeric code) -- string labels
    are looked up in vessel_mapping (see build_vessel_mapping), supplied via
    --vessel-codes-json, since there's no universal string vocabulary to bake in.
    """
    if pd.isna(shiptype) or not shiptype:
        return "Other"
    try:
        code = int(float(shiptype))
    except (ValueError, TypeError):
        return vessel_mapping.get(str(shiptype).strip().lower(), "Other")

    if code in vessel_mapping:
        return vessel_mapping[code]

    if code == 30:
        return "Fishing"
    elif code in [31, 32, 52]:
        return "Tug"
    elif code == 35:
        return "Military"
    elif code in [36, 37]:
        return "Pleasure Craft/Sailing"
    elif 60 <= code <= 69:
        return "Passenger"
    elif 70 <= code <= 79:
        return "Cargo"
    elif 80 <= code <= 89:
        return "Tanker"
    else:
        return "Other"
