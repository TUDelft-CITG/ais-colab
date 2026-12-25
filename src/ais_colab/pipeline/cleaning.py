"""Normalisation of speed and time values."""
import logging
from typing import Any, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


SOG_NOT_AVAILABLE_KNOTS = 102.3


SOG_CAP_KNOTS = 102.2


def clean_sog(sog_raw, raw_units: bool) -> np.ndarray:
    """
    Clean an AIS SOG (speed over ground) column.

    `raw_units` must be supplied explicitly by the caller (config/CLI flag),
    never inferred from the data's magnitude: AIS SOG is transmitted in raw
    0.1-knot steps (0-1022, with 1023 meaning "not available"), but some
    upstream converters already rescale it to knots (0.0-102.2) before it
    reaches this function, and the two encodings are not reliably
    distinguishable from a single column's value range alone (e.g. RWS's own
    feed arrives already in knots, topping out at 102.3). Pass
    raw_units=True only when you have confirmed the source column is still
    in raw AIS units and needs dividing by 10.
    """
    sog = np.asarray(sog_raw, dtype=float).copy()
    if raw_units:
        sog = sog / 10.0
    invalid_mask = sog >= SOG_NOT_AVAILABLE_KNOTS
    _warn_if_sog_units_implausible(sog, raw_units, invalid_mask)
    cap_mask = ~invalid_mask & np.isclose(sog, SOG_CAP_KNOTS, atol=0.05)
    sog[invalid_mask] = np.nan
    sog[cap_mask] = SOG_CAP_KNOTS
    return sog


def _warn_if_sog_units_implausible(sog_after_scaling, raw_units: bool, invalid_mask) -> None:
    """
    Sanity-check (warn only, never auto-correct) that the declared raw_units
    matches what the data looks like. This can't prove the flag is right --
    only flag values implausible enough to suggest it's wrong.
    """
    finite = sog_after_scaling[np.isfinite(sog_after_scaling)]
    if finite.size == 0:
        return

    invalid_fraction = invalid_mask.sum() / sog_after_scaling.size
    if invalid_fraction > 0.01:
        logger.warning(
            f"clean_sog: {invalid_fraction:.1%} of values exceeded the max valid "
            f"SOG ({SOG_NOT_AVAILABLE_KNOTS} knots) after applying raw_units="
            f"{raw_units} and were dropped as 'not available'. If this fraction "
            "looks too high, the source column's units may not match --sog-raw-units."
        )

    if raw_units:
        valid = finite[finite < SOG_NOT_AVAILABLE_KNOTS]
        if valid.size and np.nanmax(valid) < 5.0:
            logger.warning(
                "clean_sog: raw_units=True was declared, but after dividing by "
                f"10 the max resulting speed is only {np.nanmax(valid):.2f} knots. "
                "The source column may already have been in knots -- check "
                "--sog-raw-units."
            )


def to_utc_datetime(data: Any, format: Optional[str] = None) -> Any:
    """
    Convert timestamps or time series to UTC and strip timezone (tz-naive UTC datetime64).
    """
    if data is None:
        return None
    res = pd.to_datetime(data, format=format, utc=True)
    if hasattr(res, "dt"):
        return res.dt.tz_localize(None)
    if hasattr(res, "tz_localize"):
        return res.tz_localize(None)
    return res


def to_epoch_seconds(time_series: pd.Series) -> np.ndarray:
    """
    Convert a datetime Series to epoch seconds (float64) in UTC.
    """
    time_utc = to_utc_datetime(time_series)
    return time_utc.values.astype('datetime64[s]').astype('float64')


def strip_tz_and_epoch_seconds(time_series: pd.Series) -> np.ndarray:
    """
    Convert a datetime Series to epoch seconds (float64), tolerating tz-aware
    or naive input. Standardizes to UTC first.
    """
    return to_epoch_seconds(time_series)


def normalize_to_epoch(df: pd.DataFrame, time_col: str = 'base_date_time') -> pd.DataFrame:
    """Normalizes timestamps in a vessel trajectory dataframe to be epoch-relative (starting at 1970-01-01 UTC)."""
    if len(df) == 0:
        return df
    if 'trip_id' in df.columns:
        df[time_col] = to_utc_datetime(df[time_col])
        start_times = df.groupby('trip_id')[time_col].transform('min')
        offsets = df[time_col] - start_times
        epoch_base = pd.Timestamp('1970-01-01 00:00:00', tz='UTC')
        df[time_col] = epoch_base + offsets
    return df
