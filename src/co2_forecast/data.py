"""Load the Mauna Loa CO2 record bundled with statsmodels as a monthly series."""

from __future__ import annotations

import pandas as pd
import statsmodels.api as sm


def load_weekly_co2() -> pd.Series:
    """Return the raw weekly CO2 readings (ppm), indexed by date, with gaps as NaN."""
    frame = sm.datasets.co2.load_pandas().data
    if "co2" not in frame.columns:
        raise ValueError("statsmodels co2 dataset no longer has a 'co2' column")
    return frame["co2"].astype(float)


def to_monthly(weekly: pd.Series) -> tuple[pd.Series, int]:
    """Average weekly readings into calendar months and fill empty months.

    Months with no readings at all are filled by linear interpolation in time.
    Returns the monthly series (month-start index) and the number of months filled.
    """
    if not isinstance(weekly.index, pd.DatetimeIndex):
        raise TypeError("weekly series must have a DatetimeIndex")
    monthly = weekly.resample("MS").mean()
    n_missing = int(monthly.isna().sum())
    if pd.isna(monthly.iloc[0]) or pd.isna(monthly.iloc[-1]):
        raise ValueError("first or last month is empty; cannot interpolate the ends")
    monthly = monthly.interpolate(method="time")
    monthly.name = "co2_ppm"
    return monthly, n_missing


def load_monthly_co2() -> tuple[pd.Series, int]:
    """Convenience wrapper: weekly record -> monthly series plus count of filled months."""
    return to_monthly(load_weekly_co2())
