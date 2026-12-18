"""Calendar features shared by the regression-based forecasters."""

from __future__ import annotations

import pandas as pd

ORIGIN_YEAR = 1958


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Return `t` (years since Jan 1958, fractional) and `month` (1-12) for each date."""
    t = (index.year - ORIGIN_YEAR) + (index.month - 1) / 12.0
    return pd.DataFrame({"t": t.astype(float), "month": index.month.astype(int)}, index=index)


def trend_and_month_dummies(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Return `t` plus one 0/1 column per calendar month, for a linear model.

    All twelve months are always present, so train and test matrices line up even
    when a window does not contain every month.
    """
    feats = calendar_features(index)
    months = pd.Categorical(feats["month"], categories=range(1, 13))
    dummies = pd.get_dummies(months, prefix="m", dtype=float)
    dummies.index = index
    return pd.concat([feats[["t"]], dummies], axis=1)
