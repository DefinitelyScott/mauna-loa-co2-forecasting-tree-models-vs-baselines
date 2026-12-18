import numpy as np
import pandas as pd
import pytest

from co2_forecast.data import load_monthly_co2, to_monthly


def weekly(values_by_date: dict[str, float]) -> pd.Series:
    s = pd.Series(values_by_date)
    s.index = pd.to_datetime(s.index)
    return s


def test_to_monthly_averages_weeks_within_a_month():
    s = weekly({"2000-01-01": 1.0, "2000-01-15": 3.0, "2000-02-05": 5.0})
    monthly, n_filled = to_monthly(s)
    assert monthly.tolist() == [2.0, 5.0]
    assert n_filled == 0


def test_to_monthly_interpolates_an_empty_month():
    s = weekly({"2000-01-10": 10.0, "2000-02-10": np.nan, "2000-03-10": 12.0})
    monthly, n_filled = to_monthly(s)
    assert n_filled == 1
    assert 10.0 < monthly.loc["2000-02-01"] < 12.0


def test_to_monthly_rejects_empty_first_month():
    s = weekly({"2000-01-10": np.nan, "2000-02-10": 1.0})
    with pytest.raises(ValueError, match="first or last"):
        to_monthly(s)


def test_to_monthly_requires_datetime_index():
    with pytest.raises(TypeError):
        to_monthly(pd.Series([1.0, 2.0]))


def test_real_series_is_complete_and_monthly():
    monthly, n_filled = load_monthly_co2()
    assert len(monthly) == 526
    assert n_filled == 5
    assert not monthly.isna().any()
    assert monthly.index.freqstr == "MS"
    assert monthly.index[0] == pd.Timestamp("1958-03-01")
    assert monthly.index[-1] == pd.Timestamp("2001-12-01")
    assert 300 < monthly.min() < monthly.max() < 400
