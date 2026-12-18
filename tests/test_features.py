import pandas as pd

from co2_forecast.features import calendar_features, trend_and_month_dummies


def test_time_index_is_years_since_1958():
    feats = calendar_features(pd.DatetimeIndex(["1958-01-01", "1960-07-01"]))
    assert feats["t"].tolist() == [0.0, 2.5]
    assert feats["month"].tolist() == [1, 7]


def test_dummies_always_have_all_twelve_months():
    dummies = trend_and_month_dummies(pd.DatetimeIndex(["1990-03-01"]))
    assert list(dummies.columns) == ["t"] + [f"m_{m}" for m in range(1, 13)]
    assert dummies.iloc[0].drop("t").sum() == 1.0
    assert dummies.loc["1990-03-01", "m_3"] == 1.0
