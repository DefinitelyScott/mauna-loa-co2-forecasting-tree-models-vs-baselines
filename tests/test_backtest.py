import numpy as np
import pandas as pd
import pytest

from co2_forecast.backtest import (
    compare, mae_by_horizon, mae_by_origin, rolling_origin_windows, run_backtest,
    share_actual_above_train_max, summarise,
)
from co2_forecast.models import SeasonalNaive, SeasonalNaiveDrift


def test_windows_split_at_december_with_no_overlap(synthetic):
    windows = rolling_origin_windows(synthetic, [1970, 1973], horizon_years=3)
    for w, year in zip(windows, [1970, 1973]):
        assert w.train.index[-1] == pd.Timestamp(f"{year}-12-01")
        assert w.test.index[0] == pd.Timestamp(f"{year + 1}-01-01")
        assert len(w.test) == 36
        assert w.train.index.max() < w.test.index.min()


def test_windows_refuse_to_run_past_the_data(synthetic):
    with pytest.raises(ValueError, match="test window"):
        rolling_origin_windows(synthetic, [1977], horizon_years=5)


def test_windows_require_positive_horizon(synthetic):
    with pytest.raises(ValueError):
        rolling_origin_windows(synthetic, [1970], horizon_years=0)


def test_run_backtest_shape_and_errors(synthetic):
    windows = rolling_origin_windows(synthetic, [1970, 1973], horizon_years=2)
    models = {"naive": SeasonalNaive, "drift": SeasonalNaiveDrift}
    results = run_backtest(windows, models)
    assert len(results) == 2 * 2 * 24
    assert np.allclose(results["abs_error"], (results["actual"] - results["forecast"]).abs())
    assert sorted(results["horizon_year"].unique()) == [1, 2]
    # Drift is exact on the noise-free series; naive is off by one or two years of slope.
    drift = results[results["model"] == "drift"]
    assert drift["abs_error"].max() < 1e-9
    by_h = mae_by_horizon(results)
    assert by_h.loc[1, "naive"] == pytest.approx(1.5)
    assert by_h.loc[2, "naive"] == pytest.approx(3.0)


def test_summarise_and_share_above_max(synthetic):
    windows = rolling_origin_windows(synthetic, [1970, 1973], horizon_years=2)
    results = run_backtest(windows, {"naive": SeasonalNaive, "drift": SeasonalNaiveDrift})
    table = summarise(results)
    assert table.loc["naive", "pct_above_train_max"] == 0.0
    assert table.loc["drift", "mean_mae"] == pytest.approx(0.0, abs=1e-9)
    assert table.loc["naive", "mean_mae"] == pytest.approx(2.25)
    assert 0.0 < share_actual_above_train_max(windows) <= 100.0


def handmade_results() -> pd.DataFrame:
    rows = []
    for origin, (err_a, err_b) in {1: (1.0, 2.0), 2: (3.0, 2.0), 3: (1.0, 4.0)}.items():
        rows += [{"origin_year": origin, "model": "a", "abs_error": err_a},
                 {"origin_year": origin, "model": "b", "abs_error": err_b}]
    return pd.DataFrame(rows)


def test_compare_pairs_by_origin():
    c = compare(handmade_results(), "a", "b")
    assert c.mean_diff == pytest.approx((-1 + 1 - 3) / 3)
    assert c.a_wins == 2 and c.n_origins == 3
    assert mae_by_origin(handmade_results()).shape == (3, 2)


def test_compare_rejects_unknown_model():
    with pytest.raises(KeyError):
        compare(handmade_results(), "a", "missing")
