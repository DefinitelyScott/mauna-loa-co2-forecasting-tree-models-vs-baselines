"""Core behaviour of each forecaster, checked on a noise-free synthetic series.

On y = a + b*t + season(month) the right answer is known exactly, so each test
states what a model should recover and, for the calendar-fed trees, the one
property the whole repo is about: they cannot forecast above the training maximum.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from co2_forecast.models import (
    CalendarTree, DetrendedTree, LinearTrendSeason, SeasonalNaive, SeasonalNaiveDrift,
    make_models, months_ahead,
)
from tests.conftest import SLOPE, make_synthetic

FUTURE = pd.date_range("1980-01-01", "1984-12-01", freq="MS")


def truth() -> np.ndarray:
    return make_synthetic("1980-01-01", "1984-12-01").to_numpy()


def test_months_ahead_counts_from_last_observed_month():
    steps = months_ahead(pd.Timestamp("1979-12-01"), pd.DatetimeIndex(["1980-01-01", "1981-12-01"]))
    assert steps.tolist() == [1, 24]


def test_months_ahead_rejects_dates_inside_history():
    with pytest.raises(ValueError, match="after the training history"):
        months_ahead(pd.Timestamp("1979-12-01"), pd.DatetimeIndex(["1979-12-01"]))


def test_seasonal_naive_repeats_last_year(synthetic):
    pred = SeasonalNaive().fit(synthetic).predict(FUTURE)
    last_year = synthetic.iloc[-12:].to_numpy()
    assert np.allclose(pred, np.tile(last_year, 5))


def test_seasonal_naive_drift_recovers_a_linear_trend_exactly(synthetic):
    model = SeasonalNaiveDrift().fit(synthetic)
    assert model.drift_per_year_ == pytest.approx(SLOPE)
    assert np.allclose(model.predict(FUTURE), truth())


def test_linear_trend_season_recovers_the_generating_model(synthetic):
    assert np.allclose(LinearTrendSeason().fit(synthetic).predict(FUTURE), truth())


def test_detrended_tree_tracks_the_trend_beyond_training_range(synthetic):
    model = DetrendedTree(HistGradientBoostingRegressor(random_state=0)).fit(synthetic)
    errors = np.abs(model.predict(FUTURE) - truth())
    assert errors.max() < 0.2


@pytest.mark.parametrize("estimator", [
    HistGradientBoostingRegressor(random_state=0),
    RandomForestRegressor(n_estimators=50, random_state=0),
])
def test_calendar_tree_cannot_exceed_training_maximum(synthetic, estimator):
    pred = CalendarTree(estimator).fit(synthetic).predict(FUTURE)
    assert pred.max() <= synthetic.max() + 1e-9
    # ...and so the forecast for year 5 is essentially the forecast for year 1.
    assert np.allclose(pred[:12], pred[-12:], atol=1e-6)


def test_models_reject_short_or_gappy_history(synthetic):
    with pytest.raises(ValueError, match="at least"):
        SeasonalNaive().fit(synthetic.iloc[:12])
    gappy = synthetic.copy()
    gappy.iloc[5] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        LinearTrendSeason().fit(gappy)


def test_every_registered_model_fits_and_predicts(synthetic):
    models = make_models(seed=1)
    assert list(models)[:2] == ["seasonal_naive", "seasonal_naive_drift"]
    for name, make in models.items():
        pred = make().fit(synthetic).predict(FUTURE)
        assert pred.shape == (len(FUTURE),), name
        assert np.isfinite(pred).all(), name


def test_tree_models_are_reproducible_with_a_fixed_seed(synthetic):
    a = make_models(seed=7)["random_forest_calendar"]().fit(synthetic).predict(FUTURE)
    b = make_models(seed=7)["random_forest_calendar"]().fit(synthetic).predict(FUTURE)
    assert np.array_equal(a, b)
