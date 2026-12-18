"""Forecasters with one shared interface: ``fit(history)`` then ``predict(dates)``.

Two are textbook baselines that need no learning library, one is a linear model,
and three wrap scikit-learn tree ensembles. Every forecaster sees only the
training history; nothing here looks at the test window.
"""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from co2_forecast.features import calendar_features, trend_and_month_dummies


class Forecaster(Protocol):
    def fit(self, history: pd.Series) -> "Forecaster": ...

    def predict(self, dates: pd.DatetimeIndex) -> np.ndarray: ...


def months_ahead(last_date: pd.Timestamp, dates: pd.DatetimeIndex) -> np.ndarray:
    """Whole months between the last observed month and each forecast month (1 = next)."""
    steps = (dates.year - last_date.year) * 12 + (dates.month - last_date.month)
    steps = np.asarray(steps, dtype=int)
    if (steps < 1).any():
        raise ValueError("forecast dates must all fall after the training history")
    return steps


def _require_history(history: pd.Series, min_months: int = 24) -> None:
    if len(history) < min_months:
        raise ValueError(f"need at least {min_months} months of history, got {len(history)}")
    if history.isna().any():
        raise ValueError("history contains NaN values")


class SeasonalNaive:
    """Forecast every future month with the value observed in that month last year."""

    def fit(self, history: pd.Series) -> "SeasonalNaive":
        _require_history(history)
        last_year = history.iloc[-12:]
        self.by_month_ = dict(zip(last_year.index.month, last_year.to_numpy()))
        self.last_date_ = history.index[-1]
        return self

    def predict(self, dates: pd.DatetimeIndex) -> np.ndarray:
        months_ahead(self.last_date_, dates)
        return np.array([self.by_month_[m] for m in dates.month], dtype=float)


class SeasonalNaiveDrift(SeasonalNaive):
    """Seasonal naive plus a straight-line drift.

    The drift is the average yearly rise over the whole history: the mean of the
    last 12 months minus the mean of the first 12, divided by the years between
    them. A month k years ahead (k = 1 for the next 12 months) gets k * drift added.
    """

    def fit(self, history: pd.Series) -> "SeasonalNaiveDrift":
        super().fit(history)
        years_between = (len(history) - 12) / 12.0
        self.drift_per_year_ = float(
            (history.iloc[-12:].mean() - history.iloc[:12].mean()) / years_between
        )
        return self

    def predict(self, dates: pd.DatetimeIndex) -> np.ndarray:
        years_ahead = np.ceil(months_ahead(self.last_date_, dates) / 12.0)
        return super().predict(dates) + self.drift_per_year_ * years_ahead


class LinearTrendSeason:
    """Ordinary least squares on a linear time trend plus one level per month."""

    def fit(self, history: pd.Series) -> "LinearTrendSeason":
        _require_history(history)
        self.model_ = LinearRegression(fit_intercept=False)
        self.model_.fit(trend_and_month_dummies(history.index), history.to_numpy())
        return self

    def predict(self, dates: pd.DatetimeIndex) -> np.ndarray:
        return self.model_.predict(trend_and_month_dummies(dates))


class CalendarTree:
    """A tree ensemble fed the date as features (`t`, `month`) and the raw ppm target."""

    def __init__(self, estimator: RegressorMixin) -> None:
        self.estimator = estimator

    def fit(self, history: pd.Series) -> "CalendarTree":
        _require_history(history)
        self.model_ = clone(self.estimator)
        self.model_.fit(calendar_features(history.index), history.to_numpy())
        return self

    def predict(self, dates: pd.DatetimeIndex) -> np.ndarray:
        return self.model_.predict(calendar_features(dates))


class DetrendedTree:
    """Fit a straight line in time, then let a tree ensemble model what is left.

    The forecast is the extrapolated line plus the tree's prediction of the
    residual. The line carries the series beyond the training range; the tree only
    has to learn the seasonal shape and the recent offset from the line.
    """

    def __init__(self, estimator: RegressorMixin) -> None:
        self.estimator = estimator

    def fit(self, history: pd.Series) -> "DetrendedTree":
        _require_history(history)
        feats = calendar_features(history.index)
        self.trend_ = LinearRegression().fit(feats[["t"]], history.to_numpy())
        residual = history.to_numpy() - self.trend_.predict(feats[["t"]])
        self.model_ = clone(self.estimator).fit(feats, residual)
        return self

    def predict(self, dates: pd.DatetimeIndex) -> np.ndarray:
        feats = calendar_features(dates)
        return self.trend_.predict(feats[["t"]]) + self.model_.predict(feats)


def make_models(seed: int) -> dict[str, Callable[[], Forecaster]]:
    """Return a fresh-forecaster factory for each model, keyed by its report name.

    Order matters only for tables and plots: baselines first, then the rest.
    """
    return {
        "seasonal_naive": SeasonalNaive,
        "seasonal_naive_drift": SeasonalNaiveDrift,
        "linear_trend_season": LinearTrendSeason,
        "random_forest_calendar": lambda: CalendarTree(
            RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=1)
        ),
        "hist_gb_calendar": lambda: CalendarTree(HistGradientBoostingRegressor(random_state=seed)),
        "hist_gb_detrended": lambda: DetrendedTree(
            HistGradientBoostingRegressor(random_state=seed)
        ),
    }
