"""Rolling-origin backtest: train up to December of an origin year, forecast ahead.

Each origin is one honest "stand here and forecast" experiment. Using several
origins shows whether a ranking holds across different stretches of history
instead of hinging on one lucky or unlucky split.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from co2_forecast.models import Forecaster


@dataclass(frozen=True)
class Window:
    origin_year: int
    train: pd.Series
    test: pd.Series


def rolling_origin_windows(
    series: pd.Series, origin_years: Iterable[int], horizon_years: int
) -> list[Window]:
    """Split `series` into (train, test) pairs, one per origin year.

    Train is everything up to and including December of the origin year; test is
    the following `horizon_years` full calendar years. Raises if a test window
    would run past the end of the data, so no window is silently shortened.
    """
    if horizon_years < 1:
        raise ValueError("horizon_years must be at least 1")
    windows = []
    for year in origin_years:
        train = series.loc[: f"{year}-12-31"]
        test = series.loc[f"{year + 1}-01-01" : f"{year + horizon_years}-12-31"]
        if len(test) != 12 * horizon_years:
            raise ValueError(f"origin {year}: test window has {len(test)} months, "
                             f"expected {12 * horizon_years}")
        windows.append(Window(year, train, test))
    return windows


def share_actual_above_train_max(windows: list[Window]) -> float:
    """Percent of true test months that exceed the training maximum of their window.

    This is the share of the test period a model must extrapolate to get right.
    """
    above = [int((w.test > w.train.max()).sum()) for w in windows]
    total = sum(len(w.test) for w in windows)
    return 100.0 * sum(above) / total


def run_backtest(
    windows: list[Window], models: dict[str, Callable[[], Forecaster]]
) -> pd.DataFrame:
    """Fit every model at every origin and return one row per forecast month."""
    rows = []
    for window in windows:
        train_max = float(window.train.max())
        horizon_year = np.arange(len(window.test)) // 12 + 1
        for name, make in models.items():
            forecast = make().fit(window.train).predict(window.test.index)
            rows.append(pd.DataFrame({
                "origin_year": window.origin_year,
                "model": name,
                "date": window.test.index,
                "horizon_year": horizon_year,
                "actual": window.test.to_numpy(),
                "forecast": forecast,
                "abs_error": np.abs(window.test.to_numpy() - forecast),
                "above_train_max": forecast > train_max,
            }))
    results = pd.concat(rows, ignore_index=True)
    results["model"] = pd.Categorical(results["model"], categories=list(models), ordered=True)
    return results


def mae_by_origin(results: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error (ppm) per origin (rows) and model (columns)."""
    return results.pivot_table(index="origin_year", columns="model", values="abs_error",
                               aggfunc="mean", observed=True)


def mae_by_horizon(results: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error (ppm) per forecast year 1..H (rows) and model, pooled over origins."""
    return results.pivot_table(index="horizon_year", columns="model", values="abs_error",
                               aggfunc="mean", observed=True)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """One row per model: mean and SD of per-origin MAE, worst origin, extrapolation share.

    `pct_above_train_max` is the share of forecasts higher than the highest value
    the model saw in training. CO2 rose every year in this record, so almost every
    true test value is above the training maximum.
    """
    per_origin = mae_by_origin(results)
    table = pd.DataFrame({
        "mean_mae": per_origin.mean(),
        "sd_mae": per_origin.std(ddof=1),
        "worst_origin_mae": per_origin.max(),
        "pct_above_train_max": results.groupby("model", observed=True)["above_train_max"].mean() * 100,
    })
    table.index.name = "model"
    return table


@dataclass(frozen=True)
class PairedComparison:
    model_a: str
    model_b: str
    mean_diff: float  # mean of (MAE_a - MAE_b) across origins; negative favours a
    sd_diff: float
    a_wins: int
    n_origins: int


def compare(results: pd.DataFrame, model_a: str, model_b: str) -> PairedComparison:
    """Compare two models origin by origin (same test window, so the pairing is fair)."""
    per_origin = mae_by_origin(results)
    for name in (model_a, model_b):
        if name not in per_origin.columns:
            raise KeyError(f"unknown model: {name}")
    diff = per_origin[model_a] - per_origin[model_b]
    return PairedComparison(model_a, model_b, float(diff.mean()), float(diff.std(ddof=1)),
                            int((diff < 0).sum()), int(len(diff)))
