"""The two figures used in the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

STYLE = {
    "seasonal_naive": ("#9e9e9e", "--"),
    "seasonal_naive_drift": ("#424242", "--"),
    "linear_trend_season": ("#1f77b4", "-"),
    "random_forest_calendar": ("#ff7f0e", "-"),
    "hist_gb_calendar": ("#d62728", "-"),
    "hist_gb_detrended": ("#2ca02c", "-"),
}


def plot_last_origin(series: pd.Series, results: pd.DataFrame, models: list[str],
                     path: Path, context_years: int = 6) -> None:
    """Actual series around the latest origin, with each listed model's forecast."""
    origin = int(results["origin_year"].max())
    window = results[results["origin_year"] == origin]
    start = pd.Timestamp(f"{origin - context_years + 1}-01-01")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(series.loc[start:].index, series.loc[start:], color="black", lw=1.6, label="actual")
    for name in models:
        part = window[window["model"] == name]
        color, style = STYLE.get(name, (None, "-"))
        ax.plot(part["date"], part["forecast"], color=color, ls=style, lw=1.4, label=name)
    ax.axvline(pd.Timestamp(f"{origin}-12-15"), color="grey", lw=0.8)
    ax.axhline(series.loc[: f"{origin}-12-31"].max(), color="#d62728", lw=0.6, ls=":")
    ax.text(start, series.loc[: f"{origin}-12-31"].max() + 0.4, "training maximum",
            color="#d62728", fontsize=8)
    horizon = int(window["horizon_year"].max())
    ax.set_title(f"Forecasts made at the end of {origin} ({horizon} years ahead)")
    ax.set_ylabel("CO2 (ppm)")
    ax.legend(fontsize=8, loc="upper left", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_mae_by_horizon(by_horizon: pd.DataFrame, path: Path) -> None:
    """MAE per forecast year, one line per model, pooled over all origins."""
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for name in by_horizon.columns:
        color, style = STYLE.get(str(name), (None, "-"))
        ax.plot(by_horizon.index, by_horizon[name], marker="o", color=color, ls=style,
                lw=1.4, label=str(name))
    ax.set_xlabel("years ahead")
    ax.set_ylabel("mean absolute error (ppm)")
    ax.set_xticks(list(by_horizon.index))
    ax.set_ylim(bottom=0)
    ax.set_title("Error by forecast year, pooled over all origins")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
