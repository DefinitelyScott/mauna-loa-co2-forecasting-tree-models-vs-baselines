"""Run the full backtest and regenerate every number and figure in the README.

    python run_experiment.py

Writes per-forecast rows and the summary table to outputs/ (git-ignored) and the
two README figures to docs/figures/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Let the script run from a fresh clone without `pip install -e .`.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402

from co2_forecast import SEED  # noqa: E402
from co2_forecast.backtest import (  # noqa: E402
    compare, mae_by_horizon, mae_by_origin, rolling_origin_windows, run_backtest,
    share_actual_above_train_max, summarise,
)
from co2_forecast.data import load_monthly_co2  # noqa: E402
from co2_forecast.figures import plot_last_origin, plot_mae_by_horizon  # noqa: E402
from co2_forecast.models import make_models  # noqa: E402
from co2_forecast.report import describe_comparison, markdown_table  # noqa: E402

ORIGIN_YEARS = list(range(1975, 1997, 3))  # 1975, 1978, ..., 1996
HORIZON_YEARS = 5
COMPARISONS = [
    ("hist_gb_calendar", "seasonal_naive"),
    ("hist_gb_detrended", "hist_gb_calendar"),
    ("seasonal_naive_drift", "hist_gb_detrended"),
]


def main(outputs_dir: Path = Path("outputs"), figures_dir: Path = Path("docs/figures")) -> dict:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    series, n_filled = load_monthly_co2()
    windows = rolling_origin_windows(series, ORIGIN_YEARS, HORIZON_YEARS)
    results = run_backtest(windows, make_models(SEED))

    summary = summarise(results)
    per_origin = mae_by_origin(results)
    by_horizon = mae_by_horizon(results)
    pct_actual_above = share_actual_above_train_max(windows)
    comparisons = [compare(results, a, b) for a, b in COMPARISONS]

    results.to_csv(outputs_dir / "forecasts.csv", index=False)
    summary.to_csv(outputs_dir / "summary.csv")
    per_origin.to_csv(outputs_dir / "mae_by_origin.csv")
    by_horizon.to_csv(outputs_dir / "mae_by_horizon.csv")
    plot_last_origin(series, results,
                     ["seasonal_naive_drift", "hist_gb_calendar", "hist_gb_detrended",
                      "random_forest_calendar"],
                     figures_dir / "forecasts_last_origin.png")
    plot_mae_by_horizon(by_horizon, figures_dir / "mae_by_horizon.png")

    print(f"Monthly series: {series.index[0]:%Y-%m} to {series.index[-1]:%Y-%m}, "
          f"{len(series)} months ({n_filled} empty months interpolated)")
    print(f"Origins: {ORIGIN_YEARS}; horizon {HORIZON_YEARS} years; seed {SEED}\n")
    print("Summary (MAE in ppm, averaged over origins)")
    print(markdown_table(summary.sort_values("mean_mae")), "\n")
    print(f"Actual test months above their window's training maximum: {pct_actual_above:.1f}%\n")
    print("MAE by origin")
    print(markdown_table(per_origin), "\n")
    print("MAE by years ahead (pooled over origins)")
    print(markdown_table(by_horizon), "\n")
    for c in comparisons:
        print(describe_comparison(c))

    return {"series": series, "n_filled": n_filled, "pct_actual_above": pct_actual_above,
            "results": results, "summary": summary,
            "per_origin": per_origin, "by_horizon": by_horizon, "comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--figures", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    pd.set_option("display.width", 120)
    main(args.outputs, args.figures)
