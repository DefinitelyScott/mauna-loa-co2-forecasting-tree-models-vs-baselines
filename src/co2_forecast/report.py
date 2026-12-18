"""Plain-text and Markdown formatting of the results."""

from __future__ import annotations

import pandas as pd

from co2_forecast.backtest import PairedComparison


def markdown_table(frame: pd.DataFrame, decimals: int = 2) -> str:
    """Render a small DataFrame as a GitHub Markdown table (no extra dependency)."""
    frame = frame.reset_index()
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    lines = [header, rule]
    is_float = [pd.api.types.is_float_dtype(frame[c]) for c in frame.columns]
    for row in frame.itertuples(index=False):
        cells = [f"{v:.{decimals}f}" if flt else str(v) for v, flt in zip(row, is_float)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def describe_comparison(c: PairedComparison) -> str:
    return (f"{c.model_a} vs {c.model_b}: mean MAE difference {c.mean_diff:+.2f} ppm "
            f"(SD {c.sd_diff:.2f}); {c.model_a} lower at {c.a_wins}/{c.n_origins} origins")
