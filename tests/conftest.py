"""Shared fixtures: a synthetic trending seasonal series and one full experiment run."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

SEASON = np.array([0.5, 1.2, 2.0, 2.8, 3.0, 2.1, 0.4, -1.6, -3.0, -3.1, -1.9, -0.4])
SLOPE = 1.5


def make_synthetic(start: str = "1960-01-01", end: str = "1979-12-01") -> pd.Series:
    """y = 300 + 1.5 ppm/year * t + a fixed seasonal shape (mean zero), monthly, no noise."""
    index = pd.date_range(start, end, freq="MS")
    t = (index.year - 1958) + (index.month - 1) / 12.0
    values = 300.0 + SLOPE * t + SEASON[index.month - 1]
    return pd.Series(values, index=index, name="co2_ppm")


@pytest.fixture
def synthetic() -> pd.Series:
    return make_synthetic()


@pytest.fixture(scope="session")
def experiment(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Run the real experiment once per test session (about 10 s)."""
    from run_experiment import main

    root = tmp_path_factory.mktemp("run")
    out = main(outputs_dir=root / "outputs", figures_dir=root / "figures")
    out["root"] = root
    return out
