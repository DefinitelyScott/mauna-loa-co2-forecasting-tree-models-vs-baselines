"""Every number quoted in the README, checked against a fresh run.

If a dependency upgrade or a code change moves a headline number, this test
fails and the README must be updated with it. Tolerance is half the last
reported decimal place.
"""

import pytest

README_MEAN_MAE = {
    "seasonal_naive_drift": 1.38,
    "hist_gb_detrended": 1.46,
    "linear_trend_season": 3.04,
    "random_forest_calendar": 4.42,
    "seasonal_naive": 4.65,
    "hist_gb_calendar": 5.17,
}
README_YEAR5_MAE = {"seasonal_naive": 7.80, "hist_gb_calendar": 8.32,
                    "seasonal_naive_drift": 2.21, "hist_gb_detrended": 2.25}


@pytest.mark.parametrize("model,expected", README_MEAN_MAE.items())
def test_mean_mae_matches_readme(experiment, model, expected):
    assert experiment["summary"].loc[model, "mean_mae"] == pytest.approx(expected, abs=0.005)


@pytest.mark.parametrize("model,expected", README_YEAR5_MAE.items())
def test_year5_mae_matches_readme(experiment, model, expected):
    assert experiment["by_horizon"].loc[5, model] == pytest.approx(expected, abs=0.005)


def test_calendar_trees_never_forecast_above_training_maximum(experiment):
    table = experiment["summary"]
    assert table.loc["hist_gb_calendar", "pct_above_train_max"] == 0.0
    assert table.loc["random_forest_calendar", "pct_above_train_max"] == 0.0
    assert experiment["pct_actual_above"] == pytest.approx(71.7, abs=0.05)


def test_paired_comparisons_match_readme(experiment):
    by_pair = {(c.model_a, c.model_b): c for c in experiment["comparisons"]}

    raw = by_pair[("hist_gb_calendar", "seasonal_naive")]
    assert raw.mean_diff == pytest.approx(0.52, abs=0.005) and raw.a_wins == 0

    fix = by_pair[("hist_gb_detrended", "hist_gb_calendar")]
    assert fix.mean_diff == pytest.approx(-3.71, abs=0.005) and fix.a_wins == 8

    tie = by_pair[("seasonal_naive_drift", "hist_gb_detrended")]
    assert tie.mean_diff == pytest.approx(-0.07, abs=0.005)
    assert tie.sd_diff == pytest.approx(0.23, abs=0.005)
    assert tie.a_wins == 7


def test_data_facts_match_readme(experiment):
    assert experiment["n_filled"] == 5
    assert len(experiment["series"]) == 526
