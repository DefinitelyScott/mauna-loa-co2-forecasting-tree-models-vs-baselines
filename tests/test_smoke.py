"""End-to-end: the experiment script runs and writes every artefact."""


def test_experiment_writes_outputs_and_figures(experiment):
    root = experiment["root"]
    for name in ["forecasts.csv", "summary.csv", "mae_by_origin.csv", "mae_by_horizon.csv"]:
        assert (root / "outputs" / name).stat().st_size > 0
    for name in ["forecasts_last_origin.png", "mae_by_horizon.png"]:
        assert (root / "figures" / name).stat().st_size > 10_000
    assert len(experiment["results"]) == 8 * 6 * 60
