# Design notes

These notes explain each decision in the repo and the alternatives considered,
so every choice can be defended in a review or an interview.

## 1. The question

"Gradient boosting is the best tabular model" is broadly true for
classification and for regression inside the range of the training data. For
forecasting a trending series it is not, for a mechanical reason: a regression
tree predicts the mean target value of a leaf, so its output is always within
`[min(y_train), max(y_train)]`. An ensemble of trees averages such values and
inherits the same bound. The repo turns that one-line fact into a measured
result, then asks the follow-up that matters in practice: once you work around
it, do you beat a simple baseline?

Why CO2: it is bundled with `statsmodels` (offline, public domain), it has a
strong trend and a clean seasonal cycle, and its growth sped up over time,
which separates "straight line" from "latest level plus drift". It is also not
an overused beginner dataset.

## 2. Data handling (`data.py`)

- **Weekly to monthly mean.** Monthly is the natural period for a 12-month
  seasonal cycle and removes week-alignment problems (weeks don't divide
  years evenly).
- **5 empty months filled by time interpolation.** Dropping them would break the
  regular monthly index the seasonal baselines rely on. All 5 are in 1958 and
  1964, inside the training data of every origin, so no test value is
  interpolated. A test checks the count is exactly 5.
- **Refuse to interpolate the ends.** Interpolation at the first or last month
  would really be extrapolation; `to_monthly` raises instead.

## 3. Evaluation design (`backtest.py`)

- **Rolling origin, not one split.** A single train/test split gives one number
  that depends on where you cut (an earlier repo in this portfolio,
  `diabetes-progression-model-comparison-with-split-noise`, measures exactly
  that effect). Eight origins, three years apart, show whether the ranking holds
  across different periods.
- **Train strictly before test.** Train ends in December of the origin year,
  test is the next 60 months. Random K-fold would leak future values into
  training and hide the extrapolation problem entirely, because random test
  points would sit inside the training range.
- **Horizon 5 years.** Long enough for extrapolation to matter, short enough to
  fit 8 origins between 1975 (17 years of history) and 2001 (end of data).
  `rolling_origin_windows` raises rather than silently shortening a window.
- **MAE in ppm.** Same unit as the data, easy to explain ("off by 1.4 ppm on
  average"), and not dominated by a few large misses the way RMSE is.
- **Paired comparison by origin.** Every model is scored on the same test
  windows, so comparing them origin by origin removes the "some periods are
  harder" variation. The repo reports mean difference, its SD, and a win count.
  It does not report a p-value: the windows overlap and training sets are
  nested, so the 8 differences are not independent and a t-test would overstate
  confidence.
- **Extrapolation share.** `pct_above_train_max` (per model) and the share of
  actual test months above the training maximum (71.7%) make the mechanism
  visible as a number, not just a plot.

## 4. Models (`models.py`)

All six share `fit(history) -> self` and `predict(dates) -> array`, so the
backtest loop does not care which is which. Each factory returns a fresh
instance per origin so nothing carries over between windows.

| Model | Why it is here |
|---|---|
| `seasonal_naive` | The standard "do nothing clever" seasonal baseline. Any model must beat it to be worth anything. |
| `seasonal_naive_drift` | Standard second baseline for trending data: last year's values plus the average yearly rise over the full history. Two lines of arithmetic. |
| `linear_trend_season` | The simplest model that *can* extrapolate. `fit_intercept=False` because the 12 month columns already give every month its own level; an intercept as well would be redundant. |
| `random_forest_calendar` | Tree ensemble #1, fed `t` (years since 1958) and `month`. |
| `hist_gb_calendar` | Tree ensemble #2, same features. scikit-learn's fast gradient boosting. |
| `hist_gb_detrended` | The standard fix: fit a straight line on `t`, train boosting on the residuals, add the two at forecast time. |

**Drift definition.** (mean of last 12 months - mean of first 12 months) /
years between them. It uses yearly means so the seasonal cycle cancels. A month
1 to 12 months ahead gets 1 x drift, 13 to 24 months ahead gets 2 x drift, and
so on, because the base forecast is already last year's value for that month.

**No tuning, on purpose.** Defaults (plus 300 trees for the forest) keep the
comparison about model *type*, and tuning cannot remove the range bound. Tuning
on these 8 windows would also mean choosing settings on the test data.

**Why does raw HGB do worse than seasonal naive, while the forest lands close to
it?** Both are flat beyond the training range, but they are flat at different
levels. `HistGradientBoostingRegressor` defaults to `min_samples_leaf=20`, so
the leaf that covers the latest dates averages roughly the last 20 months,
including older, lower values. The random forest's default leaf size is 1, so
its latest leaves hold close to the latest values, which is roughly what
seasonal naive uses. See "first change to try" below to test this yourself.

## 5. Testing strategy

- **Synthetic series with a known answer** (`tests/conftest.py`): y = 300 +
  1.5 t + fixed seasonal shape, no noise. On it, drift and the linear model must
  be *exact*, detrended boosting must be within 0.2 ppm, and both calendar-fed
  trees must never exceed the training maximum and must predict the same
  values in year 5 as in year 1. These tests pin the core claim to code, not
  to one dataset.
- **Backtest mechanics**: window boundaries, no train/test overlap, refusal to
  run past the data, MAE arithmetic on hand-computed cases, and the paired
  comparison on a three-origin toy table.
- **Smoke test**: the full experiment runs and writes every file.
- **README numbers** (`test_reported_findings.py`): re-runs the experiment and
  checks every quoted number to half a unit in the last decimal place. The
  experiment runs once per test session via a session-scoped fixture.
- **Determinism**: tree models are seeded (`SEED = 20261215`) and the forest
  uses `n_jobs=1`; a test checks two fits give identical predictions.

## 6. Engineering choices

- `src/` layout plus `pyproject.toml` so the package is importable by pytest
  without installing; `run_experiment.py` adds `src/` to `sys.path` so a fresh
  clone runs with one command.
- `scipy` is pinned even though it is only a transitive dependency: the latest
  scipy removed a private function that `statsmodels` 0.14.4 imports, which
  breaks `import statsmodels.api`.
- Figures are written to `docs/figures/` and committed so they render on
  GitHub; everything else regenerable goes to the git-ignored `outputs/`.
- `scripts/push.sh` refuses to commit or push unless the tests pass and the
  experiment runs.

## 7. Alternatives considered

- **Lag features** (predict next month from the last 12 values). This is the
  other common way to use trees on time series and it *does* track a trend for
  one step ahead. For a 5-year horizon it needs recursive forecasting, where the
  model feeds on its own predictions, which adds a second source of error and
  makes the comparison less clean. Good follow-up, not this question.
- **Differencing instead of detrending** (model the year-over-year change).
  Also a valid fix; detrending was chosen because "line plus trees" is easier
  to explain and to test exactly.
- **Classical models (ETS, SARIMA from statsmodels).** These would likely do well,
  but the question is about scikit-learn tree models versus baselines, and
  adding them would double the scope.
- **RMSE or MAPE.** RMSE over-weights a few large misses; MAPE is nearly
  identical to MAE/360 on this series and harder to read.

## 8. What I would do next

1. Add lag-feature boosting with recursive multi-step forecasts and see whether
   it beats the drift baseline.
2. Replace the whole-history drift with a recent-window drift (say, last 10
   years). It should reduce the 1998 to 2001 under-forecast, but the window
   length would have to be chosen on earlier origins only, to stay honest.
3. Extend with the current NOAA Mauna Loa monthly record (to 2025) to test
   whether the ranking holds over a period with faster growth.

## First change to try yourself

Add a seventh model, `hist_gb_calendar_leaf1`, identical to `hist_gb_calendar`
but with `HistGradientBoostingRegressor(random_state=seed, min_samples_leaf=1)`.
Predict before running: if the explanation in section 4 is right, it should
land near the random forest and still show 0% of forecasts above the training
maximum. Then update the README table and `test_reported_findings.py` so the
new number is checked like the others.
