# Mauna Loa CO2: can tree models forecast a rising series?

A small scikit-learn study of one question: **if you hand a gradient-boosting
model the date as features and ask it to forecast a series that keeps rising,
how does it compare with the simplest textbook baselines?**

The data is the Mauna Loa atmospheric CO2 record (Keeling and Whorf), weekly
from 1958 to 2001, bundled with `statsmodels`, so nothing is downloaded. It is
averaged to 526 monthly values. Every model is scored with a rolling-origin
backtest: stand at the end of 1975, 1978, ..., 1996 (8 origins), train on
everything up to that point, forecast the next 5 years, and measure mean
absolute error in ppm.

## Headline finding

Calendar-fed tree ensembles cannot forecast above the highest value they saw
in training, and on this series that makes them **no better than repeating last
year**. Removing a straight-line trend first fixes most of the damage, and the
result then ties a two-line baseline. It does not beat it.

| Model | Mean MAE (ppm) | SD across origins | Year-5 MAE | Forecasts above training max |
|---|---|---|---|---|
| `seasonal_naive_drift` (baseline: last year + average yearly rise) | **1.38** | 0.43 | 2.21 | 57.7% |
| `hist_gb_detrended` (straight line + gradient boosting on what's left) | 1.46 | 0.40 | 2.25 | 58.1% |
| `linear_trend_season` (OLS: line + one level per month) | 3.04 | 0.59 | 3.93 | 31.9% |
| `random_forest_calendar` (features: time, month) | 4.42 | 0.63 | 7.55 | **0%** |
| `seasonal_naive` (baseline: repeat last year) | 4.65 | 0.63 | 7.80 | 0% |
| `hist_gb_calendar` (features: time, month) | 5.17 | 0.66 | 8.32 | **0%** |

*8 origins (1975 to 1996, every 3 years), 5-year horizon, seed 20261215. 71.7% of
the true test months are above their window's training maximum, so a model that
cannot go above it is wrong most of the time by construction.*

- **Raw gradient boosting loses to "repeat last year" at all 8 origins**
  (mean +0.52 ppm worse, SD 0.15). Its forecast is a flat copy of one seasonal
  cycle, so its error grows by about 1.5 ppm (one year of CO2 rise) for every
  year of horizon: 2.00 ppm in year 1, 8.32 ppm in year 5.
- **Detrending first cuts the mean error from 5.17 to 1.46 ppm** and wins at all
  8 origins. The straight line carries the forecast upward; the trees only have
  to learn the seasonal shape and the recent offset from the line.
- **It still does not beat the seasonal-naive-with-drift baseline.** The baseline
  is ahead by 0.07 ppm on average (SD 0.23) and lower at 7 of 8 origins. That gap
  is far smaller than the spread, so the honest reading is "a tie": the
  boosting step adds complexity without adding accuracy here.
- **A plain linear trend is worse than both (3.04 ppm).** CO2 growth sped up over
  the record, so a straight line fitted to the whole history sits too low by the
  time it reaches the forecast window. The drift baseline sidesteps this by
  starting from the latest year's actual values.

![Forecasts from the 1996 origin](docs/figures/forecasts_last_origin.png)

The red dotted line is the highest value in the training data. The two
calendar-fed tree models stay under it for all five years.

![MAE by forecast year](docs/figures/mae_by_horizon.png)

## Why this matters beyond CO2

Tree ensembles are the default tabular model, and "add the date as a feature"
is a common first move on time-ordered data. This repo makes the consequence
concrete: a tree's prediction is an average of training targets, so it cannot
leave the range of training targets. Any series with a trend (sales, prices,
users, load) hits the same wall. The fix shown here (model the trend with
something that extrapolates, let the trees model the remainder) is standard;
the useful lesson is to **check it against a naive-with-drift baseline**,
which a single train/test split with no baseline would never reveal.

## Reproduce

Python 3.10 or newer. From the repo root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_experiment.py     # prints every table above, about 10 s
.venv/bin/python -m pytest -q          # 40 tests, about 10 s
```

`run_experiment.py` prints the tables, writes per-forecast rows to `outputs/`
(git-ignored) and regenerates both figures in `docs/figures/`.
`tests/test_reported_findings.py` re-runs the experiment and fails if any number
quoted in this README no longer matches, so the README cannot drift from the
code.

## Layout

```
run_experiment.py           one command: backtest, tables, figures
src/co2_forecast/
  data.py                   weekly -> monthly, interpolate 5 empty months
  features.py               time index and month features
  models.py                 6 forecasters, one fit/predict interface
  backtest.py               rolling-origin windows, MAE tables, paired comparison
  figures.py, report.py     plots and Markdown tables
tests/                      unit tests on a noise-free synthetic series,
                            a smoke test, and the README-numbers check
```

## Limitations

- **One series, 44 years.** The finding about tree extrapolation is general
  (it follows from how trees predict); the exact ranking of the two best models
  is specific to this smooth, steadily rising series.
- **The 8 origins are not independent.** Training sets are nested and 5-year test
  windows overlap by 2 years, so the SD across origins understates real
  uncertainty. "Lower at 7 of 8 origins" is descriptive, not a significance test.
- **No tuning.** Tree models use scikit-learn defaults (random forest with 300
  trees). Tuning cannot let a tree predict above its training range, but it
  could move `hist_gb_detrended` slightly relative to the baseline.
- **Calendar features only.** No lagged values. Feeding recent observations as
  features is the other standard way to forecast with trees; it changes the
  problem to step-by-step forecasting and is left for a follow-up.
- **5 of 526 months are interpolated** (1958 and early 1964 had no readings);
  all fall in the training data of every origin.
- **Both top models under-forecast 1998 to 2001,** when CO2 rose faster than its
  historical average. A drift estimated from the whole history reacts slowly to
  such changes.

## Data and licence

Keeling, C.D. and T.P. Whorf. 2004. *Atmospheric CO2 concentrations derived from
flask air samples at sites in the SIO network.* In Trends: A Compendium of Data
on Global Change. Carbon Dioxide Information Analysis Center, Oak Ridge National
Laboratory. Public domain; distributed with `statsmodels` as
`statsmodels.datasets.co2`.

Code: MIT licence, see [LICENSE](LICENSE).
