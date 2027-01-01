# Horizon Five

**Forecasting the probability of a positive five-session stock return**

Horizon Five compares logistic regression, Random Forest and XGBoost with [historical frequency and momentum](docs/baselines.md). Explore individual forecasts in Streamlit or reproduce the walk-forward experiments in Python.

**Synthetic data only.** All published forecasts concern fictional stocks. [Real NSE training remains on hold](docs/market-review.md).

[**Open the live demo**](https://horizon-five.streamlit.app/) · [Run locally](#run-locally) · [Research results](#research-results) · [Architecture](docs/architecture.md) · [Reproduce the studies](docs/reproduce.md) · [CI runs](https://github.com/arshdeep189/horizon-five/actions/workflows/horizon-five-quality.yml)

How reliable were the model’s most optimistic forecasts? In a simulation reserved for evaluation, 17 estimates fell in the 80–100% band. Logistic regression predicted an **86.8%** chance of a rise on average. Prices rose in **6 of 17 cases (35.3%)**. That small sample illustrates the calibration problem explored below.

[![Locked synthetic study comparing predicted probabilities with observed up rates in five bands](docs/figures/locked-study.png)](docs/research.md)

## Run locally

Use Python 3.13 and Git. The dashboard reads seven synthetic files included in the repository. It needs no credentials, market downloads or training run.

```sh
git clone https://github.com/arshdeep189/horizon-five.git
cd horizon-five
```

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

<details>
<summary><strong>macOS and Linux</strong></summary>

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

</details>

Open the local URL Streamlit prints. For a checkout with the research dependencies already installed, run `python -m streamlit run streamlit_app.py` in that environment.

### Research package

[Release notes](CHANGELOG.md) · [Research setup](docs/reproduce.md#install-the-research-package)

The wheel installs the Python modules for use in your own code. Use the matching source checkout for the dashboard, examples, protocols and saved results. The hosted demo follows `main`, so use a tagged checkout when citing a specific version.

### Try a forecast

1. In **Prediction replay**, choose ALPHA on 23 August 2023. Reveal the outcome to see what followed the model’s 79.6% estimate. Then try 12 June for a miss.
2. In **Explain forecast**, inspect how each of the 11 inputs changed the logistic score. Set one input to its training mean and see how the probability changes with everything else fixed.
3. In **Data quality**, choose **Duplicate replaces a bar**. The panel still has 328 rows, but only 327 distinct stock-date pairs.

[Replay screenshot](docs/figures/prediction-replay.png) · [All five workspaces](docs/public-demo.md) · [Research environment](docs/reproduce.md#install-the-research-package)

## Research results

**Logistic regression beat both benchmarks in development and lost to both in the locked simulation.** Each cell under a model name shows log loss. This score penalizes confident mistakes. Lower is better.

| Synthetic study | Scored forecasts | Dates | Historical frequency | Momentum | Logistic regression |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Locked simulation](docs/research-locked.json) | 200 | 100 | **0.693147** | 0.697451 | 0.925288 |
| [Development replay](docs/research-development.json) | 80 | 40 | 0.659979 | 0.699825 | **0.590568** |

The [locked protocol](docs/synthetic-lock.json) fixed the model and scoring rules before one simulation with no planted signal. The primary benchmark predicted the smoothed fraction of positive returns in the training data. Logistic regression had **0.232141 higher log loss** than this benchmark. The paired 95% block-bootstrap interval was **[+0.130788, +0.328953]**. It describes uncertainty on that path, conditional on the fitted model. The two studies used different paths and training schedules, so their results cannot isolate a single cause for the reversal.

### What happened when we planted a signal?

In the [controlled simulations](docs/paired-controls.md), volume above 100,000 shares raised the opening price five sessions later relative to an otherwise identical path. Volume at or below that threshold lowered it. The reference model saw volume relative to a trailing average, so it had to learn from an imperfect proxy.

Three development studies used 12 fictional stocks and 20 seeds each. Open **Forecast comparison** to explore selection and recalibration one simulation at a time.

| Question | Finding |
| --- | --- |
| [Could logistic regression recover the signal?](docs/paired-results.md) | It beat frequency on 2 of 20 paths without a signal, 3 with a weak signal and 18 with a strong signal. |
| [Did choosing among eight candidates help?](docs/selection-results.md) | Under a weak signal, selection beat fixed logistic regression on 13 of 20 paths. Larger losses on the other seven left the mean difference at +0.000150. The interval included zero. |
| [Did sigmoid recalibration help?](docs/recalibration-results.md) | Under a weak signal, the mean change in log loss was +0.001507. The interval included zero. The replay shows raw probabilities. |

## How the evaluation works

- **Timing.** Build [11 features](docs/features.md) through session `t` for a decision at 08:30 IST before the next open. The [target](docs/targets.md) is 1 if the close at `t+5` is strictly higher after split and bonus adjustments, and 0 for a tie or loss. Cash dividends are excluded. A missing endpoint stays unknown.
- **Leakage controls.** Keep every stock on the same side of a date boundary. Purge labels that cross it, fit scaling on training rows only and select models on earlier validation windows.
- **Dependence.** Average paired losses across stocks within a date, then across dates. Five-session returns overlap. The locked study resamples blocks of dates. The multi-seed studies resample whole paired simulations.

The reference close precedes any possible entry. A correct direction can still lose money after an overnight gap. The [development export](docs/inference.md) records the earliest simulated entry separately. The studies measure forecast quality. Trading profitability remains untested.

## Engineering highlights

- [Data pipeline](docs/architecture.md) · Scheduled OHLCV validation, corporate actions, immutable Parquet snapshots and a SQLite catalog.
- [Model experiments](docs/nested-selection.md) · QuantLens indicators, scikit-learn pipelines, Random Forest and XGBoost.
- [Integrity audit](docs/research-audit.md) · Swapping feature tables between simulations exposed a validation gap. The repaired code rejects the swap. A separate audit reproduced all 2,256,000 fixed logistic probabilities from three development archives.
- [Quality checks](.github/workflows/horizon-five-quality.yml) · GitHub Actions tests an editable install, a built wheel and a separate dashboard environment. [Release checklist](docs/public-demo.md#release-check-before-pushing)
