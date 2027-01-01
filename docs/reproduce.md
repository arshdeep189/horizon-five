# Reproduce a Horizon Five result

[Overview](../README.md) · [Architecture](architecture.md) · [Decision log](decisions.md)

Choose the question first. Each route below uses synthetic data. Keep local run folders out of Git.

| Goal | What you need | Where to start |
| --- | --- | --- |
| Inspect the published forecasts | Python 3.13 and the four direct demo dependencies | [Dashboard setup](../README.md#run-locally) |
| Verify the development scores | The research environment and a source checkout | [Replay checks](#verify-the-development-replay) |
| Test a model change against a known signal | The research environment and the relevant study protocol | [Controlled studies](#compare-the-controlled-studies) |
| Inspect the completed locked result | [Published aggregate data](research-locked.json) | [Locked evidence](#read-the-locked-result) |

## Install the research package

Start in the repository root after cloning. Use a fresh Python 3.13 virtual environment or an existing Horizon Five development environment. The following commands assume `python` points to that environment.

```sh
python -m pip install -e ".[dev]"
python -m pip check
```

Installation needs network access to fetch the packages, including the [QuantLens 1.1.0 wheel](https://github.com/arshdeep189/technical-analysis-screener/releases/tag/v1.1.0). The [package configuration](../pyproject.toml) pins its digest. The synthetic examples can run offline after installation. Use the repository root for the commands below because the wheel contains the Python package while examples and published records live in the checkout.

**Windows without activation.** If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` after creating the environment with `py -3.13 -m venv .venv`. On macOS and Linux, create it with `python3.13 -m venv .venv` and use `.venv/bin/python`.

## Verify the development replay

```sh
python examples/check_features.py
python examples/check_walk_forward.py
python examples/check_research.py
python examples/check_inference.py
```

| Step | Expected observation | Why it matters |
| --- | --- | --- |
| [Features](features.md) | Changing a later close flips a label while all 11 earlier inputs stay unchanged. | This test catches leakage from the changed price into the earlier features. |
| [Walk-forward splits](walk-forward.md) | Fitting rows increase from 50 to 80, 110 and 140. Changing future features leaves the fitted scaler unchanged. | Each fit uses only its earlier history. |
| [Research summary](research.md) | 120 issued, 80 scored, 40 boundary exclusions and 15 development views. | Four folds each cover 15 signal dates for two stocks. Only ten dates per fold have in-window endpoints. |
| [Inference](inference.md) | Four restored models and 120 forecasts round-trip through CSV and Parquet. | The inference pipeline can replay saved decisions without accessing future outcomes. |

To keep a local example for a backtesting adapter, run `python examples/check_inference.py --save`. Copy the exact `--verify` command printed by that run. It reloads the saved models without refitting. The [reader](../src/horizon_five/handoff.py) accepts only `synthetic_development`. A new save gets a new run ID because generation time is part of the record.

The dashboard uses the [public replay](forecast-replay.json) directly. Use [Prediction replay](replay.md) to compare a match, a miss and an exclusion. In [Explain forecast](explanations.md), contributions sum to the model score in log odds. Changing one input is a sensitivity check and cannot establish causation.

## Read the locked result

The [one-attempt evaluation](locked-evaluation.md) is complete. The public JSON contains rounded aggregate metrics, the protocol ID and a receipt identifier. The original forecast rows and model card stay in the owner's local run folder.

Open **Research → Locked study → Frequency** to inspect the primary comparison. Logistic regression had higher log loss than frequency by 0.232141. Switch to **Momentum** for the secondary gap of 0.227837. The [audit](phase-16c-audit.md) explains why the overlapping outcomes and common market shocks matter.

- `python examples/check_research.py` checks the public summary digest and rebuilds the development views. It cannot reconstruct the locked observations from the summary.
- `python examples/check_final.py --rehearse` tests the evaluation machinery on development seed 42 in temporary storage. Expect 210 forecasts and 200 scores. This checks the software on a known path. It provides no new evidence of forecasting skill.
- Only a checkout holding the original receipt can run `python examples/check_research.py --verify-locked` to compare the published aggregates against that run. Preserve the original evidence if verification fails. Do not repeat the reserved simulation.

## Compare the controlled studies

The [expanded schedule](expansion-clock.md) contains 12 fictional stocks and 2,500 simulated sessions. Run `python examples/check_expansion.py` to account for all 12,000 scheduled forecasts across five outer folds. The [matrix check](expansion-matrix.md) compares 322,212 feature values against the reference implementation when invoked with `python examples/check_matrix.py --full-reference`.

Each row below is a separate development question. The commands rehearse the process on engineering seed 42. The linked reports cover the original 20-seed studies. Rehearsal output will differ from published study estimates.

| Study and rehearsal | Registered comparison | Mean log-loss difference and 95% interval |
| --- | --- | --- |
| [Planted signal](paired-run.md) · `python examples/run_paired.py --rehearse` | Change in logistic loss relative to frequency, strong signal minus no signal | [−0.003612, interval −0.004063 to −0.003157](paired-results.md) |
| [Nested selection](selection-run.md) · `python examples/run_selection.py --rehearse` | Selected model minus fixed logistic, weak signal | [+0.000150, interval −0.001060 to +0.001610](selection-results.md) |
| [Recalibration](recalibration-run.md) · `python examples/run_recalibration.py --rehearse` | Sigmoid policy minus raw logistic, weak signal | [+0.001507, interval −0.000199 to +0.003372](recalibration-results.md) |

The first interval measures how much **relative loss changed** when the simulator introduced a strong signal. It does not measure the strong case alone. The other two intervals include zero. The [comparison dashboard](dashboard.md) labels exploratory views separately.

To inspect the [research integrity repair](research-audit.md), run `python examples/audit_reference.py`. The temporary rehearsal checks 40,800 fixed logistic forecasts across 17 scenario and fold combinations. Matching all 2,256,000 original reference forecasts requires the three original development archives. A fresh checkout contains the reports and review code, without those local archives.

## Explore individual components

Run each command from the repository root with the research environment. The commands below use synthetic examples without provider credentials. The `--save` option on the baseline, evaluation, tree, calibration and uncertainty examples retains local results under `runs/`.

| Question | Command | Guide |
| --- | --- | --- |
| Can the model learn a known volume rule and fail when it reverses? | `python examples/first_model.py --seed 42 --runs 10` | [First model](first-model.md) · [Signal](planted-signal.md) · [Shared shocks](synthetic-market.md) |
| How does a missing stock-date differ from a duplicate? | `python examples/check_data_quality.py` | [Validation](data-quality.md) · [Interactive cases](quality-workspace.md) |
| How do we replay a corrected close? | `python examples/check_snapshots.py` | [Catalog](catalog.md) · [Parquet](parquet.md) · [Snapshots](snapshots.md) |
| When can an incremental refresh miss a correction? | `python examples/check_sync.py` | [Sync and reconciliation](sync.md) |
| How do splits, bonuses and dividends differ? | `python examples/check_actions.py` | [Corporate actions](corporate-actions.md) |
| What happens to prices and volumes after a share change? | `python examples/check_adjustments.py` | [Comparable units](adjustments.md) |
| Which stock-dates can receive a forecast? | `python examples/check_readiness.py` | [Eligibility](readiness.md) |
| Why must a missing fifth close stay unknown? | `python examples/check_targets.py` | [Target and maturity](targets.md) |
| How are the two benchmark probabilities estimated? | `python examples/check_baselines.py` | [Baselines](baselines.md) |
| How do ranking, calibration and classification differ? | `python examples/check_evaluation.py --save` | [Metrics and local HTML report](evaluation.md) |
| How do tree ensembles compare with logistic regression? | `python examples/check_trees.py` | [Search protocol](tree-protocol.md) · [Results](trees.md) |
| How do calibration and feature ablation affect errors? | `python examples/check_calibration.py` | [Procedure](calibration-protocol.md) · [Diagnostics](calibration.md) |
| How stable are results across dates and regimes? | `python examples/check_uncertainty.py` | [Evidence plan](uncertainty-protocol.md) · [Findings](uncertainty.md) |

[The private acquisition pilot](acquisition-pilot.md) has separate data restrictions. For offline examples, use `python examples/check_real_data.py`, `python examples/check_issuer.py` and `python examples/check_market_review.py` without private options. The [history](real-data.md), [issuer checks](issuer-checks.md), [data access register](data-access.md) and [Upstox decision](upstox-decision.md) explain why complete calendar coverage alone cannot justify training. The [real-market proposal](research-protocol.md) reserves 2024–2025 for a separate evaluation. No real-market holdout result is reported.

## Verify the checkout

```sh
python -m ruff check src tests examples streamlit_app.py
python -m ruff format --check src tests examples streamlit_app.py
python -m coverage run -m pytest -q
python -m coverage report -m
python examples/check_demo.py
```

Coverage measures the Python package, including branches. It cannot show whether a forecast generalizes. The [workflow](../.github/workflows/horizon-five-quality.yml) also tests the wheel and the dashboard-only environment. Before pushing changes, follow the [release checklist](public-demo.md#release-check-before-pushing) and inspect the staged diff locally.
