# Horizon Five

Can price, volume and market information available after a completed session improve the estimated probability of a positive price return over the next five sessions for selected NSE equities?

## Run the research dashboard

Start with **Prediction replay**. Choose a fictional stock and a signal date, inspect the model’s raw probability of a rise, then reveal the next five closes. The earlier forecast table stays fixed at the selected date.

Switch to **Explain forecast** to inspect how the 11 inputs contributed to that same probability. Try setting one input to its training mean while the others stay fixed.

**Forecast comparison** explores separate simulation studies on model selection and recalibration. All studies in the app use fictional equities.

**Research** opens on the locked study. Logistic regression had higher log loss than historical frequency by 0.232141 across 100 scored dates. In the separate development replay it had lower loss by 0.069411 across 40 dates. Inspect the two studies separately, compare confidence with accuracy, and check the scored and excluded dates for each development fold.

**Data quality** checks all 328 simulated equity bars and 164 benchmark closes against the replay calendar. Select **Duplicate replaces a bar** to see how 328 rows can contain only 327 distinct stock-dates. The chart keeps the original forecast schedule and scoring exclusions visible.

```powershell
python -m pip install -r requirements.txt
python examples/check_demo.py
python -m streamlit run streamlit_app.py
```

Run these commands from the project root in a fresh Python 3.13 environment. If you already have the development environment, skip the install. The demo reads seven reviewed synthetic files. **Reset** returns only your session to the original replay and hides the outcome. [Public demo checks and developer setup](docs/public-demo.md).

[Replay guide](docs/replay.md) · [Explanation guide](docs/explanations.md) · [Comparison guide](docs/dashboard.md) · [Research guide](docs/research.md) · [Data quality guide](docs/quality-workspace.md) · [Evidence and limitations](docs/market-review.md). No credentials, training run or market archive required.

Before pushing a demo change, stage the intended files and run `python examples/check_release.py`. The [release checklist](docs/public-demo.md#release-check-before-pushing) covers the Git index, public inputs, disclosure settings and browser tests.

## Research history

**Phase 18A · Research integrity audit.** The training code now rejects mismatched synthetic features even when seeds and dates agree. All 2,256,000 fixed logistic forecasts across three development studies matched their reconstructed probabilities. Run `python examples/audit_reference.py` for a temporary rehearsal. [Findings, evidence and limitations](docs/research-audit.md)

**Phase 16H · Can the pilot support NSE forecasts?** The three-stock pilot spans at most 58 signal dates per stock. Daily units, action coverage, historical identifiers and when observations became available remain unresolved. The public demo will use synthetic results. Run `python examples/check_market_review.py` for the offline exercise. [Source review, request check and private comparison](docs/market-review.md)

**Phase 16G.2 · Keep the raw probabilities.** Across 20 weak synthetic paths the sigmoid policy changed average log loss by +0.001507 versus the original logistic model. The registered 95% interval [−0.000199, +0.003372] includes zero. Historical frequency had the lowest mean loss in both the null and weak cases. We retain the raw scores for development and make no claim that they are calibrated for NSE equities. [Results](docs/recalibration-results.md) · [Interpretation and replay](docs/recalibration-run.md)

**Phase 16G.1 · Can we trust the probabilities?** The [calibration rehearsal](docs/recalibration.md) keeps the original logistic model fixed and checks a sigmoid fitted on a separate, earlier block. Run `python examples/check_recalibration.py` for the engineering check. Its counts describe how often the mapping was usable. The [new study protocol](docs/recalibration-protocol.json) defines how to test whether it helps.

**Phase 16F.2 · Did model selection help?** On weak synthetic signals, the selector beat fixed logistic regression on 13 of 20 paths. Larger losses on the other seven left the mean log-loss difference at +0.000150, with a 95% interval of [−0.001060, +0.001610]. The comparison was inconclusive. Selection beat historical frequency on only 5 of 20 weak paths. [See all results](docs/selection-results.md) or [verify the run](docs/selection-run.md).

**Phase 16F.1 · Nested model selection.** The [selection protocol](docs/nested-selection.md) fixed the eight candidates, two earlier validation windows, tie rule and primary comparison before the new synthetic study.

**Phase 16E.2 · How much signal did the model recover?** In 20 paired synthetic markets the original logistic model beat historical frequency in 2 null, 3 weak and 18 strong cases. Its mean log-loss difference improved by 0.003612 from null to strong. The count model had access to the designed predictor. It learned the rule more closely and suffered a larger loss when the rule reversed. [Read the results](docs/paired-results.md) or [reproduce the study](docs/paired-run.md).

**Phase 16E.1 · Paired signal controls.** [The study protocol](docs/paired-controls.md) fixes the scenarios and comparisons before the 20-seed run. The offline check uses engineering seed 42 to test the simulator. It produces no model results.

**Phase 16D.2 · Faster synthetic features.** The [matrix benchmark](docs/expansion-matrix.md) checks 11 trailing features against QuantLens and verifies five chronological logistic fits on a single engineering simulation.

**Phase 16D.1 · Expanded synthetic schedule.** [The coverage check](docs/expansion-clock.md) follows every requested stock and session through five chronological folds. It uses constant 0.5 test inputs to verify accounting and simulated outages. No performance comparison runs in this step.

**Phase 16 · Completed synthetic evaluation.** On one simulated path with no planted effect, the frozen logistic model had higher log loss than frequency and momentum. The [audit](docs/phase-16c-audit.md) records the result and limitations. The [evaluation guide](docs/locked-evaluation.md) explains the preserved local receipt. CI uses the rehearsal only.

**Phase 15 · Model reload and P4 development export.** The [inference guide](docs/inference.md) traces a fictional forecast from its last training label through the earliest simulated entry. The replay verifies 120 forecasts across four fold-specific models.

The [development report](docs/uncertainty.md) compares six forecast variants with two baselines. The [frozen evaluation plan](docs/synthetic-lock.json) describes the completed single simulation. The [expansion proposal](docs/synthetic-expansion-plan.md) covers a separate development study.

**Upstox pilot closed.** The [data decision](docs/upstox-decision.md) keeps Upstox as a private comparison source. The pilot did not establish the price, volume, event history and historical availability required for real training. All reported model comparisons use fictional equities. The 2024–2025 test period remains sealed.

The primary comparison is out-of-sample log loss against a historical-frequency forecast. A simple momentum forecast provides a second benchmark in the full study. A negative or inconclusive result is a valid outcome.

## Run the experiment

Use Python 3.13 in a fresh virtual environment. Installation downloads the pinned QuantLens 1.1.0 wheel from its GitHub release. After installation the synthetic experiments run offline without credentials.

```sh
python -m pip install -e ".[dev]"
python examples/first_model.py
python examples/first_model.py --seed 42 --runs 10
```

The model sees one feature, the number of high-volume days among the last five. In a simulation where volume affects later prices, the model improves on the baseline. Reuse those exact probabilities on a matched simulation with the relationship reversed and the same model loses to the baseline in all ten runs.

![Synthetic out-of-sample log loss differences over seeds 42–51](docs/figures/Horizon-Five-First-Model.png)

[Experiment design, reproduction and limitations](docs/first-model.md) · [Signal construction](docs/planted-signal.md)

## Replay a data correction

Run `python examples/check_snapshots.py` to reconstruct three synthetic snapshots from a temporary SQLite and Parquet archive. First a stock close changes, then the benchmark changes. The second correction reverses relative performance even though the stock return stays positive.

[Dataset identities](docs/catalog.md) · [Immutable files](docs/parquet.md) · [Snapshot design and replay](docs/snapshots.md)

## Test an incremental update

Run `python examples/check_sync.py` offline. A synthetic archive grows from 20 to 25 sessions. A short refresh catches a recent stock correction and misses an older index revision. A full read finds the older change. The exercise moves the archive and replays all three snapshots.

[Refresh options, integrity checks and limitations](docs/sync.md)

## Check corporate actions

Run `python examples/check_actions.py` offline to compare a split, a bonus and a cash dividend. The optional [private January evidence check](docs/corporate-actions.md) compares the TCS event with an NSE circular. It leaves every candle unchanged. Real-data training remains on hold.

## Reconstruct comparable prices

Run `python examples/check_adjustments.py` offline. A fictional split and bonus turn an apparent 66% loss into a 2% gain. The exercise also removes the fifth close to check that the next price cannot replace it. The [2023 pilot calendar and adjustment rules](docs/adjustments.md) explain the boundaries of this experiment.

## Check research eligibility

Run `python examples/check_readiness.py` offline to test the 60-session liquidity rule, a missing bar and an identifier change on fictional stocks. The [frozen plan and pilot quality report](docs/readiness.md) distinguish 12 candidates, three pilot symbols and zero real admissions. The January pilot remains on hold.

## Build five-session outcomes

Run `python examples/check_targets.py` offline. The exercise scores 48 of 63 fictional forecasts at month-end, preserves 15 pending rows and tests a missing fifth close. A separate cutoff check removes overlapping labels across stocks. See [target definition, maturity and audit reasons](docs/targets.md).

## Build signal-time features

Run `python examples/check_features.py` offline. A changed future close flips a fictional target while all 11 earlier inputs remain identical. The [feature definitions and timing rules](docs/features.md) cover the 60-session window, QuantLens integration and missing data policy.

## Check temporal validation

Run `python examples/check_walk_forward.py` for four expanding folds on a fictional two-stock panel. The [split rules and audit](docs/walk-forward.md) explain how the example purges crossing labels, checks availability and isolates calibration. Only the 2023 pilot calendar is used. The final 2024–2025 period stays sealed.

## Compare probability baselines

Run `python examples/check_baselines.py --save` offline to compare historical frequency, momentum and logistic regression on the same dates. The [benchmark protocol](docs/baselines.md) explains date weighting, unscored predictions and the local JSON record in `runs/`. All probabilities in this experiment are synthetic and uncalibrated.

## Inspect forecast quality

Run `python examples/check_evaluation.py --save` to reproduce the synthetic comparison and save a self-contained HTML report and machine-readable JSON in `runs/`. Open the HTML file locally. Switch between pooled and per-fold scores to inspect calibration, the precision–recall curve and confusion counts. [Evaluation conventions](docs/evaluation.md) cover score weighting and undefined metrics.

## Compare logistic regression, Random Forest and XGBoost

Run `python examples/check_trees.py --save` for a five-way comparison against both rate benchmarks. The [fixed search protocol](docs/tree-protocol.md) limits each fitted family to three configurations. Only earlier evaluation windows completed before the calibration boundary can influence a choice. The [synthetic study](docs/trees.md) explains the train-to-validation gaps and the saved run. The Phase 11 HTML example remains the original three-model diagnostic.

## Check calibration and explain errors

Run `python examples/check_calibration.py --save` offline. A fresh sigmoid uses only the reserved outcomes in its own fold. The [prespecified procedure](docs/calibration-protocol.md) keeps the original forecasts when the fit is unusable. The [results and worked example](docs/calibration.md) cover a shift in outcome frequencies, shared model errors, correlated indicators and feature-group tests. The public workflow still uses synthetic inputs. See the [private data admission checks](docs/readiness.md) before considering real training.

## Check forecast stability

Run `python examples/check_uncertainty.py --save` for a local HTML report and JSON record. Review all four development folds, every fifth scheduled date, confidence and market regime slices, and separate long simulations with known signal changes. The [evidence plan](docs/uncertainty-protocol.md) explains why the 40 scored development dates cannot support a continuous 20-session bootstrap. No credentials or real data are used.

## Reproduce the synthetic forecasts

Run `python examples/check_inference.py --save` to fit and reload each development model and verify the CSV and Parquet exports. Run the printed `--verify` command to reproduce the saved decisions without refitting. The [P4 development contract](docs/inference.md) separates historical signal time from actual generation time. Real training and final trading research stay blocked.

## Rehearse the frozen evaluation

Run `python examples/check_final.py --rehearse` to test the complete path in temporary storage. This is a development check on fictional data. Use `python examples/check_final.py --report` to verify an existing local result without generating another simulation. Consult the [one-attempt procedure](docs/locked-evaluation.md) before conducting the reserved exercise.

## Check the private data workflow

Run `python examples/check_real_data.py` for three offline checks using invented values. The [private pilot instructions](docs/real-data.md) cover the separate January–June 2023 archive, comparison against January and optional corporate-action probes. A successful audit confirms file integrity and coverage only. The 2024–2025 holdout remains sealed.

Run `python examples/check_issuer.py` for five fictional monthly comparisons. The [issuer checks](docs/issuer-checks.md) explain why the price columns differ by company, which volumes can be independently compared and why even an exact match leaves training on hold.

## Verify the pipeline

```sh
python examples/check_data_quality.py
python -m ruff check src tests examples
python -m ruff format --check src tests examples
python -m coverage run -m pytest -q
python -m coverage report -m
```

## Research notes

- [Forecast definition and evaluation protocol](docs/research-protocol.md)
- [Decision log](docs/decisions.md)
- [Market and sector correlations](docs/synthetic-market.md)
- [Calendar alignment and data corruption](docs/data-quality.md)

## Private acquisition pilot

The [January 2023 check](docs/acquisition-pilot.md) validates TCS, ICICIBANK and RELIANCE against an independent session schedule, keeps Nifty 50 separate and checks that two TCS date partitions reproduce the monthly response. The live command is optional and local. It saves no candles or credentials. Price adjustments and volume units remain unverified.

## Data boundaries

Read the [provider terms register and pilot plan](docs/data-access.md). In a Git checkout, run `python examples/check_data_boundary.py` before introducing local data and again after staging changes. This checks paths only. Review staged content locally before every push.

The public examples use fictional securities and independently generated synthetic data. Real market data, credentials, fitted private models and prediction exports stay local. The synthetic experiment tests the research method. It gives no evidence of an NSE trading edge. This project will neither recommend trades nor place orders.
