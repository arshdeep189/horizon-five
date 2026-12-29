# Horizon Five · Phase 16C research audit

29 December 2026 · [Reviewed revision 7b1d948](https://github.com/arshdeep189/horizon-five/tree/7b1d94805eb27d15982090432ab2e3b5363bcb20) · [Quality run 31](https://github.com/arshdeep189/horizon-five/actions/runs/52471104393)

**Decision — preserve the locked result and build a separate synthetic development study.** First make the session calendar, requested universe and reasons for exclusion explicit throughout the pipeline. Keep the original 11 inputs as the reference. A higher score is unnecessary for this milestone. The project has yet to establish a calibrated or useful NSE forecast.

## Evidence and limits

The review used a fresh GitHub archive of the revision above. It covered the path from market inputs to evaluation and export, reviewed the experiment plans and CI, and ran the repository suite in Python 3.13.5 on Linux. The conclusions below distinguish reproduced development measurements from the completed model card supplied by the experiment owner. The owner's local result folder was unavailable. The review did not reopen the reserved simulation, query a provider, inspect private prices or access the real test period.

| Check | Result | What it establishes |
|---|---|---|
| Existing suite | 1,034 passed | Regression checks on the reviewed source |
| Package coverage | 3,699 statements and 1,058 branches, zero missed | Execution of measured package paths. Examples and external dependencies are outside this measurement |
| Packaging | Wheel built, dependency consistency passed | Build and environment consistency on this machine. The GitHub workflow also tested the installed wheel |
| Static checks | Ruff clean, 116 original Python files formatted | Lint and formatting only |
| Data boundary | 10 probes, zero reserved paths in the reconstructed Git index | Path checks only. File contents and historical commits need separate review |
| Phase 16C additions | 13 tests passed separately, 1,047 tests collected together, 119 Python files pass Ruff and formatting | Checks arithmetic, input alignment, edge cases and receipt handling. No new dependency |

The source covers 48 package files. The 38 original test files contain 447 test functions, many parametrized. Passing cases show exercised behavior. The number of statistically independent experiments is a separate question.

## Results that should stay visible

| Evidence | Development pilot | Locked simulation |
|---|---:|---:|
| Scored dates | 40 in four windows | 100 in one window |
| Scored stock-dates | 80 | 200 |
| Frequency log loss | 0.659979 | 0.693147 |
| Momentum log loss | 0.699825 | 0.697451 |
| Logistic log loss | 0.590568 | 0.925288 |
| Logistic minus frequency | −0.069411 | +0.232141 |

The development numbers were reproduced using seed 42. The right column comes from the owner's verified model card. Its receipt begins `0c977ac6b305`. The 95% paired interval versus frequency was [+0.130788, +0.328953]. Versus momentum the loss gap was +0.227837 with interval [+0.132253, +0.318811]. Positive values favor the benchmark. The original direction holds across the three block lengths and the five offsets. The offsets reuse outcomes and do not supply five independent replications.

The two studies use different simulated paths, fitting histories and scoring windows. Their difference cannot isolate overfitting. The locked generator has zero drift and independent future shocks through time. Under its ideal continuous distribution the conditional up probability is 0.5. A constant 0.5 achieves expected log loss ln(2), approximately 0.693147. Sampling noise can make a fitted model appear attractive in development. A proper check asks how often this happens across independently generated paths with the same evaluation rules.

The 5,000 bootstrap draws quantify variation within the one recorded path, conditional on a fitted model and assumptions about dependence. They do not create new fitted models or independent markets. Even the 110 fitting examples represent just 55 dates, with shared market shocks and overlapping five-session labels.

### Correction to the high-confidence interpretation

In the locked result, 38 of 101 high-confidence predictions were right. The mean confidence was 80.21% and the accuracy was 37.62%. That gap is directly observable. The earlier estimate that this group explained approximately 93% of excess loss is withdrawn.

The group table averages the stocks in a group within each date, then averages the dates represented in that group. The number of group members changes across dates. Multiplying those means by row counts gives a total of **0.237720** using the displayed numbers. The official difference is **0.232141**. The mismatch exceeds rounding error. Each group statistic can be valid individually while the proposed aggregation is wrong.

For an additive breakdown, keep every scored row's weight in the full comparison. With D scored dates and n(t) paired stocks on date t, each row contributes its logistic loss minus its frequency loss divided by D × n(t). Sum these contributions by band. For example, a day with two scored stocks assigns each 1/200 in a 100-date study, even if only one stock is HIGH. The signed shares may be negative or exceed 100% when groups offset each other. An effectively zero total has no meaningful share.

The new read-only check reconciles every date and the total with the saved primary comparison. It cannot derive the exact shares from the printed card alone. The frozen forecasts, confidence boundaries and verdict remain unchanged.

## Findings in priority order

### 1 · Before scaling — decouple the session calendar and preserve the pilot

The generator already supports many symbols and long histories. The 2023 exchange schedule has 246 sessions and explicitly rejects other years. Target validation, fitting folds, eligibility, evaluation, regime labels and persistence also embed that schedule or the pilot symbols. Changing a session count in the generator cannot expand this system end to end.

Use an explicit synthetic schedule with a unique identifier and independent session ordinals. Route the date-dependent operations through that schedule. Preserve the pilot's checks and its protocol hashes. Changing modules included in a saved bundle's implementation fingerprint can also break replay. Keep the historical reader available at the original revision.

**Accept when** the seed-42 reference outputs remain reproducible, a missing bar never moves an endpoint, and the longer study requires no fabricated exchange dates or relaxed real-data safeguards.

Evidence in `data/calendar.py`, `data/universe.py`, `targets.py`, `walk_forward.py`, `evidence.py` and `persistence.py` under `src/horizon_five`.

### 2 · Before scaling — carry all requested keys through development

A controlled outage on 6 June 2023 removed the evidence book for one or both stocks at signal time. The feature builder correctly returned `MISSING_EVIDENCE`. The development pipeline passed only ready keys onward. Its final reasons contained only USED and OVERLAP.

| Missing books | Scheduled | Forecasts | Scored | Scored dates | Earlier exclusions shown in final reasons |
|---:|---:|---:|---:|---:|---:|
| 0 | 120 | 120 | 80 | 40 | 0 |
| 1 | 120 | 119 | 79 | 40 | 0 |
| 2 | 120 | 118 | 78 | 39 | 0 |

This is a reporting limitation in the development route. The eligible-only metrics answer a narrower question. The original walk-forward guide asks the caller to retain the eligibility audit separately. The locked study already retains the requested grid and correctly reported all 210 eligible rows. Its result is unaffected.

**Accept when** the study explains every scheduled row, reports forecast and outcome coverage separately, keeps dates with zero eligible rows visible, and suppresses continuous-date intervals across holes. Reuse the pattern in `final_study._features` and `_summarize`. Keep abstentions out of training and probability scores.

### 3 · Before signal testing — preserve volume units and distinguish the models

The long-running controls in `stress.py` and `lab.py` fit one known input, the trailing five-day count of volume above 100,000 native shares. The primary model uses today's volume divided by the preceding 20-day mean. These inputs contain different information.

The pilot multiplies share volume by 30 for its liquidity exercise. On the 164-session development fixture the 320 complete five-day windows span counts 0 through 5 in native units. Applying the original threshold directly to scaled shares yields **5 in all 320 windows**. A new signal-recovery test could accidentally destroy its only useful predictor. The original laboratory uses native units correctly.

**Accept when** the native count and a unit-adjusted equivalent match on every key. The direct count must remain a separately identified diagnostic comparator. Keep the candidate's feature schema unchanged in the first experiment.

### 4 · Before model selection — distinguish skill, calibration and chance

The existing chronological search has nine configurations. Only two earlier evaluation windows can inform even the fourth selection. The original sigmoid calibration step had only ten scored dates per fold and sometimes fell back to the raw model. The locked study used raw probabilities. Its ROC-AUC of 0.4139 and fitted calibration slope of −0.258543 indicate poor ranking and a negative association on that path. A monotone recalibration cannot correct an inverted ordering. Flipping predictions after seeing these outcomes would consume the same evidence twice.

**Accept when** the development study keeps one fixed reference, uses independent simulations, summarizes outcomes across all paths including failures, then tests proposed changes on disjoint later observations. Keep raw and calibrated scores side by side. Label raw probabilities explicitly. A calibration method may legitimately lose.

### 5 · Before real-market work — reconcile the data specification

The pilot checks raw OHLCV, a separate benchmark, versioned snapshots and corporate actions. A complete archive still needs evidence for identifiers, original availability, revisions, prices, volume and event coverage before it can support the dated research protocol. The frozen universe lists MARUTI and M&M for autos. Check that any incoming data request matches the frozen membership or record a new decision before examining outcomes. The small pilot request in `docs/nse-request.md` covers a distinct validation task.

Record the scope of permitted work separately for storage, training, display, models and exports. No provider rights were re-evaluated in this audit. The fixed candidate list retains survivorship limitations. Keep 2024–2025 sealed and the Upstox pilot on its existing comparison-only scope.

**Accept when** an outcome-blind admission report has evidence for each requested security, date and benchmark convention, reviewed permissions, rejection reasons, and a versioned data manifest. An honest hold is an acceptable outcome.

## What to keep, extend or defer

| Original P5 goal | Assessment at this revision | Next acceptance check |
|---|---|---|
| Inputs, features and labels | Raw/adjusted separation, five-session endpoints, QuantLens reuse and exact split factors are valuable | Preserve 60-bar semantics and all 11 feature definitions across calendar changes |
| Leakage protection | Examined callers purge crossing labels, fit scalers inside training, and compare maturity to deadlines | Perturb future bars, identities, actions and labels and verify unchanged earlier forecasts across the new path |
| Research evaluation | Paired date losses, bootstrap, confidence diagnostics and several metrics exist | Show coverage before exclusions and distinguish trial variation from within-path uncertainty |
| Explainability | Coefficients, ablation and group perturbation exist. The ten-date exchange has only one possible block swap | Estimate stability across folds and seeds before adding more interpretation tools |
| Model persistence and P4 | Four synthetic logistic bundles and retrospective CSV/Parquet handoff | Reproduce any new winning pipeline including calibration. Keep generation time, signal time and earliest entry distinct |
| Reproducibility | CI exercises editable and wheel installs on Ubuntu. Several dependencies use ranges. Coverage is displayed without a failure threshold | Record resolved environments, add a Windows smoke test and an explicit coverage policy before release |
| Dashboard and release | No Streamlit entry point in this revision. The README describes the pre-result state | Publish reviewed synthetic summaries with scope, run identity and negative results. Keep local runs, private files and credentials outside Git |
| Personal analysis | No validated real forecast | Require verified data and a separate frozen evaluation. A correct directional call does not determine executable profit |

## Reproduce the audit

From a Python 3.13 project environment, apply the five additive files. The first command reproduces the feature, volume and outage checks using only development seed 42. It recomputes 2,310 feature values from 210 rows using independent scalar formulas. Maximum absolute error in the audit environment was 9.11 × 10⁻¹⁶. Small numerical differences may vary by machine.

```powershell
python examples/audit_development.py
python -m pytest -q tests/test_loss_attribution.py
python -m ruff check src tests examples
python -m ruff format --check src tests examples
python examples/check_data_boundary.py
```

Only the owner of the original receipt should use the following command against the existing local folder. The optional `--receipt` argument accepts the full ID recorded separately from that folder. Missing, incomplete or inconsistent records should be preserved for investigation.

```powershell
python -B examples/check_loss_attribution.py
```

Expected group sizes are 41, 58 and 101. The total should print +0.232141. The separate design in `docs/synthetic-expansion-plan.md` describes the proposed next experiment. This audit makes no change to the model, the frozen protocol or the original run.
