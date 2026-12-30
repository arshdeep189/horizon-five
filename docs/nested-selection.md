# Phase 16F.1 · Choosing a model using earlier evidence

**Question.** Under the weak synthetic signal, does a model selected using earlier validation periods achieve lower future log loss than the fixed eleven-feature logistic regression?

In the [paired study](paired-results.md), the original model beat historical frequency on only three of twenty weak paths. Its five-day volume count diagnostic had access to the designed predictor. This motivates the new question. The earlier results influenced the design, so the next comparison uses fresh simulations and remains development research. No model here is approved for real stocks.

## Rehearse the selection procedure

Use the existing Python 3.13 environment. The first command checks all five folds. Without the flag the example checks just the first, as in CI.

```powershell
python examples/check_selection.py --all-folds
python -m pytest -q tests/test_selection.py
```

Only engineering seed 42 runs. The example generates a weak synthetic history ending immediately before the calibration period of each fold. It retains the inner forecasts in memory before joining their outcomes. A second calculation uses direct five-position close comparisons and scikit-learn log loss. The script checks every candidate loss within an absolute tolerance of 1e−12 and independently verifies every choice. A choice is an intermediate result. It tells us nothing yet about performance on the subsequent evaluation period.

Commit the [machine-readable specification](selection-protocol.json) before running the 20-seed comparison. The checker verifies the existing [paired protocol](paired-protocol.json) and the selection settings, including candidate order, features, seeds and fold boundaries. It normalizes line endings for Windows. A digest detects drift. The Git revision provides the record of when the design was published.

## One complete decision

Suppose calibration starts at position 1300. The selector receives observations only through 1299. It repeats a historical exercise twice within this training period. All positions are zero-based, and [a, b) excludes b.

| Inner round | Expanding fit | Last fit signal → endpoint | Validation | Last scored signal → endpoint |
|---|---|---|---|---|
| 1 | [59, 900) | 894 → 899 | [900, 1100) | 1094 → 1099 |
| 2 | [59, 1100) | 1094 → 1099 | [1100, 1300) | 1294 → 1299 |

Signal 895 needs close 900, inside round 1 validation. Exclude it and the next four training signals. Apply the same rule to the last five validation signals. Keep their forecasts and exclude their unavailable labels from loss. Bars from excluded positions may supply valid history to later features. A label arriving exactly at the decision deadline is eligible. A label arriving one nanosecond later is unavailable.

The second round may fit on mature outcomes from the first. It cannot use any validation outcomes from its own future. Each round fits the candidate afresh, including a new scaler for every logistic model.

Each candidate issues 2 × 200 × 12 = 4,800 validation forecasts. Of these, 2 × 195 × 12 = 4,680 are scored over 390 dates. For each date average natural log loss across all twelve stocks. Give each date equal weight across both rounds. Clip probabilities to [1e−15, 1 − 1e−15] only for the loss calculation.

For the later study, record the selected name before the outer evaluation. Refit all eight on the permitted outer training histories, with the same five-session purge. The selected policy copies its chosen candidate's probability. Record the full forecast grid before attaching evaluation outcomes. The [clock](expansion-clock.md) reserves 200 sessions for calibration in every fold. Their labels do not enter selection or fitting for that fold. By evaluation time, earlier observed bars can enter trailing features.

| Fold | First inner validation | Second inner validation | Reserved calibration | Outer evaluation |
|---|---|---|---|---|
| 1 | [900, 1100) | [1100, 1300) | [1300, 1500) | [1500, 1700) |
| 2 | [1100, 1300) | [1300, 1500) | [1500, 1700) | [1700, 1900) |
| 3 | [1300, 1500) | [1500, 1700) | [1700, 1900) | [1900, 2100) |
| 4 | [1500, 1700) | [1700, 1900) | [1900, 2100) | [2100, 2300) |
| 5 | [1700, 1900) | [1900, 2100) | [2100, 2300) | [2300, 2500) |

A past outer block may later be part of training once its outcomes are available. For example, fold 1 evaluation doubles as fold 2's reserved calibration block. It becomes eligible for inner validation in fold 3.

## Eight candidates in tie order

Each change is measured against the reference. This small menu avoids a large search over combinations. The two tree settings reuse the shallow Phase 12 recipes. Trees receive raw predictors. Logistic models use L2 regularization with training-only standardization. A smaller C applies stronger shrinkage, which can reduce sensitivity to noise and can also hide weak signals.

| Candidate | Change from reference | Question |
|---|---|---|
| `reference` | Eleven features, expanding history, C = 1 | How does the existing model perform? |
| `lr_c_0.0001` | C = 0.0001 | Does strong shrinkage help? |
| `lr_c_0.001` | C = 0.001 | Does intermediate shrinkage help? |
| `volume_only` | Keep only current relative volume | Does a simple proxy suffice? |
| `without_volume` | Keep the other ten features | What changes when we remove that proxy? |
| `recent_500` | Use the latest 500 scheduled positions before the purge | Does a shorter history help? |
| `forest_2` | Random Forest, 128 trees, depth 2 | Do shallow interactions help? |
| `boost_1` | XGBoost, 60 rounds, depth 1 | Can additive threshold effects help? |

Relative volume divides today's shares by the average of the previous 20 sessions. It is distinct from the simulator's count of high-volume days. No candidate receives that count, the scenario, the seed, a planted effect or an analytic probability. The recent window supplies 495 mature dates and 5,940 training rows. Earlier bars can initialize trailing indicators.

Choose the first candidate in the table whose unrounded loss is within 0.0001 of the global minimum. For example, with scores 0.70018, 0.70009 and 0.70000 and higher losses elsewhere, the cutoff is 0.70010. The second candidate wins. The first is too far from the minimum even though it is close to the second.

## Budget and decision rule for 16F.2

- Use seeds 161001 through 161020 in ascending order with matched null, weak and strong paths. Preserve the Phase 16E generator, 12-stock universe, native volumes and 2,500 sessions. The switch cases remain in the earlier study. The question here concerns stable signals.
- Make each selection separately within one seed, case and fold. The planned 300 decisions require 4,800 inner fits and 2,400 outer fits. The selected column and smoothed training-frequency comparator require no additional estimator fits.
- Stop after the specified grid. Do not add candidates, change thresholds or extend the seed list in response to performance. A missing forecast, late expected label, incomplete window, invalid chronology, failed fit or nonconvergence means incomplete evidence. Keep the seed and failure reason. Withhold the aggregate and interval until the defect is investigated and any correction documented.
- The primary contrast is selected minus reference log loss on the weak outer dates. Within each seed average paired stock differences by date, then equally across the 975 scored dates. Average the 20 seed differences. A negative value favors the selector.
- Form a 95% percentile interval from 5,000 draws of 20 complete paired seed records with replacement using NumPy PCG64 seed 161700, linear quantiles and ascending seed order. An interval touching zero is inconclusive. Shared market shocks and overlapping targets prevent treating stock rows as independent replications.
- Also report the selected policy against expanding historical frequency with one positive and one negative pseudo-observation. Beating the reference can still mean losing to frequency. Publish fixed-candidate comparisons, Brier scores, choices, all seed differences, wins, ties, means, medians and sample standard deviations. Treat these secondary results as descriptive. Keep scores raw and use 0.50 for any classification summaries.

The rehearsal does not run that grid. The earlier paired archive and locked evaluation stay unchanged.
