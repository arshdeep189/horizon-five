# Five-way synthetic model comparison

Run `python -m pip install -e ".[dev]"` after updating the project. The added dependency is XGBoost 3.0.5. The Linux x86-64 environment uses the CPU distribution. Other platforms use the standard distribution with CPU execution. Run `python examples/check_trees.py --save` offline from the repository root. No token, broker files or tuning flags are needed.

This study reuses the [Phase 9 folds](walk-forward.md), [Phase 10 controls](baselines.md) and [Phase 11 scoring](evaluation.md). Its [search protocol](tree-protocol.md) was fixed before the first tree comparison in the local validation checkout. The original logistic results were already known. The CLI verifies the protocol's SHA-256 after normalizing line endings. A protocol hash links a run to a document. It cannot certify when someone first viewed results.

## What the trees estimate

**Random Forest** fits 128 trees on bootstrap samples of the purged fitting rows. Each split considers a random subset of features and tries to separate the labels into purer groups. With positive fraction $p$, binary Gini impurity is $2p(1-p)$. A node with equal class counts has impurity 0.5. A pure node has zero. At prediction time each tree returns the positive fraction of its reached leaf. For three illustrative estimates 0.40, 0.50 and 0.90, the forest probability would be 0.60.

Depth controls how many successive splits can define a group. Requiring at least five training rows per leaf limits extreme estimates from tiny groups. Overlapping outcomes can leave those rows highly dependent. Bootstrapping takes place inside the fitting window. Out-of-bag predictions are never used for model selection.

**XGBoost** fits shallow trees in sequence to reduce binary logistic loss. Each tree uses the current prediction errors and the curvature of the loss. It updates the score in log odds, then the sigmoid converts the score to probability. For an illustrative score of 0, a tree value of 2 and a learning rate of 0.05, the new score is 0.10 and its probability is about 52.5%. The learning rate shrinks each step. Depth limits interactions, minimum child weight suppresses splits with too little information, and L2 regularization shrinks leaf scores. Too many corrections can fit noise. All 60 rounds are fixed in advance.

Both tree families consume the raw [11 features](features.md). Only logistic regression standardizes its inputs. A tree can learn conditional patterns such as different thresholds during high volatility. The splits show predictive associations and provide no evidence of causation.

## What information was available?

| Fold | Purged fit rows | Earlier evaluation blocks eligible for selection | Calibration rows | Scored / forecast |
| --- | ---: | --- | ---: | ---: |
| 1 | 50 | None | 20 | 20 / 30 |
| 2 | 80 | None | 20 | 20 / 30 |
| 3 | 110 | 1 | 20 | 20 / 30 |
| 4 | 140 | 1, 2 | 20 | 20 / 30 |

The second evaluation window overlaps the third calibration window. Using its scores to choose the third model would consume reserved outcomes. We require each earlier evaluation window to have ended by the current calibration start. The fifth-session label and receipt-time checks still apply inside every window.

Each fold records its choices before fitting. A failed selected fit makes that comparison unavailable. The program keeps the attempted configuration and does not substitute a successful alternative after seeing results. The two benchmarks remain independent of tree success. When requested, the CLI saves the audit before returning a failure status for incomplete fits.

## Reference results

All figures below describe two fictional equities generated with seed 42. There are 40 scored dates and 80 observed outcomes across four folds. Each family retained its initial setting in this run. Historical frequency is the primary benchmark, momentum the second. Smaller losses are better.

| Sequential forecast | Log loss | Brier | Mean validation minus training log loss |
| --- | ---: | ---: | ---: |
| Historical frequency | 0.659979 | 0.234051 | — |
| Momentum | 0.699825 | 0.252079 | — |
| Logistic regression | 0.590568 | 0.206747 | +0.049723 |
| Random Forest | 0.715178 | 0.259683 | +0.205337 |
| XGBoost | 0.716177 | 0.259545 | +0.180547 |

Logistic regression recorded the smallest mean loss. Both tree models lost to both benchmarks on log loss. Their larger gaps are consistent with overfitting. Small training windows, dependence and changes across folds also affect the gaps. In fold 3, for example, the selected forest recorded 0.490 in training and 0.850 in evaluation. No model is calibrated in this exercise.

The main scores average across stocks within each date and then across dates. The gap is an unweighted average of the within-fold differences and is purely diagnostic. All four evaluation windows here have the same number of scored dates.

### Retrospective results for the fixed configurations

| Family | Setting 1 | Setting 2 | Setting 3 |
| --- | --- | --- | --- |
| Logistic | C 0.1 · 0.629659 | C 1 · 0.590568 | C 10 · 0.671292 |
| Forest | Depth 2 · 0.715178 | Depth 4 · 0.723368 | Depth 6 · 0.720848 |
| Boosting | Depth 1 · 0.716177 | Depth 2 · 0.799269 | Depth 3 · 0.823352 |

Each cell gives pooled development log loss for a single fixed configuration. The nomination `lr_1` uses all four evaluation windows and is retrospective. Replacing prior predictions with this nomination would be look-ahead. Its match with the sequential choices here is incidental. Nothing has been frozen for real markets. The 2024–2025 final test remains sealed.

## Audit the local record

The file `runs/trees-<sha256>.json` contains the following data.

- `manifest.folds` provides the prior windows, earlier scores, defaults, choices, train cutoffs and status of every trial. Fit times include estimator fitting. Prediction times cover the combined calibration and evaluation features. Data construction, in-sample scoring and evaluation are outside those timers.
- `manifest.sequential` provides Phase 11 diagnostics and daily paired differences for the five forecasts. `manifest.fixed_recipe_losses` and `development_nomination` are retrospective.
- `calibration` and `evaluation` preserve separate roles. Each row records benchmark probabilities, the nine candidates, the three selected forecasts, the label endpoint and the outcome when eligible. These research rows include labels. Never pass them directly to a trading system.
- Repeated execution can change timing and therefore the file hash. Compare the forecast fingerprints under `manifest.hashes` within the same environment. Small numerical differences between platforms are possible. Record the source Git revision alongside any reported result.

The simulation is a software and methodology check. Statistical uncertainty from overlapping horizons, market regimes and selection still needs separate analysis. Real-data access, corporate actions and price and volume units remain unresolved. This phase makes no claim about NSE returns or profitability.
