# How stable is the synthetic comparison?

**Scope.** These are development results from fictional securities. The later synthetic evaluation has not been run. The [Upstox decision](upstox-decision.md) still applies. There are no real-market estimates here, and no changes to the sealed 2024–2025 test.

## Reproduce the evidence

Run `python examples/check_uncertainty.py --save` from the repository root after installation. It works offline. The command checks the [tree](tree-protocol.md), [calibration](calibration-protocol.md) and [uncertainty](uncertainty-protocol.md) plans and the [synthetic freeze](synthetic-lock.json). It then regenerates the development predictions, verifies the scoring mask and earlier decisions, and runs five fixed control seeds. A changed protocol stops the replay. The hashes normalize line endings for Windows.

Open the new HTML file under `runs/`. Expand any policy or scenario for its complete breakdown. The HTML footer identifies its source JSON. Each filename uses the SHA-256 digest of its own content. The JSON contains both forecast ledgers, the previous evaluation and calibration diagnostics, all slice counts, loss differences, sensitivity results, seeds and the freeze. Existing files with different contents cannot be overwritten. Omit `--save` to print the summary without writing results. Keep generated runs outside Git.

## One comparison per date

For each scored stock subtract the benchmark's log loss from the model's log loss. Average the differences within a date and then take the mean across dates. A negative difference favors the model. Pairing ensures both sides face the same outcomes. Keeping the stocks together retains their exposure to common market moves.

For example, stock differences of −0.12 and +0.04 give a daily difference of −0.04. If the next date averages +0.02, the two-date mean is −0.01. There is no conversion to a percentage return.

### Development results

The 120 forecasts cover 60 scheduled dates and two symbols. Only 80 forecasts on 40 dates can be scored. Five dates at the end of each fold have an endpoint at or beyond its boundary. The run keeps their predictions with reason `OVERLAP` and unknown outcomes.

| Forecast | Log loss | Difference vs frequency | Difference vs momentum |
| --- | ---: | ---: | ---: |
| Historical frequency | 0.659979 | — | −0.039846 |
| Momentum | 0.699825 | +0.039846 | — |
| Logistic | 0.590568 | −0.069411 | −0.109257 |
| Random forest | 0.715178 | +0.055199 | +0.015353 |
| XGBoost | 0.716177 | +0.056198 | +0.016351 |
| Logistic sigmoid policy | 0.978550 | +0.318572 | +0.278725 |
| Forest sigmoid policy | 0.677047 | +0.017068 | −0.022778 |
| XGBoost sigmoid policy | 0.985478 | +0.325499 | +0.285653 |

“Policy” includes the original fallback when calibration could not be fitted. Calibration hurt logistic forecasts on this fixture. Raw logistic probabilities have no guarantee of calibration. The forest policy improved its own raw score and still trailed frequency.

### Why four folds deserve caution

Consecutive five-session returns share four daily moves. The two stocks also share a market factor. Resampling individual rows would ignore both relationships. The four ten-date runs have five-date gaps between them. A continuous 20-session block cannot fit inside even one run.

Resampling four whole folds with replacement gives 256 ordered combinations. For logistic versus frequency, the middle 95% of their means ran from −0.098352 to −0.040470. Removing one fold at a time yielded −0.079157 to −0.058472. The four folds share training history and informed model selection. The range describes sensitivity to reweighting those folds. It cannot establish a statistically significant advantage.

Each of the five starting offsets keeps every fifth scheduled forecast date. The outcomes within each offset span disjoint return intervals. Each has just eight dates. Logistic differences ranged from −0.144890 to −0.001451. One offset nearly ties the benchmark. The offsets themselves share outcomes, so their signs cannot count as five independent successes.

### Confidence and regime checks

Predicted-class confidence is the larger of p and 1 − p. A 20% estimated probability of an up move has 80% confidence in class zero. The positive class includes exactly 50%. Confidence is a model output, accuracy is an observed rate. The slice tables also show mean p, observed up frequency and errors.

| Raw logistic slice | Rows | Dates | Mean confidence | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| 50% to below 60% | 32 | 28 | 54.7% | 59.4% |
| 60% to below 70% | 19 | 18 | 64.4% | 57.9% |
| At least 70% | 29 | 23 | 82.4% | 79.3% |
| Market down | 8 | 4 | 86.6% | 100.0% |
| Market sideways | 64 | 32 | 64.4% | 60.9% |
| Market up | 8 | 4 | 69.0% | 75.0% |

The high group got 23 of 29 right. Its six errors matter. The middle group did slightly worse than the low group. The perfect down-market result spans only four dates. These are descriptive slices, with fewer than 20 dates flagged as sparse. Do not set trading thresholds from them.

Regimes use the separate MARKET close at the signal date divided by its close 60 scheduled sessions earlier. The two boundaries 0.95 and 1.05 belong to sideways. This diagnostic is excluded from model inputs. Confidence groups can share dates. Within each group the loss comparison uses precisely those same stocks and dates for the reference. Rates weight rows equally. There is one year and one fictional symbol per sector.

## Longer controls test the method

The separate [Phase 3 laboratory](first-model.md) uses one volume feature, six symbols and 1,000 consecutive scoring dates per seed. A planted signal creates a known relationship. The transfer case keeps both the planted probabilities and its training frequency and reverses the relationship. Every control is retained.

| Scenario | Mean log loss difference | Lower loss | 20-session intervals containing zero |
| --- | ---: | ---: | ---: |
| No signal | +0.000089 | 2/5 | 4/5 |
| Planted | −0.046158 | 5/5 | 0/5 |
| Transferred to reversal | +0.150355 | 0/5 | 0/5 |

The remaining null interval was entirely above zero. All five planted intervals were below zero. All five reversal intervals were above zero. This verifies signal recovery and exposes sensitivity to a reversal in this lab. It cannot validate the 11-feature model on equities.

The [stationary bootstrap](https://arch.readthedocs.io/en/latest/bootstrap/timeseries-bootstraps.html) samples runs of adjacent date differences. With mean length 20, the next index usually continues and has a 1-in-20 chance of a fresh random start. Continuations wrap at the series end. Repeat to the original length, compute one mean and repeat 5,000 times. Use the 2.5th and 97.5th percentiles. Repeat with mean lengths 10 and 40 to check sensitivity. The same index draws are used across matched scenarios within each seed. These are conditional intervals for a stable process with a fixed fit. They do not include uncertainty from training, strategy selection or a changing process.

## What is frozen

The [versioned plan](synthetic-lock.json) records raw logistic regression with C = 1, the training-only scaler, ordered features, target, benchmarks, candidate-independent loss rules and one future synthetic evaluation design. It follows the earlier development nomination and calibration choice. It does not tune against Phase 14 slices. No reserved simulation is generated here. The digest detects edits against the checked-in plan. Enforcing a single future run also requires an execution record when that evaluation is implemented.

Phase 15 may check inference and export parity on development data. Any new model choice after evaluation would need a fresh protocol and unseen observations. Separate data rights, point-in-time history, verified units, event handling and a real-market protocol are still required before real training.
