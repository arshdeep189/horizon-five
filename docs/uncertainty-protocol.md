# Phase 14 · Synthetic evidence plan v1

The Phase 12 and 13 outcomes and the original laboratory experiments were already visible. These are development diagnostics with selection bias. This plan fixes the calculations before the Phase 14 run. The [machine-readable freeze](synthetic-lock.json) reserves a single fresh simulation for Phase 16. No real data or final simulation may enter development.

## Development comparison

Replay the Phase 9 synthetic ALPHA/BETA fixture and the original Phase 12 and Phase 13 policies. Use each family's original sequential probabilities and the original sigmoid policy including fallbacks. Do not replace historical forecasts with a retrospectively fitted winner. Require the exact four 15-date evaluation blocks, both stocks, folds in order, the correct five-session endpoints, no missing forecasts and the original 10 used and 5 censored dates in each block. Retain every forecast. Never resample calibration rows or training labels.

The primary display is raw logistic versus smoothed historical frequency. Momentum is the secondary reference. Compare every raw and policy family against both using the same outcomes. Use clipped log loss (epsilon 1e-15) and Brier differences, candidate minus reference. Average stocks within date, then dates equally. Loss differences below zero favor the candidate. Keep the existing Phase 11 metrics and calibration diagnostics.

There are only four separated ten-date runs. Compressing them would manufacture adjacency. Do not use the proposed 20-date stationary bootstrap on these data. Enumerate all 4^4 ordered selections of four entire folds with replacement, showing the central 95% percentile range of the resampled mean using linear interpolation. Keep all dates and symbols inside each selected fold together. Show each fold, omit one fold at a time and report each of five offsets using the original session number relative to the first evaluation date. Each offset takes every fifth scheduled signal, without overlapping return intervals. They can still be dependent. Treat all these checks as sensitivity analyses. Four folds with shared training history cannot establish 95% coverage, statistical significance or an investment edge.

## Predefined slices

Use the separate MARKET close at t divided by its close 60 scheduled sessions earlier. Above 1.05 is UP, below 0.95 is DOWN, both boundaries and the interior are SIDEWAYS. No future returns, full-period thresholds or hidden simulator states. The original simulation has zero drift. These regimes describe realized trailing paths. Keep this diagnostic outside the feature matrix.

Call the larger of p and 1-p the predicted-class confidence. Use [0.50,0.60), [0.60,0.70) and [0.70,1]. The positive class includes p = 0.50. Report scored rows, distinct dates, errors, accuracy, mean confidence, positive frequency, mean p, log loss and paired differences. Use row weighting for rates and equal-date weighting for losses. Include missing groups with zero counts and unavailable estimates. Flag fewer than 20 dates as sparse. Report by symbol and fold as well. The two fictional sectors have one name each and there is only one pilot year. Do not present these as independent sector or year replications. Report all slices descriptively. No new thresholds, subgroup tests or trading rule selection.

## Long control series

Use the separate Phase 3 lab on seeds 1401–1405. For each, keep six fictional stocks, 3,000 initial sessions, five purged dates and 1,000 subsequent scored dates. Synthetic weekday labels are only step identifiers. Each lab model uses one trailing volume count and its own training-only frequency benchmark. Compare zero effect, a +0.006 log gap planted five steps later and the same planted fit transferred to matched -0.006 outcomes. Never retrain on the reversed labels. Do not interpret these as tests of the 11-feature model.

Use a paired stationary bootstrap on each continuous daily log-loss difference. At each draw, start uniformly, continue circularly with probability 1-1/L and otherwise restart uniformly. Use 5,000 replicates, mean length L = 20 sessions, with 10 and 40 for sensitivity. Use NumPy PCG64 with seed sequence [14000, simulation seed, L], batches of 125, shared indices across aligned scenarios. Report 2.5% and 97.5% linear percentiles for each seed separately. An interval spanning zero is inconclusive. Show the five offsets. Retain failures and unexpected signs. Check directional recovery on average in planted and reversal controls. No pass threshold on the null and no replacement seeds. These intervals condition on the fit and depend on the stability of the process. They do not account for model selection.

## Decision before unseen evaluation

Freeze the retrospective Phase 12 nominee lr_1 and Phase 13 raw preference as the sole candidate for the synthetic evaluation. Verify all four sequential logistic choices, the nomination and the calibration decision against the input records. Stop on disagreement. Do not reselect from uncertainty or subgroup results. Any substantive change requires a new version and fresh evaluation data. Phase 15 may exercise persistence only on development inputs.
