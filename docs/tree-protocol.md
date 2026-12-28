# Phase 12 · Synthetic comparison protocol v1

This plan is for the Phase 9 fictional ALPHA/BETA panel, seed 42, four expanding 2023 folds. Phase 10 and 11 baseline results were already visible when the plan was written. Treat this as development work. No independent test, private data, probability calibration or trading decisions enter this run.

## Fixed budget

Retain the ordered Phase 8 inputs without feature selection. They are log_return_1, log_return_5, log_return_20, lag_return_1, sma_distance_20, rsi_centered_14, volatility_20, atr_ratio_14, relative_volume_20, market_return_5 and market_return_20.

Use the Phase 10 smoothed pooled frequency and sign-conditioned momentum benchmarks unchanged. Fit three configurations per family per fold for a total of nine distinct configurations and 36 planned fits. Every candidate sees the same eligible fit rows and forecasts the same calibration and evaluation rows. Seed 42, CPU, one estimator worker. No resampling of training classes, random validation, early stopping, out-of-bag selection, extra search or reruns to improve scores.

| Family | Values in tie preference order | First choice without prior evidence | Other controls |
| --- | --- | --- | --- |
| Logistic | C = 0.1, 1, 10 | 1 | Phase 10 training-only standardization and L2 settings |
| Random forest | max depth = 2, 4, 6 | 2 | 128 bootstrap trees, Gini, square-root feature sampling, minimum 5 rows per leaf |
| XGBoost | max depth = 1, 2, 3 | 1 | 60 rounds, learning rate 0.05, binary logistic loss, histogram trees, minimum child Hessian 2, L2 1, full row and column sampling |

## Sequential choices

For each family at each fold, use only completed evaluation blocks with exclusive stop **at or before the current calibration start**. Phase 9 already censors labels crossing the block stop and labels unavailable at its deadline. This permits no prior scores for folds 1 and 2, only fold 1 for fold 3, and folds 1 and 2 for fold 4. Refit every candidate from scratch. Never use the current calibration or evaluation outcomes to select its model.

For each eligible candidate, average log loss across stocks within each scored date, then across dates. Require complete predictions over the contributing blocks. Compare unrounded losses. Within 0.0001 of the minimum, prefer the first configuration in the table's order. With no prior usable comparison, use the named default and record why. Record failed fits. If a selected fit fails, withhold the affected family score instead of substituting a different fit or deleting rows.

## Reporting

The five-way comparison scores the two benchmarks and each family's sequential choices. Preserve paired losses against both benchmarks using Phase 11. A separate retrospective table covers all nine fixed recipes. Its development nomination uses the same tolerance and prefers logistic, forest, then boosting, then the order above. Never backfill the nomination into historical predictions. Compare in-sample and evaluation losses descriptively within each fold. Record per-fit and prediction time separately. Neither runtime nor training loss enters selection.

Use no 2024–2025 data. Keep Phase 10 and 11 results reproducible. This small experiment cannot establish an NSE edge or unbiased post-selection performance.
