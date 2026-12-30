# Phase 16D.2 · Verifying faster synthetic features

The question here is whether batching changes a forecasting decision. The [schedule](expansion-clock.md) and all [11 feature definitions](features.md) stay fixed. This benchmark uses synthetic engineering seed 42. It makes no comparison of model skill, reads no private data and leaves the locked evaluation and the proposed study seeds untouched.

## Reproduce

Run in the Python 3.13 environment from the project root. The second command checks every date and prints progress at 500-date intervals.

```powershell
python -m pytest -q tests/test_expansion_matrix.py
python examples/check_matrix.py --full-reference
```

The shorter `python examples/check_matrix.py` runs the full size workload, then checks 29 dates against the reference. These include adjacent windows, split boundaries, the last mature signals and the first excluded signals. Both CI installations run the shorter command. A dense two-fold test also compares independently fitted forecasts on a small fixture.

## What can be reused

A feature row for position t uses equity bars t−59 through t and benchmark closes t−20 through t. The matrix builder works on independent rows in groups of at most 2,048 by default. Each group keeps the original stock and session positions. A missing bar never pulls a later observation into an earlier window.

For example, position 60 uses closes 1 through 60. Wilder smoothing starts with the first 14 changes inside that window. Each next average is (13 × previous average + current observation) / 14. A calculation initialized at position 0 could still carry a trace of that earlier close. This is why RSI and ATR restart in each window. The volume denominator uses the previous 20 bars, excluding the current one.

1. Use `prepare_panel` for one scenario and pass that validated panel directly to `build_matrix`. Keep the panel unchanged. The returned `FeatureBatch.values` contains only READY rows. Its separate `audit` covers all requested keys from position 59.
2. Reuse that unscaled matrix in memory across the folds of this path. The clock, policy, schema, seed and lookback are metadata. Two scenarios can share all of them while having different bars. Build a fresh matrix for each scenario. There is no disk cache or global lookup by seed.
3. For each fold, select mature training keys using `learning_rows`. Fit a fresh standardizer and L2 logistic regression with C = 1. No calibration labels enter this benchmark. The fitted scaler applies unchanged to the evaluation rows.
4. Save the forecast copy in memory through `record_evaluation` before joining evaluation outcomes. For this complete fixture, directly compare the fifth close with the current close, independently of the ledger, and check the five excluded signal dates per block. Other fixtures test holds, gaps and late data separately.

## Acceptance criteria

For the full check, `Panel.reference` recomputes the original feature equations using QuantLens 1.1.0 for SMA, RSI and ATR. Compare the exact keys, feature order, eligibility, target signs and final reasons. The maximum absolute difference allowed for a feature or forecast probability is 1e−12, with zero relative tolerance. Refit all five pipelines on the reference matrix. Even a tiny probability difference that flips a class at 0.50 fails the check.

| Quantity | Expected |
|---|---:|
| Equity bars | 2,500 × 12 = 30,000 |
| Eligible stock-date rows after warm-up | (2,500 − 59) × 12 = 29,292 |
| Feature values | 29,292 × 11 = 322,212 |
| Forecasts | 5 × 200 × 12 = 12,000 |
| Scored outcomes | 5 × 195 × 12 = 11,700 |
| Boundary exclusions | 5 × 5 × 12 = 300 |
| Class changes | 0 |

If any comparison fails, inspect that window, its inputs and the installed versions before using the matrix in the [planned study](synthetic-expansion-plan.md). The tolerance and study design stay fixed.

## Timing and memory

The first pass uses a wall clock. A separate replay of the same seed measures peak allocations traced by Python during each stage. These are incremental peaks. They exclude memory already held on entry and may miss native allocations. They cannot be summed to estimate total process memory. The replay checks raw feature equality and forecast agreement again.

Fitting counts repeated training observations across expanding folds. Scoring counts all issued forecasts, including those with unavailable outcomes. Both stages include ledger validation. Neither the slower reference comparison nor its additional refits are included in those stage timings.

### One reproducibility check on 30 December 2026

The installed wheel ran on Linux x86-64 with Python 3.13.5, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.7.2 and QuantLens 1.1.0. OpenBLAS, MKL and OpenMP thread counts were set to one. No concurrent test suite ran during this measurement.

| Stage | Rows processed | Seconds | Rows/s | Peak traced MiB |
|---|---:|---:|---:|---:|
| Generation and validation | 30,000 | 0.2562 | 117,076 | 9.04 |
| Feature construction | 29,292 | 0.3671 | 79,803 | 11.71 |
| Fit and training audit | 98,160 | 0.7381 | 132,983 | 9.90 |
| Prediction and scoring audit | 12,000 | 0.5312 | 22,589 | 1.25 |

The single-date reference took 63.304 seconds to produce and concatenate the same 2,441 dates. All 322,212 values agreed exactly on this run. Probabilities matched within tolerance, with zero changed classes, target signs or dispositions. The reference timing includes repeated scheduling, DataFrame operations and QuantLens calls. The timing difference applies to these two feature construction paths on this host. Runtimes vary, so CI checks correctness without a speed threshold.
