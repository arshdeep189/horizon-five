# Phase 16G.1 · Does a probability adjustment help?

If a model repeatedly predicts around 80%, the event should happen about eight times in ten across enough comparable forecasts. Calibration measures this agreement. An individual 80% prediction can still be wrong.

[Phase 16F](selection-results.md) found inconclusive evidence for replacing the fixed logistic regression with a model selector. We keep the original eleven predictors, training-only standardization and C = 1. We change only the way its probabilities are reported. The [registered design](recalibration-protocol.json) covers synthetic development. The earlier locked evaluation, private data and sealed NSE period remain outside this exercise.

## Rehearse offline

Use the existing Python 3.13 environment from the repository root.

```powershell
python examples/check_recalibration.py
python -m pytest -q tests/test_recalibration.py tests/test_calibration.py
```

The example verifies the new protocol and its inherited clock and generator. It uses engineering seed 42 for null, weak and strong paths with shared shocks. It independently obtains labels from the fifth later close, refits the base model and sigmoid, checks every forecast, and confirms that fallback probabilities are unchanged. All evidence stays in memory.

| Engineering case | Positive-slope fit | Raw fallback |
|---|---:|---:|
| Null | 3 | 2 |
| Weak | 3 | 2 |
| Strong | 5 | 0 |

The fifteen folds give 36,000 evaluation forecasts per method, 35,100 scored outcomes and 900 planned exclusions. All four fallbacks had a nonpositive estimated slope. These counts test the implementation. Whether the adjustment improves probability estimates is still an open question.

## One fold, three jobs

The clock uses zero-based positions. The first 59 sessions provide feature history. Each row in this example uses all twelve fictional stocks on every included date.

| Block | Scheduled positions | Last usable signal → endpoint | Use |
|---|---|---|---|
| Train | 59–1299 | 1294 → 1299 | Fit scaler and logistic regression. Compute smoothed frequency. |
| Calibrate | 1300–1499 | 1494 → 1499 | Use raw predictions from the frozen base model to learn one mapping. |
| Evaluate | 1500–1699 | 1694 → 1699 | Compare raw, mapped and frequency forecasts on identical later outcomes. |

Each block uses labels whose fifth close arrives inside that block by its deadline. For instance, signal 1495 needs close 1500. That close belongs to evaluation, so the calibration fit excludes this signal. The final five signal positions in each 200-session forecast block retain their probabilities and have unknown labels. That leaves 195 × 12 = 2,340 usable observations per block.

The program records raw calibration forecasts before grading them. It fits the mapping on the eligible calibration rows. It then records raw and adjusted evaluation probabilities together before grading either. The base weights and scaler stay unchanged throughout the fold. The next fold advances all cutoffs by 200 sessions, with expanding training history. An earlier evaluation window can become a later calibration window once its labels are available.

## The adjustment

Let `p` be the raw estimate and `q` the adjusted estimate. We fit a logistic regression with one input, the log odds of `p`. We clip `p` to [0.000001, 0.999999] only when calculating this input.

$$
z=\log\left(\frac{p}{1-p}\right), \qquad
q=\frac{1}{1+\exp[-(a+bz)]}.
$$

The intercept `a` shifts the forecast level. With zero intercept, a slope `b` between zero and one pulls probabilities toward 50%. For example, suppose `p = 0.80`, `a = 0` and `b = 0.5`. Raw odds are 4 to 1. Halving log odds takes their square root, giving odds of 2 to 1 and a probability of 66.67%. This example illustrates the formula. Its coefficients are hypothetical.

A positive slope preserves ordering within a fold, apart from ties caused by clipping or numerical precision. A nonzero intercept can move forecasts across 50%. Ranking and calibration measure different properties. After outcomes arrive, diagnostic intercepts and slopes assess each forecast series. They never update that series.

The mapping reuses the [Phase 13 settings](calibration-protocol.md). For one-class outcomes, a constant input, nonconvergence or a nonpositive slope, record the reason and copy the original probabilities exactly. A negative slope would reverse the ordering, which would turn calibration into a new direction model. Missing data, a failed base fit or invalid evidence instead block the comparison.

## Registered follow-up

Commit this design before running the full grid. The forthcoming study uses seeds 162001–162020, matched across the three scenarios, with five folds each. Its 300 base fits have 300 calibration attempts. All fallbacks stay in the analysis. Do not extend the grid in response to performance.

The primary comparison is weak-signal log loss of the complete adjustment policy minus raw logistic log loss. Negative differences favor calibration. Clip probabilities at 1e−15 and 1 − 1e−15 only for log loss. Average paired differences across stocks within each date, then across 975 scored dates per path and finally across the twenty seeds. Shared shocks and overlapping five-session outcomes make individual rows dependent.

Resample the twenty whole seed differences in ascending seed order with replacement using NumPy PCG64 seed 162700. Use 5,000 draws of size twenty and linear 2.5th and 97.5th percentiles. An interval touching zero is inconclusive. Prefer the policy for further development only if its average difference is below −0.0001 and the upper bound is below zero. Otherwise retain raw probabilities. This rule cannot establish a real-market advantage.

Report Brier scores, comparisons against training-only frequency, all seed differences, reliability bins, mapping status and parameters, and diagnostic calibration intercepts and slopes. These are secondary descriptions. Flag unavailable diagnostics explicitly. Incomplete study evidence prevents publication of an aggregate or interval.
