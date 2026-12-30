# Phase 16E.1 · Does the model recover a planted signal?

This is a synthetic development study. The question is whether the original eleven features help logistic regression recover a known relationship between volume and later returns. The [machine-readable plan](paired-protocol.json) fixes what we will measure. Commit this version before generating any of the 20 study markets. No outcomes from those markets are reported here.

## Rehearse the inputs

Run from the repository root using the existing Python 3.13 environment.

```powershell
python examples/check_paired.py
python -m pytest -q tests/test_paired.py
```

Both installation modes in CI use the same example. It accepts no seed or study-run argument. It checks the protocol, generates five matched cases on engineering seed 42 and verifies their gaps, intraday ratios, volumes, benchmark and feature histories. It fits no model. The analytic probabilities printed by the example come from the simulator equation.

The JSON text uses UTF-8 and a final newline. The checker normalizes platform line endings, compares the file to settings derived from the package and checks the SHA-256 digest of that specification. This detects accidental drift. The commit history establishes the order of decisions. The digest alone cannot establish when someone saw a result. Keep the protocol revision and runtime versions with subsequent outputs.

## One seed, five versions of the same market

Use seeds 160001 through 160020 in ascending order. Within a seed, hold the underlying market, sector and stock shocks, share volumes and benchmark fixed. This pairing reduces the impact of unrelated market moves on the comparison. The 12 stocks share shocks and consecutive targets overlap. The unit of replication is the whole seed.

Use the [expanded clock](expansion-clock.md), [verified features](expansion-matrix.md) and native shares, without a turnover screen. A stock's trading volume on session t changes the opening log gap on t+5. Above 100,000 shares the change is +δ. At or below 100,000 it is −δ. The resulting price level carries forward. All four daily prices scale together.

| Case | δ through open 1500 | δ from open 1501 | Evaluation | Fit source |
|---|---:|---:|---|---|
| Null | 0 | 0 | Folds 1–5 | Own |
| Weak | 0.0015 | 0.0015 | Folds 1–5 | Own |
| Strong | 0.006 | 0.006 | Folds 1–5 | Own |
| Disappearance | 0.006 | 0 | Fold 1 | Strong fold 1 |
| Reversal | 0.006 | −0.006 | Fold 1 | Strong fold 1 |

In the last two cases, switch the rule at the receiving opening. Volume at 1496 determines the gap at 1501. Switching on the volume date would delay the change by five sessions. Keep the strong history through 1500, including all accumulated price changes. Freeze the strong first-fold models, rates and scalers. The first forecasts must coincide. Later features can differ. Compare each changed case with strong on signals 1500 through 1694. This measures failure of a fixed rule after a change.

## Why there is a separate count model

At signal t we know the five volumes from t−4 through t. Their effects land on t+1 through t+5. For k high days, the injected five-session log return is δ(2k − 5) in a constant case. Four highs and one low add 3 × 0.006 = 0.018 in the strong case. The normal market noise can still produce a loss.

With zero drift and daily log volatility 0.015, the [simulator equation](planted-signal.md) gives 50.00%, 55.34% and 70.42% for k = 4 in the null, weak and strong cases. These numbers describe the data generator. Neither the analytic probability nor the effect, case, seed or future shocks may enter a fitted model. A unit check multiplies volumes and the threshold by 30 together. The count must remain identical.

The primary model gets exactly the original eleven inputs. A separate diagnostic model gets only k. This gives the diagnostic model a deliberate advantage because we know how the artificial signal was made. Later, report predicted and observed up rates by count against theory in constant cases. If the count model succeeds while the primary model struggles, investigate how the original features represent volume. Failure of both calls for checks of signal strength, alignment and sample variation.

## Forecasting and exclusions

For each constant case and fold, fit only on mature training rows. The last eligible training signal is six positions before the exclusive end. Leave the calibration block unused in this comparison. Fit a fresh training-only StandardScaler and L2 logistic model with C = 1 for each of the two feature sets. Keep scores raw. Report class 1 at probabilities of at least 0.50. No model or threshold selection occurs.

The primary baseline is the training positive count plus one divided by the training row count plus two. Momentum applies the same smoothing separately according to whether the trailing five-session log return is positive. Use the pooled rate for a missing group. Include a fixed probability of 0.5 as a further check.

The planned grid contains 20 × (5 + 5 + 5 + 1 + 1) = 340 scenario-folds. Each method has 816,000 scheduled forecasts and 795,600 scorable outcomes. These include paired cases and repeated histories. Do not treat those counts as independent sample sizes.

Persist each requested evaluation forecast grid before joining its outcomes. Preserve every status. Each complete fold has 2,400 forecasts, 2,340 scores on 195 dates and 60 planned boundary exclusions. Never replace an unknown endpoint, bridge a fold gap or resample individual stock rows.

## Primary comparison and reporting

Clip probabilities to [1e−15, 1 − 1e−15] for natural log loss. On the same scored keys, subtract frequency loss from logistic loss. Average across stocks within each date, then equally across the 975 scored dates of each constant case. Write this difference as D.

For each seed, calculate C = D(strong) − D(null). The primary estimate is the equal-weight mean of the 20 paired C values. Also show D(strong) and both component losses. A negative C indicates relative improvement. A negative D(strong) indicates an outright win against frequency in the strong case.

For example, if D(null) is +0.010 and D(strong) is +0.003, then C is −0.007. The model improved and still lost to frequency. These numbers illustrate the calculation.

Report every seed, mean, median, sample standard deviation, negative counts and ties. Draw 5,000 bootstrap samples of 20 entire paired records with replacement using NumPy PCG64 seed 160700 and the original ascending seed order. Use the 2.5th and 97.5th percentiles of the resampled means with linear interpolation. An interval containing zero is inconclusive. Twenty records limit precision. Treat the other comparisons, calibration, classification and subgroup metrics as exploratory.

If any required comparison is missing, a fit fails to converge, a forecast is invalid, a key is missing or duplicated, chronology breaks or a saved record fails verification, retain the diagnostics and flag the study incomplete. Withhold the primary aggregate and interval. Publish the affected seed and reason. Never replace a seed or drop an inconvenient result. Document any correction and preserve prior outputs.

The 20 seeds remain a development sample. The [earlier locked result](phase-16c-audit.md) stands separately. Real-market training, trading use and P4 evaluation remain outside this protocol.
