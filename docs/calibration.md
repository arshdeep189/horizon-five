# Calibration and model explanations

**Question.** Can a sigmoid learned from a later, disjoint sample improve forecasts on the next window? On this small synthetic panel, two families deteriorated. The forest improved on just one fitted window. All figures are development diagnostics. The final 2024–2025 period remains sealed.

## Reproduce

Run `python examples/check_calibration.py --save` in the Phase 12 environment. Omit `--save` for console output alone. The script needs no credentials or new dependencies. It verifies the Phase 12 and [Phase 13](calibration-protocol.md) protocol hashes, regenerates the original synthetic study, then saves a self-contained `runs/calibration-<sha256>.json`. Keep this generated record local and ignored by Git.

The run starts with 36 search fits under the original budget. It reproduces the 12 selected raw models for explanation and checks agreement on every calibration and evaluation prediction to absolute tolerance 1e-10. The 60 reduced-feature refits only measure sensitivity. No new candidate enters model selection. Any missing base prediction, misaligned block or failed replay stops the comparison.

## How the timing works

Within each fold, fit each selected base model on purged training rows. Forecast on a later calibration block. Only its mature, available labels may be used to fit the sigmoid. Apply the frozen mapping on the next evaluation window. Only then compare performance against outcomes. Each block has a common boundary across the two fictional stocks. A calibration row can serve a different role in another fold. The calibrator only sees the reserved rows for its own fold.

For raw probability p, form the log odds $s=\ln(p/(1-p))$. Estimate slope a and intercept b using the [fixed procedure](calibration-protocol.md). The transformed probability is $1/(1+\exp(-(a s+b)))$. For example, 80% corresponds to odds of four. A slope of 0.5 and zero intercept give odds of two, or 66.7%. The probability changes even though the within-fold ranking is preserved apart from possible clipping ties.

The procedure clips to [0.000001, 0.999999] only to form log odds. The original probabilities remain available. A single observed class, constant input, nonpositive slope or convergence warning triggers a recorded identity fallback. In that case every raw probability stays unchanged, including exact endpoints. No isotonic regression or parameter search was attempted. The intercept and slope computed on evaluation labels by Phase 11 are descriptive diagnostics only. They never supply this transformation.

## Paired results

Every row below uses the same 80 scored stock-dates over 40 dates. A further 40 forecasts remain available with null outcomes. Losses weight stocks equally within each date, then dates equally. The policy includes every fallback. A lower score is better.

| Model | Raw log loss | Policy log loss | Raw Brier | Policy Brier | Folds using a fitted sigmoid |
| --- | ---: | ---: | ---: | ---: | --- |
| Logistic regression | 0.590568 | 0.978550 | 0.20675 | 0.35960 | 1, 3, 4 |
| Random Forest | 0.715178 | 0.677047 | 0.25968 | 0.24222 | 3 |
| XGBoost | 0.716177 | 0.985478 | 0.25955 | 0.37358 | 1, 3 |

**Why the averages changed.** Fold 1 supplied four positive calibration outcomes out of 20. All 20 scored evaluation outcomes were positive. The sigmoid reduced the mean logistic estimate from about 74% to 15%, increasing log loss by 1.562 in that fold. XGBoost also suffered. This abrupt shift is a failure case for estimating calibration from ten dates of overlapping outcomes.

Fold 2 had only positive calibration labels, so all three models retained their original probabilities. The forest also kept the raw output in folds 1 and 4 because of a nonpositive slope. The same occurred for XGBoost in fold 4. All of the forest's measured improvement therefore comes from ten dates in fold 3. Even after that improvement, its pooled loss exceeded the 0.659979 historical frequency baseline.

The primary comparisons include all four folds. The JSON also provides fitted-only results for troubleshooting. Those subsets differ across families and cannot be used to rank models. A fixed tie tolerance of 0.0001 favours the raw version. Raw logistic regression had the lowest development log loss here. No real-market model has been selected.

## One shared error

On the fictional ALPHA signal dated 19 July 2023, the fifth session was 26 July. The price return was nonpositive. All three raw estimates exceeded 80%. Agreement can be misleading because the models share inputs, training observations and the same target.

| Model | Raw positive probability | After sigmoid | Class at 0.50 after sigmoid |
| --- | ---: | ---: | ---: |
| Logistic regression | 83.57% | 57.30% | 1 |
| Random Forest | 82.42% | 51.44% | 1 |
| XGBoost | 81.39% | 43.81% | 0 |

The logistic intercept in this fold was about 0.818. Each contribution equals the standardized input multiplied by its coefficient. SMA distance contributed about +0.662 and RSI about −1.487 to the log odds. Add all 11 contributions and the intercept, then apply the sigmoid to reconstruct the raw 83.57%. These are contributions to a fitted score, not percentage-point changes in probability. An intervention on one indicator need not change returns.

## Feature diagnostics

Ablation removes the entire group and refits. The block exchange holds the fitted model fixed and swaps two five-session blocks of that group's inputs across all stocks together. Only the diagnostic copy sees rearranged inputs. Its output cannot be used as a historical forecast. Each window has just two complete scored blocks, so there is exactly one distinct non-identity exchange. The code rejects incomplete, irregular or unbalanced panels for this exercise.

| Logistic input group | Removal minus raw log loss | Exchange minus raw log loss |
| --- | ---: | ---: |
| Historical returns | −0.0148 | −0.0796 |
| Trend | +0.0380 | +0.1738 |
| Risk | +0.0946 | +0.0279 |
| Volume | +0.0334 | +0.0009 |
| Market | −0.0016 | −0.0445 |

A positive number means the altered model or inputs scored worse. Removing volatility and ATR raised logistic loss in every fold. Fold 1 accounted for much of that average. Exchanging trend inputs hurt performance overall but helped in fold 1. Some modifications improved the score, so the evidence does not support every feature group equally.

The two trend indicators had Pearson correlation about 0.991 in the first training window. Such overlap allows one indicator to substitute for another, and coefficients can be sensitive to the other included predictors. Importance describes the model's use of a signal. Neither these diagnostics nor one short simulated sample can establish causality, significance or profitability.

## Read the saved JSON

- `manifest.folds` contains fit and calibration cutoffs, reserved class counts, all 55 training correlations and the original chronological choices.
- Each fold's `families` records the mapping or fallback, paired score change, worst raw error and grouped diagnostics. Logistic entries add coefficients, intercept and per-input contributions for that error.
- `manifest.summary` contains paired daily changes, fitted-only results and descriptive development preferences. `manifest.scores` contains the [Phase 11](evaluation.md) metrics and reliability bins for raw and policy outputs.
- `calibration` holds reserved raw records. `evaluation` keeps the raw forecasts and the three new columns ending in `_policy`. All are research records containing realized labels. Keep them separate from live inference.

## Real-market checkpoint

Before freezing a real-data protocol, revisit [admission checks](readiness.md) and [access restrictions](data-access.md). The January pilot is 39 sessions short of the 60-session feature window. Resolve the missing historical TCS event and corroborate split, bonus, raw share-volume and index conventions. Verify dated identities, calendars, availability and rights for the intended use. Adding observations alone cannot resolve the evidence gaps. The current synthetic calendar and input checks reject real-data training.
