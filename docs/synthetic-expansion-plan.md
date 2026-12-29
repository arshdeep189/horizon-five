# Horizon Five · Synthetic development study

**Phase 16C proposal · 29 December 2026 · No study results yet**

The first question is whether the original 11-feature pipeline recovers useful information under controlled conditions. The second is how stable that recovery is across fresh simulations. Keep the Phase 16B model card, code revision and receipt as historical evidence. This proposal has no authority to admit real data or to replace the locked experiment.

## 16D · Build the study in two steps

### D1. Schedule and full audit

Keep the existing 2023 replay as a regression fixture. Give the new experiment a separate synthetic clock, policy ID and feature schema identifier. Use session positions 0 through 2,499 plus a terminal decision boundary at 2,500. The boundary supplies timing metadata only. Weekday labels used for display are fictional. No calendar year in this study represents historical exchange data.

Use 12 fictional securities, two per sector, named S01_A, S01_B through S06_A, S06_B. Preserve the existing common, sector and idiosyncratic variance shares 0.36, 0.25 and 0.39. Keep MARKET separate. Use stable synthetic IDs and no corporate actions in the reference scenario. All observations arrive 15 minutes after their simulated close. Take each decision at 08:30 IST before the next synthetic session, using only then-available history through the preceding close.

Preallocate one row per planned decision and symbol. Retain original position, fold, eligibility, forecast availability, outcome status, label end and receipt, and the final exclusion reason independently. Record model failures separately. Feed only ready inputs to the estimator. Join outcomes by position and ID after saving forecasts. Never let a later missing label remove a forecast or shift its endpoint.

For the signal-recovery study, use complete synthetic market data and a fixed universe without a rupee liquidity cutoff. Preserve native share volumes. Applying a liquidity filter to prices changed by a planted effect can select different rows in matched scenarios. Keep the original NSE policy unchanged. Exercise outages, low liquidity, units, identity transitions, receipt delays and actions in separate engineering fixtures.

**D1 acceptance**

- Prove a prefix and a full input agree through the same decision. Perturb future OHLCV, the index, symbols, evidence and labels. Earlier features, forecasts and choices remain unchanged.
- Remove one stock's evidence, then a full date. The scheduled denominator stays fixed. Every key gets exactly one disposition. A date with no scores remains a gap.
- Reject reordered, duplicate, missing or misdated inputs where completeness is required. A missing endpoint must remain missing. No use of the next available ticker row.
- Preserve the original development results and the existing lock reader. Document any version bridge for saved artifacts. Run the historical reader at the original revision if necessary.

### D2. Scale and check numerical agreement

Construct the trailing input matrix once per path and scenario. Cache only verifiably causal quantities with versioned keys. Fit scalers separately for each training window. Recompute the RSI and ATR from the same 60 observations used in the reference, including their original smoothing initialization. A running indicator seeded once at the beginning of a long series can change the feature definition.

Measure wall time, peak memory and rows per second separately for generation, features, fitting and scoring. The audit's small timing probe took a median about 0.31 seconds per 12-stock date over 15 measured dates after one warm-up, with the suite running on the same host. Rebenchmark in isolation before budgeting the study. That number cannot predict laptop runtime.

**D2 acceptance** — Cross-check all 11 features against the existing implementation on overlapping histories. Require absolute error at most 1e-12 for the reference fixture, exact target signs, matching disposition reasons and no diverging threshold classes. Investigate discrepancies before changing any tolerance. Exercise 12 × 2,500 = 30,000 stock bars on an engineering seed (42) before running the multi-seed analysis. No optimization may use future-dependent transforms.

## Fixed chronology for the new study

Use expanding histories and half-open intervals. Positions 0–58 are feature warm-up. The first usable index is 59. Reserve a calibration block even for raw models. No evaluation row belongs to more than one evaluation window.

| Fold | Fit | Calibration | Evaluation | Max fit rows | Max scored rows |
|---|---|---|---|---:|---:|
| 1 | [59, 1300) | [1300, 1500) | [1500, 1700) | 14,832 | 2,340 |
| 2 | [59, 1500) | [1500, 1700) | [1700, 1900) | 17,232 | 2,340 |
| 3 | [59, 1700) | [1700, 1900) | [1900, 2100) | 19,632 | 2,340 |
| 4 | [59, 1900) | [1900, 2100) | [2100, 2300) | 22,032 | 2,340 |
| 5 | [59, 2100) | [2100, 2300) | [2300, 2500) | 24,432 | 2,340 |

For every block ending at B, require the fifth endpoint to be strictly before B and the label to be available by 08:30 on B. The last eligible signal is B − 6. A fill delay can exclude additional rows. All stocks share the same role at a given position within a fold. Reserve past bars as causal history when their labels are purged.

Each complete evaluation block has 200 × 12 = 2,400 forecasts, 195 × 12 = 2,340 scored outcomes and 60 boundary exclusions. Across five folds this gives 12,000 forecasts and at most 11,700 scores on 975 dates per path. This convention deliberately preserves the prior conservative censoring rule. Never treat the 975 scored dates as one consecutive run.

## 16E · Paired controls

Proposed development seeds are the 20 integers 160001 through 160020 inclusive. Keep the two earlier pilot seeds and earlier control seeds out of this set. Commit the study specification with the seed list, configuration, primary comparison, aggregation and failure rules before executing it. These seeds are a development sample. Do not claim a new untouched evaluation.

Use the same generated shocks and native volumes across matched cases within each seed. In the fixed sideways market, native volume greater than 100,000 on day t adds +δ to the opening log gap at t+5. Otherwise add −δ. Propagate the change to later price levels. Preserve the benchmark, intraday ratios and OHLC ordering. Keep δ, scenario names, future shocks and analytical probabilities out of the feature matrix.

| Scenario | Setting | Question |
|---|---|---|
| Null | δ = 0 | How often does the fitted model appear to win by chance? |
| Weak | δ = 0.0015 | Is a small injected effect visible? |
| Strong | δ = 0.006 | Can a known, large effect be recovered? |
| Disappearance | After the first evaluation signal, set subsequent gap effects to zero | How much does stale information hurt? |
| Reversal | After the first evaluation signal, reverse subsequent gap effects to −0.006 | How does a previously useful relationship fail? |

Use the full five-fold design for the first three. For the two change scenarios, copy the strong path through position 1500. Change only gaps from 1501 onward. Keep the strong first-fold training fit, scaler and baselines fixed. Compare with the unchanged strong first fold on the same 195 scored dates. Compute features from each path as it unfolds. A later refit would test adaptation and belongs in a separately specified study.

**Comparators**

1. Primary benchmark — training-only positive rate with one positive and one negative pseudo-observation. Secondary — smoothed rates conditional on the sign of the preceding five-session return.
2. Primary candidate — original 11 predictors, training-only standardization, raw L2 logistic regression, C = 1. Keep calibration labels unused here. Report classifications at 0.50.
3. Signal check — a separate logistic fit with only the trailing five-day high-volume count, using the same clock, outcomes and purges. Compare against the known probability in the constant-effect cases as a diagnostic. A count change from 0 to 5 must be possible. If scaling by 30, scale the threshold to 3,000,000 too and assert exact count equality.
4. Null check — include constant 0.5 for interpretation. A fitted baseline can fluctuate even when the underlying probability is 0.5.

A count model that recovers a signal while the original model fails suggests the input representation matters. If both fail, investigate the generator, alignment and available power before assigning cause. Retain every result regardless of direction. Engineering acceptance depends on correct construction, not a winning candidate.

## Scoring and uncertainty

For each scored stock-date compute natural-log loss with the original 1e-15 clipping rule. Subtract the paired benchmark loss. Average across common stocks for that date, then equally across scored dates in each path. The primary development contrast is the change in this difference between strong and null for the original logistic model, paired by seed. Negative favors greater relative performance under the planted effect. Also show absolute performance against frequency under strong signals. A smaller deficit can still be a loss.

Publish a row for every seed, including unavailable fits, and show the mean, median, spread and win count. For the primary contrast use a 95% percentile interval over 5,000 resamples of entire paired seed records with RNG seed 160700. Twenty paths limit precision. Treat other scenarios and model families as exploratory. Do not pool stocks, dates or folds as independent replicates. Any time-block diagnostic stays within contiguous segments and retains the full cross-section. Never bridge fold-end exclusions.

A missing comparison, partial fit, broken chronology, corrupted record or missing planned row causes a visible incomplete status. Keep diagnostic results, withhold the primary aggregate for an incomplete grid and investigate. Do not silently replace a seed or select only successful replications. Keep classifications, Brier, average precision, ROC-AUC, reliability, confidence contributions and per-symbol or sector slices secondary.

## 16F–18 · Decision points

- **16F** — After documenting the controls, budget a separate comparison of regularization, feature groups, trees and training-window length. Fit on older data and select only from earlier inner validation windows that finish before the outer calibration block. Freeze the menu, tie rule and stopping rule first.
- **16G** — Compare raw and sigmoid-calibrated policies on later observations with a fixed fallback. Report slope, intercept, Brier and log loss. Retain raw scores if evidence for calibration is insufficient. Label them explicitly.
- **16H** — Review real data rights and coverage independently. Keep source permissions, calendar, identifiers and action vintage separate from simulator assumptions. No real-model selection on the sealed period.
- **17–18** — Display reviewed results with source, scope and dates, including unsuccessful controls. Validate reloads, P4 interchange, installation, CI, release documentation, hosting and portfolio materials before claiming completion.

Any confirmation after these development choices requires new unseen paths and a separately recorded protocol. A simulation can demonstrate method behavior. A real-market claim requires a different body of evidence.
