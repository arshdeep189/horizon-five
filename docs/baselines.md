# Probability baselines

**Development exercise with fictional data.** Run `python examples/check_baselines.py` from the repository root. Add `--save` to retain a local JSON record. No network, market files or credentials are needed.

## What the comparison measures

Estimate the probability of a strictly positive five-session price return using the [11 signal-time features](features.md). The goal here is to verify a repeatable comparison. The two fictional stocks share market shocks. Five-session outcomes also overlap in time, so 80 scored rows do not represent 80 independent trials.

Use the [four expanding folds](walk-forward.md) without changing their boundaries. Each fold learns new parameters from its own purged fit block. Calibration predictions are reserved separately. No calibration, hyperparameter search, class balancing, threshold selection or model selection takes place. The 2024–2025 test period remains sealed.

## Three fixed forecasts

1. **Historical frequency.** Add one positive and one negative observation to the training counts. With $k$ positives in $n$ mature labels, forecast $(k+1)/(n+2)$ for every stock. Fold 1 has 34 positives in 50 rows, so the forecast is $35/52$ or 67.31%. Smoothing avoids absolute certainty from a small sample. This rate can become stale after a regime change. The saved stock-specific diagnostic repeats the calculation by symbol, falling back to the pooled rate for an unseen stock.
2. **Momentum.** Divide training rows by the sign of the unscaled trailing five-session log return. Estimate the same smoothed rate in each group. Zero joins the nonpositive group. If three of four past up-momentum examples had a positive future return, the next up-momentum example gets $4/6$. Empty groups use the pooled rate. A reversal in the relationship can hurt forecasts. Splitting after standardization would change the cutoff from zero return to the training mean.
3. **Logistic regression.** A fresh pipeline standardizes each input using only fitting rows. It learns an intercept and 11 weights by minimizing logistic loss with an L2 penalty on the weights. For standardized inputs $z$, compute $s=b+w^Tz$ and $p=1/(1+e^{-s})$. A score of zero gives 50%, and a score of $\ln 3$ gives 75%. With other inputs fixed, a one-standard-deviation increase multiplies the odds by $e^{w_j}$. This is an association. Correlated features can make individual weights unstable, and linear log odds can miss interactions.

Logistic settings are fixed at inverse regularization strength `C=1`, L-BFGS, tolerance `1e-8`, 1,000 iterations maximum and seed 42. Smaller C shrinks the weights more strongly. The solver is deterministic for a given numerical environment. A single-class fit or a convergence warning leaves the logistic forecast unavailable. The combined logistic score is then withheld to prevent comparison on easier subsets. The two rate benchmarks remain available.

## Accounting and scoring

Each evaluation block has 15 dates for two equities. Five dates per block have endpoints at or beyond its exclusive stop. Keep all 120 forecasts and score 80 on 40 dates. A withheld target stays null. The ledger records its scheduled endpoint and the [audit reason](walk-forward.md). Attaching targets and audit metadata happens after prediction.

For outcome $y$ and positive probability $p$, Brier loss is $(p-y)^2$. Log loss is $-\ln p$ for a positive outcome and $-\ln(1-p)$ otherwise. Clip probabilities to $[10^{-15},1-10^{-15}]$ only for the logarithms. Both scores reward lower values. Average losses across the same scored stocks on a date, then give each date equal weight. Pool dates directly across folds.

For example, a 90% forecast followed by a negative outcome incurs log loss 2.303. A 60% forecast on that same outcome costs 0.916. Both give the same class at a 50% cutoff.

| Synthetic seed 42 | Mean log loss | Mean Brier |
| --- | ---: | ---: |
| Historical frequency | 0.659979 | 0.234051 |
| Momentum | 0.699825 | 0.252079 |
| Logistic regression | 0.590568 | 0.206747 |

These are reference values for one simulation. Logistic regression had the lowest loss on this run. Sampling variation, dependence and the short window preclude claims about a real market edge or profitability. No real-data training is authorized by this result.

## Reproduction

The optional file `runs/baselines-<sha256>.json` contains separate calibration and evaluation records, fold dates, last training label endpoint and maturity, fit counts, model settings, input and ledger fingerprints, versions and scores. The filename hashes the complete JSON. The same bytes reuse the same file. Floating-point libraries or version changes may produce different hashes. Keep the Git revision with any result you cite. The directory is ignored by Git. This is a research record with realized outcomes, unsuitable as a live signal feed.

The tests flip every known calibration and evaluation label in the first fold and check that forecast probabilities stay unchanged. They also perturb future features, reconstruct the sigmoid by hand, exercise unequal stock counts and verify replay. The fixture uses the unchanged Phase 9 generator. Only the synthetic pilot is supported.
