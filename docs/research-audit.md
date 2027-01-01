# Phase 18A · Do the saved forecasts match their inputs?

**Finding.** The development code could accept features from the wrong synthetic market. We reproduced that failure by deliberately swapping inputs. We also checked the original development archives. All 2,256,000 fixed logistic probabilities matched the forecasts rebuilt from their intended markets.

[Code examined before the repair](https://github.com/arshdeep189/horizon-five/tree/f6370d9c390cdd7bada96143b8b7e1321d2f748c) · [Feature definitions](features.md) · [Paired scenarios](paired-controls.md)

## A seed cannot identify a market

Paired simulations reuse random draws so that we can compare signal strengths under the same shocks. Changing the signal changes prices and indicators while the seed, symbols, dates and column names stay the same.

We tested a 1,300-session panel with seed 42, 12 stocks and weak signal strength. Training started at position 59. The last usable training signal was 894, whose label ends at 899. Validation ran from 900 through 1,099. We kept the panel and labels fixed and deliberately changed the supplied feature table.

| Fault introduced before the repair | Changed reference probabilities | Largest absolute change |
| --- | ---: | ---: |
| Substituted features from the strong signal scenario | 2,400 / 2,400 | 3.21 percentage points |
| Moved one-session returns five sessions into the past, exposing future returns | 2,400 / 2,400 | 47.93 percentage points |

Both lower-level fitting interfaces accepted these inputs. The table measures sensitivity to an induced error. The normal study runners construct a fresh matrix for each scenario. These experiments give no evidence that either fault occurred in those runs.

## What changed

- The paired fit and nested candidate comparison rebuild the requested trailing windows from the panel that supplies the labels. They reject mismatched values before fitting. They only compare feature values for rows in use.
- The paired study also checks five-session volume counts against native share volumes. A fitted model carries a fingerprint of its input history through the last training endpoint. A switch in the signal after that cutoff can still share the original fit.
- Before writing a paired forecast, the runner checks that the fit and the current inputs reproduce the supplied probabilities. It then saves forecasts without outcomes. Only afterward does it verify labels against the scheduled fifth closes before saving outcomes.
- These checks add computation during research runs. The dashboard still reads its published synthetic files without training. The registered models, forecast format and existing reports are unchanged.

## What we verified in the original archives

First we checked each manifest against the original receipt and checked the hashes of the forecast and outcome tables we read. Hashes can establish that bytes match a receipt. A forecast calculation can still be wrong when those bytes are first written.

For each evaluation block we regenerated the intended simulation and derived the target directly from the two scheduled closes. The first 195 signal dates have an endpoint inside the 200-session block. The last five remain unscored. That gives 2,340 scored outcomes and 60 exclusions per block. We checked the training frequency, refitted the scaler and logistic regression directly with scikit-learn on mature training labels, and compared probabilities and classes.

| Development study | Scenario and fold combinations | Fixed logistic forecasts | Scored outcomes | Maximum absolute error |
| --- | ---: | ---: | ---: | ---: |
| [Paired controls](paired-results.md) | 340 | 816,000 | 795,600 | 0 |
| [Nested selection](selection-results.md) | 300 | 720,000 | 702,000 | 0 |
| [Recalibration](recalibration-results.md) | 300 | 720,000 | 702,000 | 0 |
| **Total** | **940** | **2,256,000** | **2,199,600** | **0** |

The comparison allows absolute probability error up to `1e-10` and requires identical classes at 0.50. The observed maximum was zero in this environment. Counts include dependent and overlapping observations.

The original study reports also reproduced these paired mean log-loss differences from the saved records. Negative differences favor the first method in the comparison.

| Primary comparison | Mean difference | Registered 95% interval |
| --- | ---: | ---: |
| Logistic relative to frequency, strong minus null | −0.003612 | [−0.004063, −0.003157] |
| Selected model minus fixed logistic, weak signal | +0.000150 | [−0.001060, +0.001610] |
| Recalibration policy minus raw logistic, weak signal | +0.001507 | [−0.000199, +0.003372] |

The first result measures how relative loss changed when a signal was planted. The other two comparisons remain inconclusive. No evidence in this check changes the original research conclusions.

## Reproduce the checks

From the repository root, use the research environment with development dependencies.

```powershell
python examples/audit_reference.py
python -m pytest -q tests/test_study_integrity.py tests/test_paired_run.py
```

The default rehearsal creates a temporary paired archive for engineering seed 42 and removes it on exit. Expect 17 blocks, 40,800 fixed logistic forecasts and 39,780 scored outcomes. The tests exercise mismatched inputs, swapped fits, altered labels and forecast errors.

To compare against all three original synthetic archives, use the following optional command only if the original `paired-v1`, `selection-v1` and `recalibration-v1` directories are available under `runs`.

```powershell
python examples/audit_reference.py --archives runs
```

This command reads the original archives and refits references in memory. It stops on a receipt mismatch. A newly generated archive will have a different receipt. The original report commands continue to work without any refitting.

## Limits

The replay shares the project’s simulation generator and feature engine. A separate seed-42 check against QuantLens matched all 322,212 feature values and preserved all 12,000 forecast classes. Neither check establishes that the simulator resembles real markets.

The per-forecast reconstruction covers the fixed 11-input logistic reference. It does not retrain every tree, regenerate every inner selection decision or independently reimplement the simulator. The locked evaluation was left untouched. The [real-data restrictions](market-review.md) remain in force.
