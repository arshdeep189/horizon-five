# Phase 16 · Locked synthetic evaluation

**The rehearsal is repeatable. The reserved experiment has one attempt.** Both use fictional stocks. No command here reads a provider, opens the 2024–2025 real-market test, issues a prospective prediction or creates a trading export.

## Start with the rehearsal

From the project root, use the existing Python 3.13 environment.

```powershell
python examples/check_final.py --rehearse
python -m pytest -q tests/test_final_study.py tests/test_locked.py
```

The command without arguments also rehearses. It checks the frozen files, uses development seed 42, writes to a temporary folder and verifies the receipt and every artifact before returning. GitHub Actions runs only this route. The controller tests use temporary directories and a stand-in for the single-use path. There is no command-line seed, threshold or model override.

The development fixture should produce 110 fitting examples, 210 forecasts and 200 scored outcomes across 100 dates. Its longer time span differs from the four short development folds. The rehearsal reuses known data and cannot serve as independent evidence. A successful software check says nothing about which forecast won.

## Before the single attempt

1. Review the [frozen plan](synthetic-lock.json) and [selection record](uncertainty.md). Use one designated checkout. Record the Git revision and check the rehearsal, tests and CI before consuming the reservation.
2. Confirm that no one has already used the reservation in another checkout. Keep the original `runs/phase16` folder if it exists. Use the read-only report command below for an existing result.
3. Allow the process to finish. Ensure the local disk supports the same immutable writes used by earlier phases. The experiment uses the same configuration regardless of what happened in rehearsal.

Only when ready to consume the reserved simulation, run `python examples/check_final.py --open-once` once. The fixed directory is claimed before market generation. Preflight checks of the plan and environment happen before the claim. After a claim, even an interrupted or failed attempt counts. A second invocation cannot replace a previous attempt in that checkout.

**This is a local guard.** A fresh clone, a deleted folder or a changed program could bypass it. The seed is visible in the protocol. Treat the single-use rule as a research commitment. Keep an independent copy of the receipt ID and back up the entire local result. Do not delete the folder, switch seeds, adjust thresholds or retry to obtain a different outcome.

## Inspect an existing run

```powershell
python examples/check_final.py --report
Get-Content -Encoding UTF8 runs/phase16/model-card.md
```

The report command verifies the protocol, completion receipt, execution mode and artifact hashes. It reads stored results without generating data, fitting, scoring or rewriting files. Use the model card for the detailed breakdown. Local files under `runs/` are ignored by Git. The result is independent of Phase 15's `models/` and `exports/`. New results do not invalidate the Phase 15 bundles.

| File | Evidence retained |
| --- | --- |
| `attempt.json` | Scope, start time, seed, split positions, source commit when available, installed package fingerprint, versions and protocol digests |
| `training.json` | Training audit, eligibility, purge counts and fitting input digests |
| `model.json` | Feature order, training-only means and scales, weights, intercept, benchmark rates and last observed label |
| `forecasts.json` | Scheduled signal keys, eligibility, modeled timestamps, endpoints and three probabilities before outcome construction |
| `outcomes.json` | Separate outcome availability, returns, labels, maturity and scoring dispositions |
| `summary.json` | Scores, daily paired differences, intervals, non-overlapping offsets and slices |
| `model-card.md` | Human-readable evidence and limitations |
| `complete-<digest>.json` | Completion receipt linking the retained artifacts by SHA-256 |

A handled computation failure records `failed.json` when possible. A hard stop may leave only a folder or partial files. An incomplete, modified or failed attempt cannot be reported as a completed evaluation. Preserve those files and the error output for review. A checksum can detect edits relative to the recorded digest. It cannot authenticate an untrusted replacement of the whole record.

## What the study tests

The [research protocol](research-protocol.md) reserves a separate real-market study. For this synthetic exercise the only candidate is L2 logistic regression with C = 1. The training-only scaler, 11 ordered features, raw probability policy, smoothed frequency and momentum references, decision cutoff and evaluation rules are frozen. No new search or sigmoid mapping is fitted.

| Zero-based range | Sessions | Purpose |
| --- | ---: | --- |
| [0, 59) | 59 | Warm-up history |
| [59, 119) | 60 | Fitting window from 28 March to 26 June 2023 |
| [119, 139) | 20 | Reserved and unused for training or calibration |
| [139, 244) | 105 | Evaluation signals from 26 July to 27 December 2023 |

All securities share one exchange clock. Fitting labels are built on the training prefix. The last five training signals per security cannot mature inside that window. Earlier bars in the unused block can still supply historical context for later features. No fitting or calibration uses labels from that block. The model and both reference rates are fixed before scoring the evaluation period.

A complete run can use up to 55 × 2 = 110 fitting rows. It can issue 105 × 2 = 210 forecasts. The final five dates per stock lack outcomes inside the boundary. Of these five dates, two have known calendar endpoints beyond the block and three extend beyond the 2023 calendar. Unknown endpoints stay null. Missing evidence never moves a label to a later date. All scheduled rows retain their disposition, including ineligible rows without probabilities. Only paired observations enter the comparisons.

## Reading the result

Subtract benchmark log loss from logistic log loss on each stock, average across stocks on the same date and then weight dates equally. Frequency is primary. Report momentum separately, including any disagreement. The main 95% interval uses 5,000 stationary bootstrap draws and mean length 20 sessions. The 10- and 40-session alternatives check sensitivity. A missing scoring date suppresses the stationary intervals. Offsets keep the original session positions.

| Result | Meaning on this simulation |
| --- | --- |
| LOWER_LOSS | The interval is wholly below zero and favors logistic regression. |
| HIGHER_LOSS | The interval is wholly above zero and favors the benchmark. |
| INCONCLUSIVE | The interval includes or touches zero. |
| WITHHELD | Coverage cannot support the planned interval. |

Brier score, ranking, confusion matrix and reliability provide context. A diagnostic regression estimates calibration slope and intercept when possible. It never updates the forecasts. Confidence groups, trailing market regimes and the two symbols are descriptive only. The market has shared factors, zero drift and no deliberately planted signal. Any outcome, including failure to outperform either benchmark, must be retained. One synthetic path cannot validate NSE predictability, profitability or a personal investing strategy.
