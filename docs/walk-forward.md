# Walk-forward validation

Run the synthetic exercise and regressions from the repository root.

```powershell
python examples/check_walk_forward.py
python -m pytest -q tests/test_walk_forward.py
```

The exercise uses two fictional stocks on the 2023 NSE pilot calendar. It tests temporal integrity. It produces no performance estimates and reads no provider data. The [research protocol](research-protocol.md) still reserves 2024–2025 for one locked evaluation. Phase 9 rejects dates outside the pilot. A broader verified calendar and real-data admission are prerequisites for the proposed multi-year study.

## From the calendar to an audit

1. Select fold boundaries on exchange sessions before inspecting outcomes. Supply one [feature batch](features.md) per date, including its eligibility audit when no stock qualifies. The matrix accepts the 11 ordered numeric inputs only. A market holiday advances no counter. A missing stock cannot move a boundary.
2. Use `stack_features` and pass the resulting index to [build_targets](targets.md). Keep the keys in identical order. Each batch must have the correct cutoff and exactly its READY keys. Keep the original eligibility audits to explain pre-forecast exclusions.
3. Call `expanding_plan` with a fixed first signal date and session counts. Each fold starts fitting on that same date. Each subsequent fold adds one evaluation block to the fitting history and slides calibration forward. Evaluation windows do not overlap. Within a fold all stocks on one date have the same role.
4. Call `prepare_fold` for each plan. It independently checks the five-session endpoints, sign and receipt timing. It returns raw fit, calibration and evaluation blocks, a training-only scaler and a row-level audit. Use `fold.scaled(fold.fit)`, `fold.scaled(fold.calibration)` and `fold.scaled(fold.evaluation)` for a model requiring scaling. Keep learning steps, including any later feature selection, inside the fitting block.

## Timing rule

For consecutive boundaries A and B the block includes A and excludes B. A row is usable when all of these hold.

- Its signal date belongs to the block.
- Its outcome is scored and ends strictly before B.
- The outcome is available by 08:30 IST on B, the deadline for the preceding session. A receipt exactly at the deadline qualifies.

Apply this at the end of fitting, calibration and evaluation. Five complete-calendar signal dates cross each boundary. For example, if calibration begins at session 31, session 25 ends at 30 and may qualify. Session 26 ends at 31 and is removed. Purging removes labeled examples from learning. Historical bars remain available as causal feature inputs.

The fit block trains preprocessing and later the classifier. Calibration provides disjoint observations for probability calibration. The scaler is never updated using calibration or evaluation. For each feature it subtracts the training mean and divides by the training population standard deviation. Constant columns use a divisor of one.

The exercise fits only on earlier history. There is no post-evaluation embargo because there are no later training observations within that fold. Explicit maturity checks handle delayed releases. Overlap within a scored period still creates dependence and calls for date-block uncertainty estimates in the evaluation phase.

## Reproducible example

The fixture uses seed 42 and 164 synthetic market steps. Steps are assigned to exchange dates in order. The first 59 supply warm-up history and the remaining 105 are candidate signal dates. Volumes use a fixed 30× fictional share multiplier for the liquidity exercise. The empty action books and stable identities are synthetic assumptions. Both stock and index receipts arrive 15 minutes after session close.

| Fold | Fit dates before purge | Fit rows used | Calibration rows used | Evaluation forecasts | Scorable within block |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 30 | 50 | 20 | 30 | 20 |
| 2 | 45 | 80 | 20 | 30 | 20 |
| 3 | 60 | 110 | 20 | 30 | 20 |
| 4 | 75 | 140 | 20 | 30 | 20 |

With two stocks, a 30-session fit yields (30 − 5) × 2 = 50 rows. Each calibration and evaluation block spans 15 dates. Under this conservative scoring convention the final five signal dates in each evaluation window remain unscored even when a later snapshot contains their outcomes.

All eligible evaluation feature rows remain available for prediction. Evaluate metrics only where `fold.evaluation.y.notna()` is true. Audit reasons distinguish USED, OVERLAP, LATE and unscored outcome statuses. OVERLAP takes precedence over missingness at a boundary. The original outcome status is preserved in a separate audit column. Never use audit data to select features or decide which forecasts to issue.

The final check adds 1,000 to every feature from the first calibration date onward and repeats the first fold. Its scaler means and scales must stay exactly unchanged. Additional tests vary future labels, alter purged rows, forge early endpoints and remove a whole day's eligible rows while retaining its audit.
