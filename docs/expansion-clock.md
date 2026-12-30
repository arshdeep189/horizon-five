# Phase 16D.1 · A synthetic clock and a complete decision record

The [audit](phase-16c-audit.md) found that the original development report could lose the reason a security was excluded. The new study starts from the requested schedule. Even when no security qualifies, the position and all twelve dispositions remain in the record.

## Reproduce the engineering check

Use the existing Python 3.13 environment in the project root. The command uses engineering seed 42 and makes no provider requests. The constant 0.5 is a placeholder for testing availability. It provides no evidence about forecasting skill.

```powershell
python examples/check_expansion.py
python -m pytest -q tests/test_expansion_clock.py tests/test_expansion_ledger.py
```

| Check | Scheduled | Issued | Scored | Scored dates | Interior gaps |
|---|---:|---:|---:|---:|---|
| Five complete evaluation blocks | 12,000 | 12,000 | 11,700 | 975 | None within each block |
| First block with one missing review | 2,400 | 2,399 | 2,339 | 195 | None |
| First block with the whole first review missing | 2,400 | 2,388 | 2,328 | 194 | Position 1500 |

Each outage is a separate test. The original study and its scores stay unchanged. The new code lives in `horizon_five.expansion` and requires no new dependencies. CI checks this example in both installation modes.

## What the session numbers mean

The default clock has 2,500 positions numbered 0 through 2,499. It uses fictional weekday labels beginning in 2020. These labels tell us nothing about real NSE sessions, including dates that coincide with the sealed real test years. Position 2,500 supplies only the final decision boundary. It has no candle and cannot complete a label.

The fixed universe is S01_A, S01_B through S06_A, S06_B. Each symbol also serves as a stable fictional ID. The separate MARKET series is the benchmark. Shares retain the generator's native volume units. This controlled study assumes no share-unit changes, stable IDs and no rupee turnover screen. The existing NSE policy remains separate.

A simulated bar closes at 15:30 IST and normally arrives at 15:45. The decision is due at 08:30 IST on the following synthetic session. Use 60 trailing equity bars including the current bar and 21 benchmark closes. The first eligible signal is at position 59. Every receipt in those windows must be available by that decision's cutoff. A late receipt can become usable later. Data are never filled forward.

## One worked example

The first fit window covers positions 59 through 1299. The first calibration position is 1300. Signal 1294 ends at 1299 and can enter training if its label has arrived. Signal 1295 ends at 1300 and must be purged. The maximum fitting count is (1300 − 59 − 5) × 12 = 14,832 rows.

The first evaluation covers positions 1500 through 1699. Signal 1694 can be scored. Signals 1695 through 1699 still get probabilities when eligible, but their fifth close falls outside the block. Each 200-session window therefore yields at most (200 − 5) × 12 = 2,340 outcomes. Across five blocks that leaves 300 planned boundary exclusions. The 975 scored dates consist of five separate runs. Never resample them as one uninterrupted series.

If the bar at 1505 is missing for one stock, the forecast issued at 1500 stays on the record with an unknown target. The 1506 close cannot replace the missing endpoint. The missing bar also prevents new decisions on that stock while the gap remains in its trailing window.

## How to consume the record

1. `Clock.blocks()` emits fit, calibration and evaluation roles in order. The earlier evaluation dates can enter later learning blocks only after the new block's maturity checks. Never pool rows across roles to fit a model.
2. `prepare_panel` validates a complete raw synthetic panel by default. `allow_gaps=True` is for engineered missing observations. Remaining observations still undergo validation. Optional receipt series align with the observed input keys. The optional `holds` mapping represents a decision-specific evidence review for a stock. It can flag absent evidence, an identity change or unresolved actions. It does not process real corporate actions.
3. `Panel.reference(t)` uses the original eleven feature equations on the eligible trailing histories. It returns only ready rows and a separate full eligibility audit. This reference is for correctness testing. Bulk feature generation and runtime benchmarking belong to 16D.2.
4. `learning_rows` supplies fit or calibration labels only for rows marked USED. The endpoint must be strictly before the role's stop and available by 08:30 on that boundary. Preprocessing belongs to each fitting block.
5. `decisions` supplies the requested grid before outcomes. Pass an ordered, floating probability series indexed by exactly the ready keys to `record_evaluation`. An explicit missing probability records a model failure. A dropped key or invalid probability stops the operation.
6. The save callback receives an independent copy of all scheduled forecast decisions before labels are joined. A failed save stops grading. The example retains the copy in memory only. A later study runner must persist it before returning from that callback.
7. `coverage` checks the scoring mask and reports gaps at their original positions. A loss of even one forecast makes coverage incomplete. An entirely missing scoring date also appears in `gaps`. A future study must withhold the primary aggregate on an incomplete grid and avoid intervals spanning a gap.

| Field | Interpretation |
|---|---|
| `position`, `symbol`, `fold`, `role` | Requested stock and session within the fold |
| `as_of_at`, `label_end`, `deadline` | Decision time, planned fifth position and the block's label deadline |
| `eligibility` | READY or the reason the decision lacked usable evidence |
| `model_status`, `forecast_available` | ISSUED, ABSTAINED or FAILED and whether a probability exists |
| `outcome_status`, `mature_at` | Separate endpoint check and time the outcome became observable when available |
| `target`, `reason` | Binary label only on USED rows. Priority goes to eligibility holds, then model failures, then endpoint exclusions |

For example, a held stock can still have an observable fifth close. The record retains the observation status while leaving its scoring target empty. A positive five-session close change receives class 1. A tie or decline receives class 0.

## Scope and versioning

The new clock, policy and feature schema carry their own identifiers. This phase leaves the previous temporal checks, protocol files, development bundles and lock reader unchanged. No format conversion is required. Preserve the original checkout revision and environment for archival replay. The [expansion plan](synthetic-expansion-plan.md) specifies the later comparisons. No multi-seed study, trading export or real-market training occurs here.
