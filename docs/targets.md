# Five-session price targets

Phase 7 scores a supplied set of fictional forecast keys on the [2023 pilot calendar](adjustments.md). No provider data, credentials, new packages or training are required. Keep this outcome table separate from features.

## Reproduce

```powershell
python examples/check_targets.py
python -m pytest -q tests/test_targets.py
```

The example uses a short fictional panel to isolate scoring. It does not claim those rows passed the 60-session liquidity rule. In a study, freeze the forecast keys using [signal-time eligibility](readiness.md) before inspecting outcomes. Never remove a prediction because its outcome later went missing.

## Definition

Let e be the fifth scheduled exchange session after signal date t. For raw closes, let F be the product of verified share factors effective strictly after t and through e. The empty product is one. The price return is

```text
R = F × close(e) / close(t) − 1
```

Class 1 requires R strictly above zero. A tie and a loss both give class 0. Cash income is excluded. The implementation uses exact rational share factors and the decimal representation of each supplied close to determine the sign before converting returns to floating point. Precision lost before ingestion cannot be recovered.

Example: 20 January 2023 to 30 January spans 23, 24, 25, 27 and 30 January. A two-for-one split and a one-for-two bonus give F = 3. A move from 300 to 102 yields 3 × 102 / 300 − 1 = +2%. An action effective on t is already reflected in the starting close. A later action must never alter earlier features. This close-to-close score has no execution or profitability interpretation.

## Input and output contract

Use `horizon_five.targets.build_targets` with these inputs.

- `bars` contains validated raw synthetic OHLCV keyed by session date and stable fictional symbol. The required attributes are `is_synthetic=True`, `price_basis="raw"` and `volume_basis="raw"`. Represent missing observations by absent rows. Malformed bars, duplicate keys and invalid sessions fail validation.
- `forecasts` is the original unique (date, symbol) MultiIndex. Output order and membership follow it, even when a bar disappears. A missing intermediate price does not change the two required endpoints. A one-stock outage leaves the exchange calendar unchanged.
- `available_at` is an aligned Series of timezone-aware bar availability times. Each must be at or after that session's close. A starting bar that arrived after the forecast cutoff cannot support a valid forecast.
- `books` maps each symbol to its own reviewed Phase 6B action book covering the five forward sessions. Use a snapshot valid at the supplied scoring time. If the only verified book is a later revision, its timestamp delays every label that uses it. Never backdate evidence.
- `as_of` is the timezone-aware scoring clock. Rebuild with the appropriate historical vintage at each cutoff. Timestamps cannot reverse a revision to an input file.

The result includes the scheduled date `label_end`, availability timestamp `mature_at` in UTC, `forward_return`, nullable integer `target` and `status`. Maturity is the latest of both bar receipts and the confirming book timestamp. Unknown outcomes keep their keys with missing maturity, return and target. Use `result.status.value_counts()` for attrition. Status records the first blocking condition.

| Status | Meaning |
| --- | --- |
| SCORED | Both endpoints and required action evidence are available. |
| PENDING | The fifth session has yet to close or its supplied receipt is later than the scoring clock. |
| OUTSIDE_CALENDAR | The 2023 calendar cannot establish the endpoint. Never extrapolate weekdays. |
| MISSING_ANCHOR or LATE_ANCHOR | Starting observation absent or unavailable by the forecast deadline. |
| MISSING_ENDPOINT | The fifth close is absent after its scheduled close. Never substitute the sixth. |
| ZERO_VOLUME | Review a zero-volume endpoint before scoring. |
| UNRESOLVED_ACTIONS | Action evidence missing, late, ambiguous or incomplete. |
| UNSAFE_RETURN | The numerical result cannot be safely represented. |

## Two independent timing checks

For a held-out block beginning on session B, `training_mask` requires a scored row with label_end strictly before B and mature_at at or before the fitting time. Use the same B across all stocks. The fitting time may not exceed the first held-out forecast cutoff. This helper is a boundary check. The later walk-forward workflow must also restrict the training start, fit preprocessing within each fold and handle calibration separately.

- Month-end example: 21 sessions × 3 symbols = 63 forecasts. At 31 January, 48 outcomes are known and the final five per stock are pending.
- Boundary example: 14 signal dates precede 20 January. The 12 January label ends on 19 January and can qualify. The 13 January label ends on 20 January and must be purged. This leaves 9 × 3 = 27 eligible training labels and removes 5 × 3 = 15 overlapping rows.
- Gap example: deleting the 30 January RISE bar leaves the 20 January RISE forecast unscored despite a 31 January price. All 63 keys remain.

These are separate checks. Pending rows at month-end and rows purged at the earlier split happen to have the same count. Never use the target, return, maturity, status or realized availability as prediction features.
