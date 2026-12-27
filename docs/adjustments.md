# Trading sessions and comparable share units

Phase 6B provides an offline 2023 calendar and a synthetic adjustment engine. Run `python examples/check_adjustments.py` from the repository root. No credentials, private files or downloads are used. The [TCS coverage finding](corporate-actions.md) remains unresolved.

## Five sessions across a holiday

The fictional stock DEMO splits into two on 24 January and issues one extra share per two held on 27 January. Three shares at the end represent one at the beginning. Only share units change in this exercise. The table shows history expressed in **30 January units**.

| January 2023 | Step | Raw close | Remaining factor | Comparable close | Volume in final units |
| --- | --- | ---: | ---: | ---: | ---: |
| Fri 20 | t | 300 | 3 | 100 | 300 |
| Mon 23 | t+1 | 306 | 3 | 102 | 300 |
| Tue 24 | t+2 | 153 | 1.5 | 102 | 150 |
| Wed 25 | t+3 | 150 | 1.5 | 100 | 150 |
| Fri 27 | t+4 | 100 | 1 | 100 | 100 |
| Mon 30 | t+5 | 102 | 1 | 102 | 100 |

Raw volume is 100 shares every day. Republic Day falls on 26 January. The naive return is 102/300 − 1 = −66%. The comparable return is 102/100 − 1 = +2%. By the research definition this is class 1. A missing 30 January close leaves the outcome unknown even if 31 January is available.

## How the adjustment works

For each stock and each earlier row s, multiply verified share factors whose effective dates satisfy **s < ex-date ≤ through**. Call that product F. Divide open, high, low and close by F. Multiply raw share volume by F. A split uses total new shares per old share. A bonus adds the retained shares. A cash dividend contributes a factor of one because the target excludes cash.

The reverse scan records the running product before including each day's action. This avoids applying the factor to the ex-date bar itself. Each stock has its own product. Share ratios are exact fractions until conversion for float64 output. Fractional share volumes are intentional. Never feed the result back into raw volume validation or round it for an indicator. Price times volume is invariant up to floating point precision. This is a consistency check, not measured turnover.

## Two separate uses of time

- **At forecast time**, use a finalized raw snapshot, a reviewed action book and a history ending on the signal session. A 20 January feature sees a close of 300. Its value must never change because a later event took place. An announced action with a future ex-date has no effect yet.
- **At scoring time**, a later view may express 20 January in 30 January units to compare the realized endpoints. It must never supply the earlier feature vector. The example demonstrates the arithmetic. It does not train a model or build production labels.

`adjust_history` expects a sorted (date, symbol) OHLCV frame with explicit synthetic provenance and both bases set to raw. Supply a book with the symbol set, inclusive coverage dates, evidence reference, snapshot availability and reviewed actions. Completeness defaults to false. An empty, explicitly complete synthetic book is a valid control. Empty Upstox results cannot substitute for that assertion.

The raw snapshot must have been available at or after the session close and by 08:30 IST on the next session, inclusive. The book must have been available by the same deadline, and each relevant event known by the book timestamp. Use timezone-aware timestamps. Missing coverage, unverified units, simultaneous share changes for one stock, unsupported actions, invalid bars and zero volumes block the view. The returned copy records the cutoff, coverage reference, adjustment date, availability and calendar version. Raw inputs remain untouched.

The caller supplies these timestamps and provenance. The code cannot reconstruct a historical data vintage from a later revised file. Frame attributes are a local guard, not tamper-proof evidence. Provider integration still requires dated symbol identities, independent basis verification, trusted action histories and binding snapshots to their evidence.

## Calendar evidence and limits

The module reconstructs the **2023 NSE cash session dates only**. The calendar identifier is `nse-cm-2023-v1/54757+57285+59124`.

| Evidence | Implementation |
| --- | --- |
| [NSE/CMTR/54757](https://archives.nseindia.com/content/circulars/CMTR54757.pdf) | Begin with 260 weekdays and remove 15 weekday holidays. The January slice must match the original 21-session pilot. |
| [NSE Indices notice citing NSE/CMTR/57285](https://www.niftyindices.com/Press_Release/ind_prs27062023.pdf) | Apply the revised closure on 29 June. Keep 28 June open. |
| [NSE/CMTR/59124](https://archives.nseindia.com/content/circulars/CMTR59124.pdf) | Include Sunday 12 November. Normal trading ran 18:15–19:15 IST. |
| [NSE/CMTR/41180](https://archives.nseindia.com/content/circulars/CMTR41180.pdf) | Use 15:30 IST as the regular normal-market close for this pilot. Final bar availability must be supplied separately. |

The result is 246 scheduled sessions. This is a retrospective reconstruction. It does not model the announcement time of calendar revisions, unscheduled intraday halts or dates beyond 2023. The last five dates lack a known fifth endpoint within this calendar. A cutoff requiring the following year raises an error. Never infer an exchange holiday from one absent security.

`audit_sessions` compares one security's observed dates with the schedule. It reports unexplained gaps, separately evidenced full-day suspensions and unexpected bars. Neither a missing bar nor a suspension removes the day from the exchange clock. A suspension overlapping a supplied bar requires investigation. Use a separate decision for eligibility. The complete-panel adjustment exercise refuses gaps rather than fabricating prices.

## Reproduce

```powershell
python examples/check_adjustments.py
python -m pytest -q tests/test_calendar.py tests/test_adjustments.py
```

Tests include forward-product versus reverse-scan agreement, ex-date boundaries, stock isolation, future-bar perturbation, late evidence, the Sunday close, equal-count calendar corruption and refusal to reprocess adjusted data. These tests establish behavior on controlled inputs. They cannot validate an external provider's coverage.
