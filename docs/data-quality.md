# Data quality before five-session research

**Phase 3.5 · Synthetic panels only**

A forecast made after session $t$ refers to the close five **scheduled sessions** later. If we drop a missing row and count five observations, we can accidentally change which event we are trying to predict.

## Reproduce the failure

Run these commands from the repository root.

```sh
python examples/check_data_quality.py
python examples/compare_signals.py --runs 10
```

The first example builds six fictional stocks across twelve synthetic weekdays with seed 42. It validates the 72 original bars, then corrupts ten independent copies. An unexpected acceptance or a different error code stops the program.

Here is what happens for BANK_A with a forecast date of 2020-01-01. The dates below are simulator labels only.

| Calculation | Endpoint | Return | Outcome |
| --- | --- | ---: | --- |
| Complete series | 2020-01-08, session $t+5$ | −0.24% | Class 0 |
| Fifth available row after deleting the required close | 2020-01-09, session $t+6$ | +0.75% | Incorrectly assigned class 1 |
| Required endpoint after deletion | 2020-01-08, unavailable | Unknown | Unscored |

For comparable closes the return is $C_{t+5}/C_t-1$. If either required close is missing, the ratio is unknown. Filling a missing endpoint with the previous close invents a price. Replacing the endpoint with the next observed row changes the horizon.

A missing intermediate observation is a separate issue. If both endpoints exist, the return can still be calculated by date, but some rolling features may be invalid. This complete synthetic experiment stops on **any** missing bar. Dated eligibility and partial histories belong in a later provider-specific workflow.

## Contract

Call `validate_panel(bars, sessions=calendar, symbols=universe)` on canonical daily bars before calculating features or outcomes. Phase 3.4's comparison program now does this for every seed and scenario. It constructs the reference schedule from the requested simulation length and takes the universe from the experiment configuration.

| Check | Acceptance rule |
| --- | --- |
| Calendar | A nonempty, strictly increasing sequence of unique session labels at midnight without timezone metadata. Convert raw instants to exchange-local dates in the adapter first. |
| Universe | A separate, fixed collection of unique, nonempty, trimmed symbol strings. |
| Schema | Exactly open, high, low, close, volume in that order. Metadata and supervised labels live separately. |
| Keys | A two-level index named date and symbol, ascending in that order. One observation for each expected pair. |
| Prices | Real, finite and strictly positive. Open and close must both fall within the inclusive low–high interval. A flat candle is valid. |
| Volume | Nonnegative whole shares with an integer dtype. Report zero-volume rows for review. Missing values and fractional volumes fail. A future adjusted-volume contract may differ. |

The expected keys come from every combination of a scheduled date and a configured symbol. Counting rows alone would miss a duplicate that replaces a missing observation. Taking the calendar from observed dates would hide a day missing from all stocks.

On success the validator returns a `PanelSummary` with row, session, symbol and zero-volume counts. The first failed rule raises `PanelError` with a stable code. For row-level failures the message includes the affected count and first failing key. The validator never sorts, deduplicates, rounds or fills the input. Correct the data at the source and validate again.

## Interpretation and boundaries

- The ten deliberately damaged copies cover duplicate keys, reversed order, one missing bar, an entire missing session, an unexpected symbol, a future outcome column, a missing price, a zero price, an impossible candle and negative volume.
- The unit tests also pass timezone-aware fictional inputs through QuantLens 1.1.0 before checking an explicit schedule containing a Saturday and a weekday gap. The validator follows the supplied dates even when they differ from ordinary weekdays.
- The second command should reproduce the Phase 3.4 overall up rates of 49.88% for null and 49.89% for planted and reversed. Positions are safe for that experiment only after confirming the entire fixed panel.
- The checks cannot detect a plausible but wrong price, mislabelled adjustment basis, future information disguised as a valid field, or an incorrect reference calendar. The benchmark is a separate series outside this stock-panel contract.
- Real data requires an independently verified exchange schedule, dated listings and suspensions, corporate actions and evidence of when data became available. Synthetic weekdays carry no claim about NSE trading dates.

**Interview question.** Why can dropping a row change a classification target? A row offset assumes complete observations in order. A return horizon is defined on the exchange calendar. Keep the scheduled endpoint fixed, and leave the outcome unscored when its close is unavailable.
