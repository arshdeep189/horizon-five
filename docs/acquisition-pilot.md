# Private acquisition pilot

Phase 4 ends with a single January 2023 check. Run from the project root with the development environment activated. Read the [access policy](data-access.md) and [credential instructions](upstox-pilot.md) first.

## Verification

```powershell
python examples/check_data_boundary.py
python -m pytest -q tests/test_pilot_panel.py
python examples/check_upstox.py --panel
```

The first two commands run offline. The last one downloads the public directory and prompts once for the existing Analytics Token in a local interactive terminal. Paste only at the hidden prompt. Never pass a token on the command line or publish the output of HTTP debugging. The directory checks alone do not imply successful historical access.

| Result | Acceptance condition |
| --- | --- |
| Equities | 63 unique (date, symbol) rows. All three stocks on each of the 21 independent session dates. No zero equity volumes. |
| Benchmark | The separate Nifty 50 price index has exactly the same 21 dates. Only OHLC is retained. Index volume is excluded from stock volume checks and features. |
| Partition check | Concatenating the two TCS responses in request order exactly reproduces the monthly dates and all five numeric fields. |
| HOLD | Expected on success. Price adjustments and volume units still need independent reconciliation. No real-data training or storage in this command. |

The command returns 0 only after those acquisition checks succeed. It returns 1 for a failed check or cancellation and 2 for incorrect arguments. The existing [TCS-only check](tcs-history.md) remains available through `--history`.

## Evidence and scope

The current NSE directory must contain exactly the intended EQ mappings. Compare the public identifiers against the [January 2023 HDFC portfolio disclosure](https://bsmedia.business-standard.com/_media/bs/data/announcements/bse/09022023/934a4dd0-07a2-40ee-834b-e45c2afcff31.pdf) by searching for each ISIN.

| Instrument | Identity cross-check | Role |
| --- | --- | --- |
| TCS | INE467B01029 | Stock and partition control |
| ICICIBANK | INE090A01021 | Stock |
| RELIANCE | INE002A01018 | Stock |
| Nifty 50 | `NSE_INDEX\|Nifty 50` | Price benchmark only |

These are present-day survivors chosen for engineering checks. A month-end disclosure helps detect mapping errors. It cannot establish continuous listing, index membership, every historical identifier change or that a provider served the correct security behind a URL. The [V3 candle response](https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/) has no per-candle security identifier. Check identity before requesting data and keep the request key with each in-memory result.

Use the [NSE equity holiday circular](https://archives.nseindia.com/content/circulars/CMTR54757.pdf) for January only. Validate dates before any join. For example, losing a single stock bar on one date leaves 62 stock observations. An inner join across instruments could hide that gap by reducing the sample to 20 apparently complete dates. A missing benchmark could similarly remove three valid stock observations. Stop and investigate. Do not fill gaps or silently change the sample.

## Reliability check

The normal run makes six sequential authenticated reads. QuantLens 1.1.0 paces requests. The first four read 1–31 January, one per instrument. Two additional TCS reads cover 1–16 January (11 sessions) and 17–31 January (10 sessions). Both 16 and 17 January are scheduled sessions, so a one-day boundary error is observable. This small consistency check does not certify all symbols, longer partitions, revision history or historical information availability.

A failed leg aborts the entire batch. The CLI prints only fixed diagnostics, expected identifiers, counts and timings. Never commit API responses or credentials. An access denial, throttling, TLS failure or a requested pause stops the batch. QuantLens permits one retry for a timeout, connection failure or selected transient server error. Investigate a partition mismatch before using either result. Provider revisions are one possible cause.

## Handoff

The CLI discards in-memory results. Per-request metadata tracks the source, instrument key, inclusive dates, retrieval time in UTC and quality status. Retrieval time does not establish when a historical signal was available. Phase 5 will version private data and support offline replay. Phase 6 must verify corporate actions, calendar exceptions, volume units and eligibility before creating real labels. The 2024–25 evaluation period remains sealed. The public model experiment continues to use synthetic inputs.
