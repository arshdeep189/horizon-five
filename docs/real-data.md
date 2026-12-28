# Phase 13B.1 · Are historical bars comparable?

A stock split changes the number of shares. An apparent price drop can therefore be a unit change. A series that looks continuous may already have been adjusted. Adjusting twice would create a false return. This step records evidence and leaves every original value intact.

## Run locally

Use a clean checkout with the existing Python 3.13 development environment. Run one process at a time. The first command uses three fictional pairs. CI runs only that mode and mocked tests.

```powershell
python examples/check_real_data.py
python examples/check_real_data.py --private --events
python examples/check_real_data.py --audit
```

The private command checks ignored paths, verifies any existing January archive and validates the current directory mappings before a first download. Enter your own Upstox Analytics Token only at the hidden prompt. No account or order endpoints are used.

- On first use, fetch TCS, ICICIBANK, RELIANCE and the Nifty 50 price index for the January–June 2023 sessions. All four responses must pass before saving the local SQLite and Parquet snapshot under `private/h1-2023/`. Equity volume must be a positive share count. The index is OHLC only.
- If an H1 archive exists, replay it without downloading replacement bars. An invalid archive blocks automatic recovery. Preserve it for review. The `--private` command alone skips the extra event requests.
- Compare every January field against the unique audited head under `private/january-pilot/`, if present. Count one changed row even if multiple fields differ. A missing archive or any revision requires review. Never overwrite either version.
- With `--events`, inspect the TCS pair already in H1 and request two additional two-session pairs for PFC and HAL. The extra bars stay in memory and never enter the study panel. Repeating this option requests those pairs again. A missing pair stops the check and leaves the H1 snapshot intact.
- Use `--audit` for an offline read of the archives. It needs an existing H1 snapshot, never prompts for a token and does not repeat the event checks.

The [2023 cash calendar](adjustments.md) has **122 H1 sessions** including June 28 and excluding June 29. Expect 366 equity rows and 122 benchmark rows. At most 122 − 59 − 5 = **58** dates per stock have both a 60-session trailing window and a fifth future session in this file. The first such window ends March 28 and the fifth session is April 6. This count is a calendar bound. It does not account for eligibility, feature warm-up or overlapping outcomes.

## Read the checks

| Control | Sessions in 2023 | Evidence sought |
| --- | --- | --- |
| [TCS dividend](https://archives.nseindia.com/content/circulars/FAOP55205.pdf) | Jan 13 and 16 | No share change. Test against raw prices if available. The previous incomplete action feed remains unresolved. |
| [PFC bonus](https://archives.nseindia.com/content/circulars/FAOP58448.pdf) | Sep 20 and 21 | One extra share per four held gives a factor of 5/4. |
| [HAL split](https://nsearchives.nseindia.com/content/circulars/FAOP58629.pdf) | Sep 27 and 28 | Two shares per old share. The [correction](https://nsearchives.nseindia.com/content/circulars/CML58633.pdf) supersedes the [September 29 effective date](https://archives.nseindia.com/content/circulars/CML58539.pdf). |

HAL changes ISIN. The request uses the post-event identifier for both days to check whether the provider supplies a linked series. A complete pair cannot authenticate the historical linkage. Do not splice responses or substitute the next available day.

For a share factor F, express a pre-event raw price in post-event units by dividing by F. Multiply raw share volume by F. In a fictional 2-for-1 split, ₹200 and 10,000 shares become ₹100 and 20,000 shares. This calculation applies only to the older observation. Cash dividends do not create shares and the research target excludes cash income.

- Let g be ex-day open divided by previous close. For a split or bonus, `RAW_LIKE` means |gF − 1| < 0.08 and `CONTINUOUS` means |g − 1| < 0.08. Otherwise report `INCONCLUSIVE`. The 8% tolerance is an exploratory heuristic. Overnight news and ordinary price changes can fool either test. TCS reports `CASH_EVENT` without this inference.
- `NO_REFERENCE` means no independent pair has been supplied. It is expected on the first run. Trading activity naturally varies across dates. Comparing one day's volume with the next cannot identify a restatement.
- With an independent pair, compare ex-day OHLC and volume separately. An `ANCHOR_MISMATCH` prevents a conclusion for that field. Otherwise the preceding observation can give `RAW_MATCH`, `RESTATED_MATCH`, `AMBIGUOUS` or `MISMATCH`. Require all four prices to agree within ₹0.05 each. Require exact raw volume and allow half a share for rounding restated volume. Later actions and differing quote conventions can cause mismatches.

## Optional independent check

Skip this step until you have a separately authorized, independent source for raw NSE EQ observations. No file is required for the initial pilot. Never use a second download from the same feed as ground truth.

Create a private UTF-8 CSV at `private/raw-reference.csv` with the following header and two rows per supplied event, up to six rows. Use ISO dates, rupees, integer shares and a local source identifier. Maintain the actual licensing and provenance record locally. The parser checks structure and rejects an explicitly named Upstox reference. It cannot certify independence or usage rights.

```csv
date,symbol,isin,open,high,low,close,volume,source_id
```

Use INE467B01029 for TCS, [INE134E01011 for PFC](https://nsearchives.nseindia.com/corporate/PFC_23012024175807_CGRPDF.pdf), [INE066F01012 before the HAL split](https://nsearchives.nseindia.com/content/circulars/CMPT58637.pdf) and [INE066F01020 after it](https://archives.nseindia.com/content/circulars/CML58539.pdf). Run `python examples/check_real_data.py --private --events --reference`.

## What stays blocked

A successful check ends in **HOLD**. It does not calculate labels, score liquidity, fit models, open 2024–2025, or authorize a P4 export. A match on two dates cannot establish complete action coverage, a stable basis across all instruments, dated identities or what was available at the historical forecast cutoff. A contemporary download has a retrieval timestamp, not a historical availability guarantee. Keep the [frozen research protocol](research-protocol.md) in force.

Reviewed on 28 December 2026. The [Upstox API usage policy](https://upstox.com/developer/api-documentation/api-usage-policy/) allows local storage and private ML research for the account holder and bars market data redistribution. Confirm that your account terms still apply before running. The [historical API](https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/) and [action endpoint](https://upstox.com/developer/api-documentation/get-corporate-actions/) do not by themselves prove historical completeness. Keep tokens, rows, references, archives and real-data outputs private under the [project policy](data-access.md).
