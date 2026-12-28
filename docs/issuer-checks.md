# Phase 13B.2 · Can the archive reproduce January across five issuer reports?

A continuous price around an ex-date can result from a prior adjustment or an ordinary market move. Test a full month before the September 2023 share changes against contemporaneous issuer summaries. These filings are independent of the Upstox API, although both can ultimately reflect NSE data. They provide a cross-check of the delivery path. They cannot certify the original trades.

## Reproduce

Use the Python 3.13 environment and the existing [H1 archive](real-data.md). Run from the project root.

| Command | Scope |
| --- | --- |
| `python examples/check_issuer.py` | Five invented examples. No files, token or network required. |
| `python examples/check_issuer.py --private` | Verify and read the stored H1 snapshot. Compare January for TCS, ICICIBANK and RELIANCE. No network or token. |
| `python examples/check_issuer.py --private --probes` | Also fetch January for PFC and HAL and inspect corporate actions for the three pilot issuers. Five additional requests in memory. |

Private mode checks the Git boundary and the H1 snapshot before reading any input. At the first hidden prompt paste **one line** in the format below and press Enter. The example values are invented. Replace them with the January 2023 NSE columns from the sources below. Use rupees, plain integer shares and no thousands separators. Labels are mandatory. The last two groups can be omitted together in offline mode. The program checks the fields and month but cannot verify the transcription or its origin.

```text
2023-01 | TCS 100 100 2100 | ICICIBANK 100 100 2100 | RELIANCE 110 90 2100 | PFC 137.50 112.50 125 | HAL 220 180
```

Only the second prompt in `--probes` accepts an Upstox Analytics Token. The [actions API](https://upstox.com/developer/api-documentation/get-corporate-actions/) returns issuer history including later metadata. Only first-half 2023 events are assessed. The code checks for conflicting ex-dates across the filter boundary. Skip the probes if even receiving later metadata is unsuitable. Neither mode requests prices from the 2024–2025 holdout.

Do not enter credentials on the command line. Keep the inputs, receipts and any real results private in line with the [access register](data-access.md) and the [Upstox policy](https://upstox.com/developer/api-documentation/api-usage-policy/). The public tests and examples use fictional values. The checks save no new market files, do not update either prior archive and grant no rights to redistribute source tables or use them as model inputs.

## Reference map

Use the January row in each FY 2022–23 report. Select **NSE**, excluding BSE, combined volumes and US depositary shares. These inputs serve a one-month diagnostic only.

| Symbol and report | Fields in order | Aggregation from 21 January sessions |
| --- | --- | --- |
| [TCS](https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2022-23/ar/annual-report-2022-2023.pdf#page=128) | High close, low close, shares traded | Maximum and minimum daily closes, sum of shares |
| [ICICIBANK](https://nsearchives.nseindia.com/corporate/ICICIBANK_02082023154919_NSEBSE2023.pdf) · Directors’ Report, Market Price Information, printed page 95 | High close, low close, shares traded | Maximum and minimum daily closes, sum of shares |
| [RELIANCE](https://www.ril.com/sites/default/files/2023-09/RIL-Integrated-Annual-Report-2022-23.pdf) · Stock Market Price Data | High, low, shares traded | Maximum daily high, minimum daily low, sum of shares |
| [PFC](https://www.pfcindia.co.in/ensite/DocumentRepository/ckfinder/files/Investors/Annual_Reports/PFC_AR_2023.pdf) · Market Price Data | High, low, month-end close | Maximum high, minimum low, last scheduled close |
| [HAL](https://hal-india.co.in/backend/wp-content/uploads/2023/07/Annualreport_22-23.pdf#page=89) · Monthly share price | High, low | Maximum high, minimum low |

TCS and ICICI Bank explicitly specify closing prices. For the other three companies, high and low are interpreted as intraday extrema. Review this convention if results differ. Require the exact independent session calendar, valid daily ranges, one row per date, positive integer volume and a single matching symbol. February through June never contribute to these monthly statistics.

## Reading the categories

- **REPORT_MATCH** means all tested price fields agree to within half a paisa plus ₹0.0000001 numerical tolerance. **FACTOR_MATCH** means all fields match the reported prices divided by the documented [bonus or split factor](real-data.md). Only PFC (5/4) and HAL (2) test this second hypothesis. If both fit, the result is **AMBIGUOUS**. A match cannot establish the adjustment date or policy for every historical candle.
- **ALL_LOWER**, **ALL_HIGHER** and **MIXED_DIFFERENCE** compare against the published range after the match tests fail. One differing field is enough to prevent a match. Do not fit an arbitrary correction from the discrepancy. Review rounding, later corporate actions, series, time conventions and transcription. For example, [NSE scheduled a special Reliance pre-open in July 2023](https://archives.nseindia.com/content/circulars/CMTR57524.pdf). A complex reorganization needs its own evidence.
- **TOTAL_MATCH** requires exact agreement with the monthly share count. **TOTAL_ABOVE** and **TOTAL_BELOW** describe the archive relative to the report. A sum can hide offsetting daily errors. A price match conveys no information about whether volume was restated.
- The PFC and HAL tables do not include comparable monthly volume. Report **NO_REFERENCE**. If an exact, unrounded restatement multiplies an integer share count by a reduced fraction p/q and returns integer shares, that result must be divisible by p. One odd HAL count therefore rules out exact doubling of every daily integer count. For PFC the divisor is five. **RULED_OUT** rejects only that exact model. Rounding or other transformations remain possible. **NOT_RULED_OUT** provides no proof.
- Both probes request the post-event identifier for the full month. HAL changed ISIN. An API response cannot establish that historical link. Do not substitute another identifier or stitch bars.

## Action coverage and decision

For TCS compare January against [NSE/FAOP/55205](https://archives.nseindia.com/content/circulars/FAOP55205.pdf) and the [existing component check](corporate-actions.md). Require separate ₹8 and ₹67 cash events with explicit January 16 ex-dates for a component match. A single ₹75 is **COMBINED_ONLY**. For June compare the [issuer notice](https://www.tcs.com/content/dam/tcs/pdf/discover-tcs/investor-relations/corporate-actions/2023-24/intimation-record-date-payment-final-dividend-equity-shares-financial-year-2022-23.pdf) with [contemporaneous ex-date reporting](https://economictimes.indiatimes.com/markets/stocks/news/tcs-among-4-stocks-that-turned-ex-dividend-today/articleshow/101009284.cms). Require a single ₹24 cash dividend, explicit June 15 ex-date, no share ratio and agreement of any supplied record date. An issuer record date alone cannot establish the ex-date.

**MISSING** means an expected month's rows were absent from this response. Other events, incomplete fields or inconsistent dates require review. No complete register is asserted for ICICIBANK or RELIANCE. Empty responses remain **NO_ROWS_UNVERIFIED**. The result does not modify the prior January receipt. A new match cannot establish what was available at an earlier forecast cutoff.

A completed diagnostic exits 0 even with discrepancies. A blocked, malformed or incomplete request exits 1. Unknown command options exit 2. **HOLD** remains in force in every case. Do not expand the universe, infer daily adjustments, compute real features, fit or export. Reopening requires the [full evidence check](readiness.md), including independent daily units around effective dates, benchmark treatment, identity continuity, complete event history and timestamped input availability.
