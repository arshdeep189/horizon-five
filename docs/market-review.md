# Phase 16H · Can the real pilot support a forecast?

**Decision on 31 December 2026 · Hold real training.** Keep the existing H1 2023 Upstox archive for private comparison. No new data acquisition, NSE model, real P4 export or trading decision follows from this review. Use fictional data and clearly labelled raw logistic estimates in the public dashboard. [Phase 16G](recalibration-run.md) tested recalibration on simulated paths only.

## Separate the permission from the evidence

| Source | Storage and analysis | Publication | Decision for this study |
| --- | --- | --- | --- |
| [Upstox API policy](https://upstox.com/developer/api-documentation/api-usage-policy/) | Account holders may retain data locally long term and conduct private analysis, ML research and backtests under the applicable terms. | The policy prohibits sharing market data and displaying it to other users, including free educational sites. It does not expressly clear every derived artifact. | Private comparisons only. Keep real charts, weights, scores, predictions and exports out of GitHub, Kaggle, hosted apps and CI. Seek written clarification on any derived release. |
| [NSE academic route](https://www.nseindia.com/static/research/initiatives-data-for-research) · [policy ``6.5, 8](https://nsearchives.nseindia.com/s3fs-public/inline-files/NSE_Data_Sharing_and_Usage_Policy_0.pdf) | Approved non-commercial academic work under documented restrictions and confidentiality. Confirm the recipient, scope, comparison rights, ML use, storage duration and deletion terms. | Review each intended output under the agreement. Academic access alone does not establish permission for a personal investing tool or public demo. | Preferred route for independent evidence. This repository contains no approval or delivery. |
| [NSE end-of-day subscription](https://www.nseindia.com/static/market-data/eod-historical-data-subscription) · [NSE Indices products](https://www.niftyindices.com/offerings/data-subscription) | Alternative enquiries if the research route cannot cover the study. Confirm historical depth, fields, benchmark use and licence before ordering. | Verify separately. | No purchase or use assumed. |
| Horizon Five simulations | Generated locally with no provider observations. | Fictional inputs and reviewed simulation results only. | Demonstrate methodology and failure cases. |

The [research catalogue](https://nsearchives.nseindia.com/web/sites/default/files/inline-files/Data%20list%20under%20NSE%20Data%20Sharing%20Policy%20for%20Research%20and%20Analysis_20250728.pdf) lists daily prices, volumes and index history. Bulk corporate data and historical security masters can carry charges. Confirm actual delivery, fees and availability. The [website terms, section 9](https://www.nseindia.com/static/nse-terms-of-use) prohibit systematic or automated collection. Use authorized delivery channels. Retain a dated copy of applicable terms privately and review them again when purpose or audience changes.

## Check the request before comparing data

The [small pilot draft](nse-request.md) is for selected 2023 validation windows. The separate **development** scope uses the [12 frozen names](../src/horizon_five/data/universe.py), 2014 warm-up and 2015–2023 development. PFC and HAL are event controls. Keep the 2024–2025 test period sealed and 2026 reserved. Present-day selection still creates survivorship bias.

Use the following command with the actual proposed names. Single quotes keep the ampersand in M&M intact in PowerShell. A name mismatch returns exit code 1 and lists missing candidates. Verify unexpected names locally. Changing membership requires a new recorded decision before examining outcomes.

```powershell
python examples/check_market_review.py --symbols 'TCS,INFY,ICICIBANK,HDFCBANK,ITC,HINDUNILVR,RELIANCE,ONGC,MARUTI,M&M,SUNPHARMA,DRREDDY'
```

### Short development request · Unsent wording

For a full development enquiry, select **Daily reports**. Under **Others** specify the extra reference records. Follow the current [NSE instructions](https://www.nseindia.com/static/research/initiatives-data-for-research) for submission. Clarify an existing request under its original reference if needed.

**Data justification · 351 characters**

> For non-commercial academic ML validation, please provide 2014-2023 daily raw NSE EQ OHLC (INR) and shares for TCS, INFY, ICICIBANK, HDFCBANK, ITC, HINDUNILVR, RELIANCE, ONGC, MARUTI, M&M, SUNPHARMA and DRREDDY, plus NIFTY 50 price index OHLC. Please confirm costs, local retention, private ML and cross-source checks. Public demos use synthetic data.

**Others · 100 characters**

> Trading sessions, dated ISIN/series, suspensions, corporate actions, publication and revision times.

Specify that the benchmark is the price index, excluding reinvested dividends. Ask for exchange holidays and special sessions, action ratios, ex-dates, cash components, source files as first published and subsequent corrections. Confirm any eligibility or sponsorship requirements. Keep personal details and agreements private.

## Reproduce the review

```powershell
python examples/check_market_review.py
python -m pytest -q tests/test_market_review.py
```

The first command exercises invented observations on the controlled 2023 calendar. The pilot symbols identify the schema. No token, local market file, network, simulation seed or model is used.

**Optional local archive check** — run `python examples/check_market_review.py --private` only with the original ignored `private/h1-2023` archive. The command checks Git boundaries, replays the unique verified snapshot, and checks the pilot metadata, equity panel and separate benchmark. It expects 366 equity rows and 122 benchmark rows. It never fills a gap, downloads a replacement or requests a token. Keep LOCAL output private.

### What the counts mean

The calendar has 122 sessions. A 60-session lookback includes today. The first possible signal is 28 March. Reserving five later closes leaves the last possible signal on 22 June. That gives **122 − 60 + 1 − 5 = 58** possible dates per stock, or **174** stock-dates across three names. These share market shocks and overlap. We have computed no outcomes and admitted no real rows.

The [daily API](https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/) advertises daily history from January 2000 with a ten-year request limit. That does not verify each listing's coverage or the basis of the archived bars. The [actions endpoint](https://upstox.com/developer/api-documentation/get-corporate-actions/) describes events by ISIN. A successful response cannot certify a complete history or what was known at an earlier cutoff. The [earlier review](upstox-decision.md) left daily reconciliation and known cash events unresolved.

### Optional independent reference

Use only after confirming permission to retain and compare both sources. Start with the three H1 equities. Keep original files, delivery terms, source identifiers, extraction rules and a dated record of any corrections privately. Extract just the permitted H1 slice locally and leave any sealed years untouched. Never substitute an export of the broker archive as its own reference.

The comparison accepts one normalized UTF-8 CSV at `private/h1-reference.csv`, up to 256 KiB. This is a local interchange format. The command cannot import arbitrary exchange formats. Example with an invented price and quantity follows.

```csv
date,symbol,isin,open,high,low,close,volume,source_id
2023-01-02,TCS,INE467B01029,100,105,95,100,12345,fictional
```

- Supply authorized daily NSE EQ bars in raw INR and traded shares. Check the EQ series, dates and effective identities before normalization. Use the pilot ISINs in [history.py](../src/horizon_five/data/history.py). Keep index records separate.
- Use ISO dates, positive decimal prices with up to 10 integer and 8 fractional digits, and positive whole shares with at most 18 digits. Use one local source label of 1–64 ASCII characters beginning with a letter or digit, followed by letters, digits, dots, underscores or hyphens. A label can never establish independent origin or permission.
- Run `python examples/check_market_review.py --private --reference`. Out-of-period dates, unexpected identities, duplicate keys, invalid ranges, zero volume, mixed sources and an empty file stop the check. A partial file reports absent stock-dates explicitly.
- For each stock, the 122 dates partition into missing, price-only difference, volume-only difference, both different and agreement. All four OHLC values are compared at the archive's round-trip decimal representation. Integer shares must match exactly. Investigate rounding and adjustments separately. A difference cannot establish which source is wrong.
- **Windows** counts dates with agreement on all 60 stock input bars and the closing price exactly five exchange sessions later. This retrospective diagnostic never determines whether a prediction would have been issued. No target, returns or features are produced. The final session's volume cannot affect its role as an endpoint. A missing close stays missing. The fictional exercise therefore reports 57, 58 and 57 windows.

A successful comparison returns exit code 0 even when values differ. **HOLD remains in effect even with exact agreement.** The benchmark is validated against the archived specification only. Its external comparison, action history and as-of timestamps remain separate.

## What would change the decision?

| Evidence still needed | Acceptance condition |
| --- | --- |
| Permitted scope | Record the applicable terms for every source, purpose, recipient and output. |
| Coverage | Reconstruct 2014–2023 exchange sessions independently, including changes to holidays and special sessions. Explain gaps and suspensions. Verify the NIFTY 50 price series separately. |
| Dated identities | Establish effective symbol, ISIN and series, and resolve reorganizations or discontinuities without splicing unrelated securities. |
| Price, shares and actions | Reconcile the daily pilot. Check cash events, bonuses, splits, complex events and the scope of event coverage. Apply each necessary adjustment once. Exclude cash income from the price target. |
| Historical availability | Establish original publication and correction times for bars, identifiers, index and actions by 08:30 IST before the next session. A recent download cannot prove historical availability. |
| Admission | Reapply the [eligibility rules](readiness.md) using only information then available. Preserve every rejection reason. Require a tested source adapter and the [chronological development protocol](research-protocol.md) before any real model comparison. |

If original vintages cannot be recovered, a separately authorized prospective archive could record actual arrival times and revisions. It could support a future study. It cannot recreate what was observable in 2015. The current NSE prediction question remains open.
