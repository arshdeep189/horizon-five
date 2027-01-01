# Historical data access and pilot plan

**Phase 4.1 · Public terms reviewed 27 December 2026 · No live fetch in this step**

Use Upstox for a small, private historical data pilot under the account holder's own access. Use independently generated synthetic data for every public demonstration. The original access plan is preserved below. [Phase 13B.3 closed the pilot](upstox-decision.md) and retained the source for private comparisons only.

## Source register

The links below are the evidence for this decision. Check the applicable account terms again before first use, after a policy change and before any change in audience, hosting or distribution. Keep a dated reference with each private snapshot.

| Route | What the source establishes | Horizon Five decision |
| --- | --- | --- |
| [Upstox API usage policy](https://upstox.com/developer/api-documentation/api-usage-policy/) | The account holder may use API data privately for ML research and backtesting and may retain both source and normalized data locally without a stated time limit. Public display to other users and raw redistribution are prohibited, including free educational platforms. | Selected for private work. Use the documented API within its limits and check the [general terms](https://upstox.com/terms-of-use-and-privacy-policy/) and any account-specific restrictions. |
| [NSE website terms](https://www.nseindia.com/static/nse-terms-of-use) | Section 9 prohibits systematic or automated collection from the website and app. A downloadable file does not establish all downstream permissions. | Exclude website scraping and unofficial website endpoints. |
| [NSE Data for Research](https://www.nseindia.com/static/research/initiatives-data-for-research) and [NSE data policy, sections 6.5 and 8](https://nsearchives.nseindia.com/s3fs-public/inline-files/NSE_Data_Sharing_and_Usage_Policy_0.pdf) | Approved academic, noncommercial projects can apply. The applicable agreement determines redistribution rights. | Alternative if the work becomes a DTU research project. Use the official request form and nseri@nse.co.in. Specify ML use, collaborators, retention and planned publications. No application has been sent. |
| [Zerodha Kite Connect terms](https://kite.trade/terms/) | The API content clauses restrict permanent copies and database creation absent express permission or applicable legal authority. | No verified basis here for the planned persistent research archive. Do not substitute this feed without a separate review. |
| Original synthetic generator | Simulations use fictional tickers and independent generated shocks. | Public examples, tests and demo use only these inputs. Keep third-party software licences separate. |

## What can leave the private workspace?

| Item | Decision |
| --- | --- |
| Original implementation, methodology, fictional fixtures and synthetic-only results | Eligible for the public repository after review. No embedded provider responses or secrets. |
| Upstox market data, source responses, normalized rows and price charts | Keep local. No public repository, hosted demo, shared notebook, CI fixture or upload to a third party. |
| Real-data model weights, coefficients, features, aggregate evaluation scores, probabilities and P4 exports | Keep private under project policy. The reviewed API page does not settle publication rights for every derived output. Ask for written clarification for each planned release. |
| Credentials and account details | Never share. Use a local secret or ignored environment file. Keep tokens out of CLI arguments, notebooks, logs and screenshots. |

A possible clarification request for support@upstox.com, if publication becomes relevant, follows. This is an unsent draft.

> I am a student conducting private ML research on historical daily NSE candles through my own Upstox account. I will keep the input data and charts private. May I publish aggregate out-of-sample losses without per-date rows? Separately, may I publish fitted coefficients, downloadable model weights or symbol-level probabilities? Please identify the applicable conditions for each output, including any separate exchange approval.

## Pilot specification

1. **Credentials.** Use the [read-only Analytics Token](https://upstox.com/developer/api-documentation/analytics-token/) locally in the later live step. It supports historical data and fundamentals without a static IP. Its stated validity is one year, with only one active token per account. Check for an existing token before generating another. No order endpoints are needed.
2. **Identity.** Resolve TCS, ICICIBANK and RELIANCE from the [instrument file](https://upstox.com/developer/api-documentation/instruments/) using NSE_EQ and EQ. Verify each symbol, instrument key, ISIN and effective dates, including historical changes. Carry the Nifty 50 price index separately as a benchmark. The fixed, present-day equity sample has survivorship bias.
3. **First window.** Use 1–31 January 2023 for the initial smoke test. This is a proposed development-period engineering check. Keep 2024–2025 sealed and 2026 reserved as in the [protocol](research-protocol.md). Do not train on the pilot. Do not expand the panel until identity, units, coverage and adjustments pass review.
4. **Requests.** [Historical candles V3](https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/) documents daily availability from January 2000 and a maximum ten-year request. Actual history depends on instrument and listing. Use a single month first, then yearly partitions for reproducibility. Observe all [rate limits](https://upstox.com/developer/api-documentation/rate-limiting/). Stop on authentication denial or throttling, and retry only bounded transient errors. Record inclusive bounds and retrieval time.
5. **Integration.** Reuse the pinned QuantLens daily fetcher and parser through the Horizon Five provider interface. Preserve the private source basis, store the index separately, and validate against a verified exchange calendar. The simulator's weekdays cannot establish actual exchange sessions. Never silently fill a missing bar.
6. **Price basis.** The [corporate actions endpoint](https://upstox.com/developer/api-documentation/get-corporate-actions/) lists events by ISIN. The reviewed historical endpoint does not specify event-by-event OHLC and volume adjustment conventions. Record the basis as unknown until documented or reconciled against independently verified events. A one-month smoke test cannot establish this. Check split, bonus, cash-dividend and complex-action windows separately in development history before admitting labels.

### Why adjustment verification matters

Suppose one share is worth ₹100 at the signal close. A two-for-one split occurs, and each new share closes at ₹51 on the fifth session. On an unadjusted series the naive calculation gives −49%. On a comparable basis, $2(51)/100-1=+2\%$, class 1. If the old price is already restated to ₹50, use $51/50-1$ directly. Applying the split twice would fabricate a 104% return.

The target excludes cash dividend income. Verify the volume unit independently. Block uncertain observations and record the reason rather than guessing. For historical features use only information available at their cutoff.

## Local check before staging and pushing

Use a Git checkout with the tracked root ignore file. Keep live data under the ignored root private directory. No live data or token is required for the following commands.

```sh
python examples/check_release.py
git diff --cached --stat
git diff --cached
```

Review the diff locally. Keep private content out of chat. The path check in `python examples/check_data_boundary.py` verifies that the staged root ignore rules match the working copy, runs ten ignore probes and checks the Git index for reserved paths, including files added by force. Keep local files under the designated ignored roots.

The [release check](public-demo.md#release-check-before-pushing) adds a limited scan of tracked content and compares the staged dashboard inputs with the local files. A local check before pushing can catch an accidental disclosure earlier than CI. The check does not inspect history, external storage or text inside screenshots. Always review the intended files yourself.
