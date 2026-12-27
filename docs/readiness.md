# Phase 6C · Candidate policy and pilot quality report

**Decision: proceed with synthetic target construction. Hold real-data training.**
The January 2023 engineering pilot covers three stocks for 21 sessions. Even a perfect replay cannot satisfy a 60-session history rule. Nine additional candidates remain outside acquisition. No liquidity claim or return estimate follows from the pilot.

## Frozen design

The preselected list comes from the original project roadmap. The six group labels are research categories. They make no claim about dated exchange sector classifications.

| Group | January pilot | Additional candidates |
| --- | --- | --- |
| Technology | TCS | INFY |
| Banking | ICICIBANK | HDFCBANK |
| Consumer staples | — | ITC, HINDUNILVR |
| Energy | RELIANCE | ONGC |
| Autos | — | MARUTI, M&M |
| Pharmaceuticals | — | SUNPHARMA, DRREDDY |

Nifty 50 supplies context separately. No index volume or benchmark labels enter the stock screen. No additional provider requests are authorized by the candidate list. The configuration ID is `0a4a7bc48db988fb49ba1e9daf97276a208441ae4b5a84de2609abff560505db`. It fingerprints the list, groups, pilot, 2023 calendar ID, lookback, threshold and policy version. Keep the Git revision too. The fingerprint does not cover implementation code or data. Any methodological revision requires a new policy version, recorded rationale and new tests before viewing results.

**Survivorship limitation.** This fixed selection of present-day equities omits firms that disappeared. Dated eligibility cannot repair that selection. Report conclusions only for the selected names and periods. Never replace a name after seeing weak forecasts. A broader study needs dated membership, delistings, historical identifier mappings and an exit treatment.

## Daily decision

On a completed session t evaluate each security independently. Take t and its 59 preceding scheduled sessions. Require all 60, including today. The signal cutoff is 08:30 IST before the next session under the [research protocol](research-protocol.md). Finalized bars, identity data and the action book must be available by the cutoff. An identifier break requires investigation before any histories can be joined. A suspension or missing bar cannot pull an older observation into the window.

For each session multiply the rupee close by raw shares traded. Sort those 60 products. Average the 30th and 31st values using one-based positions. Require at least ₹10 crore (₹100,000,000). This is a research threshold fixed before model comparisons. It approximates traded value and says nothing about spreads, impact or executable size. Raw prices and raw shares must use consistent units. The product is unchanged by a verified split when price and volume are restated together.

| Synthetic case | Evidence | Decision |
| --- | --- | --- |
| COMET | ₹100 × 1,000,000 every day | ELIGIBLE at the inclusive boundary |
| FLASH | 59 days at ₹9 crore and one at ₹1,000 crore | EXCLUDE for this date, median ₹9 crore |
| GAP | A missing scheduled bar | HOLD with no median |
| RENAME | Identifier changes inside the window | HOLD pending continuity evidence |

Recompute each day. A temporary liquidity exclusion never deletes the security. A future suspension or missing outcome must never erase an earlier forecast. Preserve unscorable forecasts in the target builder. A hold is neither a negative target nor an illiquidity finding.

## Reproduce without credentials

From the repository root, run the fictional exercise and tests.

```powershell
python examples/check_readiness.py
python -m pytest -q tests/test_universe.py tests/test_readiness.py
```

The example supplies fictional identities, raw unit declarations, a complete no-action book and a synthetic availability timestamp. The tests perturb future data, neighboring stocks and the exact threshold. The synthetic path exercises the [Phase 6B guards](adjustments.md). No public example admits real-data rows. Matching the policy does not grant trading or publication permission.

### Optional private replay

On an idle, trusted workstation with the original Phase 5 pilot, run `python examples/check_readiness.py --private`. The command checks Git boundaries, replays the existing January archive, requires one terminal snapshot and compares the manifest declarations with the pilot specification. It matches both tables against the Phase 6B calendar. It performs no provider request, prints no prices or private hashes and writes no new research artifacts. Keep private outputs local.

| Check | Evidence required | Interpretation |
| --- | --- | --- |
| Archive | Checksums, lineage, request history when recorded, no orphan files, correct scope | A failed replay exits 1. Resolve locally before using the archive. |
| Sessions | 63 equity rows across 21 dates and 21 separate benchmark dates | A structural pass establishes coverage for January only. |
| Warm-up | 60 scheduled dates per stock | 39 sessions short even if all bars are valid. No median computed. |
| Identity and vintage | Historical identity chain and proof of availability at each cutoff | Current mappings and retrospective download times are insufficient. |
| Price, volume and benchmark | Explicit independently reconciled units | Original declarations remain unverified. |
| Corporate actions | Dated, complete evidence linked to the price snapshot | A separate receipt cannot certify an older snapshot. The [TCS check](corporate-actions.md) found a coverage gap. |
| Other nine candidates | No archive within this pilot | NOT_ACQUIRED. No inference about liquidity or performance. |

A successful audit exits 0 even when decisions are HOLD. The three pilot stocks have outstanding evidence requirements. A zero-volume row adds its own review flag. The nine others remain out of scope. A missing or corrupted archive is a failure. The implementation never promotes this pilot to a training dataset.

## Reopening real-data admission

1. Verify rights for the intended use and keep the [data access register](data-access.md) current. Confirm dated series and identifier continuity, including restructurings.
2. Obtain independently corroborated action coverage. Reconcile the [historical candle fields](https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/) and [event fields](https://upstox.com/developer/api-documentation/get-corporate-actions/) against dated split, bonus and dividend examples. Establish price, volume and index conventions separately. Resolve missing events before adjusting.
3. Extend the calendar and reconcile benchmark dates for the proposed development and warm-up periods. Bind point-in-time evidence to versioned snapshots. Record all exclusions without inspecting outcomes. Keep the proposed 2024–2025 evaluation sealed.
4. Re-audit the three pilot names before expanding acquisition. Implement and test a reviewed real-data admission path separately. Never relabel provider rows as synthetic to bypass a hold.
