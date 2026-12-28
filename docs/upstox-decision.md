# Phase 13B.3 · Upstox pilot decision

**Closed on 28 December 2026.** Use the existing Upstox archive for local comparison only. Stop routine API probes. Do not expand the universe, adjust the stored bars, fit an NSE model or produce real predictions for P4. This is a decision about the evidence available for this study. It makes no general judgment about the provider.

## Why the study stops here

The [Upstox API policy](https://upstox.com/developer/api-documentation/api-usage-policy/) allows retention and private ML research by the account holder and disallows redistributing market data. The [daily endpoint](https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/) documents fields. The [actions endpoint](https://upstox.com/developer/api-documentation/get-corporate-actions/) describes events. Neither page establishes all historical adjustment conventions, complete coverage of the requested years or a historical revision record.

The local review could not reconcile every issuer comparison or recover every known cash event. Monthly statistics do not identify a unique daily price path. Exact daily units, corporate actions, benchmark conventions, historical instrument links and availability at forecast time remain unverified. Even with complete inputs, the H1 pilot yields at most 58 candidate signal dates per stock. It cannot implement the multi-year [walk-forward protocol](research-protocol.md). The final holdout stays sealed.

The public code and tests use invented numbers. Keep all real data, detailed comparisons and any resulting estimates local under the [access policy](data-access.md).

## Optional offline check

From the repository root, run `python examples/check_issuer.py` for the fictional check. The existing H1 archive and the [issuer reference format](issuer-checks.md) support the following read-only command.

```powershell
python examples/check_issuer.py --private --factors
```

Enter the same January reference line at the hidden prompt. The three pilot groups suffice. The full five-group line is accepted for convenience. Only the three archived equities are evaluated. No network, API token or new data files are needed. Keep the LOCAL lines private. Omit `--factors` for the earlier categorical display.

PFC and HAL were temporary controls. Their earlier indicators cannot be converted back to exact factors. The existing optional live mode `--private --probes --factors` can measure a fresh response with the full line, but it is unnecessary for the decision. It makes the same five requests as the earlier probes and may observe revised values. Do not interpret a fresh response as a replay.

### Interpreting the report

For each comparable price field, divide the issuer figure R by the corresponding provider value P. Use monthly extremes of closes for TCS and ICICIBANK. For RELIANCE, PFC and HAL use the high and low of the month. PFC also has a month-end close. Compare the provider's sum of shares with the issuer's total in the opposite direction.

- **Price factor** = R / P, separately for every field.
- **Volume factor** = provider monthly shares / issuer monthly shares.
- **One price scale** tests whether one positive multiplier s can give all observed prices within tolerance. Intersect the intervals [(P − e)/R, (P + e)/R] across fields, where e is ₹0.0050001, the original half-paisa allowance including numerical noise. An empty intersection rejects a single scale under this convention.
- **Max gap INR** is the largest absolute value of P − R/F. For the three archived equities F is the volume factor. For PFC and HAL it is the documented share factor (5/4 and 2) because there is no comparable volume total. FITS means all tested differences are within e. Prices can agree with a common scale and still disagree with the volume factor. The code uses exact fractions internally. Display rounding does not determine the result.

For example, if the reported high and low are ₹110 and ₹90, and the provider shows ₹55 and ₹45, both price factors are 2. A doubled monthly share count is consistent with that scale. An unchanged share count fails the joint check. Neither case identifies the corporate action responsible.

A constant rescaling of every price in a five-session window cancels in the closing-price ratio. A factor that changes within the window can change the label. Two fictional series can have identical monthly highs, lows and volume while one moves from ₹100 to ₹102 and the other from ₹100 to ₹98 over the same five sessions. The regression suite covers this case. No adjustment is inferred or applied from monthly summaries.

## Evidence required to reconsider

1. Establish rights to retain and use the supplied series for the planned private research. Review publication rights independently.
2. Cross-check daily, unadjusted NSE EQ prices and shares at independently documented effective dates. Include dividends, bonus issues, splits and changes of identity. Reconcile the [TCS cash events](issuer-checks.md), [PFC bonus and HAL split](real-data.md) and require a separate review for reorganizations.
3. Verify benchmark basis, market calendar, dated security mappings, actions and revision history. Establish when each input was available under the 08:30 cutoff. A retrospective download alone does not establish that fact.
4. Repeat the outcome-blind [eligibility checks](readiness.md) before expanding. A new source still needs a separate tested admission path. No change to the protocol or the training guards is authorized by this diagnostic.

## Next source

Use [NSE Data for Research](https://www.nseindia.in/static/research/initiatives-data-for-research) for a limited academic request, subject to eligibility and approval. The [research data catalogue](https://nsearchives.nseindia.com/web/sites/default/files/inline-files/Data%20list%20under%20NSE%20Data%20Sharing%20Policy%20for%20Research%20and%20Analysis_20250728.pdf) lists daily prices, volumes and index history. It also describes historical master records and corporate actions under chargeable bulk data. Verify actual coverage, fees and usage conditions. Do not scrape the website or assume a download grants redistribution rights.

The [unsent request draft](nse-request.md) covers only the existing validation scope. No application, payment or account action is part of this repository. If access is unavailable, preserve the result as a data engineering pilot and report the market prediction question as unanswered.
