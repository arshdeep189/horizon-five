# Corporate actions and comparable closes

Phase 6A covers share arithmetic and the January 2023 evidence check. All prices, volumes and model inputs remain unchanged. The [research protocol](research-protocol.md) defines a five-session **price return**. Cash dividends are excluded.

## A change in units can flip a label

Run `python examples/check_actions.py` offline. The following prices are fictional.

| Event between the two closes | Raw closes | Shares after per original share, F | Comparable return | Class |
| --- | --- | --- | --- | --- |
| Split into two | ₹1,000 → ₹510 | 2 | 2 × 510 / 1,000 − 1 = +2% | 1 |
| One bonus share per two held | ₹150 → ₹102 | 3/2 | (3/2) × 102 / 150 − 1 = +2% | 1 |
| ₹5 cash dividend | ₹100 → ₹98 | 1 | 98 / 100 − 1 = −2% | 0 |

The last example would give +3% including gross cash, assuming entitlement and ignoring costs and taxes. A price-only forecast answers a different question.

For **raw** closes, multiply the ending close by the product of verified share factors effective strictly after t and through t+5. Divide by the starting close and subtract one. An event on t is already reflected in that close. An event on t+5 counts. On comparable closes use the ratio directly. A split from one to two makes ₹1,000 equivalent to ₹500. Applying the factor twice would turn +2% into +104%. A tie stays class 0. Keep unknown endpoints unknown.

- Split factor = total new shares / old shares. A consolidation of five into one gives 1/5.
- Bonus factor = 1 + extra shares / shares held. Never infer the direction of a provider ratio from punctuation.
- Expressing an earlier raw observation in later share units divides each OHLC price by F and multiplies raw share volume by F. This preserves price times volume. Check price and volume conventions separately. Never round fractional restatements to satisfy an indicator interface.
- A dividend-adjusted series can conflict with the target. Quarantine unresolved basis, rights issues, mergers, demergers, identifier changes and ambiguous simultaneous actions. No automatic substitutions.

The [NSE explainer](https://nsearchives.nseindia.com/s3fs-public/inline-files/Corporate_Action_Dividends_Bonus_splits_etc.pdf) covers bonus and split conventions.

## Which date matters?

The announcement describes the decision. The ex-date determines the entitlement boundary. The record date identifies holders for payment. The local retrieval timestamp records when this program saw a response. A date alone cannot establish availability by the forecast cutoff. A retrospective feed can contain revisions.

Use an action within the forecast interval only to score its realized outcome once verified. At feature time, require information available at the cutoff and restate past units only for events effective through t. Exclude any unverifiable input. This ledger has no point-in-time guarantee and is never joined to features.

## A reference independent of the feed

[TCS disclosed](https://nsearchives.nseindia.com/corporate/TCS_09012023172606_SEINT_final.pdf) an interim ₹8 and special ₹67 on 9 January 2023. [NSE/FAOP/55205](https://archives.nseindia.com/content/circulars/FAOP55205.pdf) identifies 16 January as the ex-date and 17 January as the record date. Only the dates and cash amounts are used here. The circular's derivatives adjustments do not determine equity candle treatment.

The check compares the effective date and the unordered amounts with multiplicity. Optional explicit ex, record and announcement dates must agree when supplied. The check does not validate free-text dividend descriptions or prove complete event history. Two payments on one day must survive. A single ₹75 verifies only the total. Duplicates, an unexpected third event and a different pair summing to ₹75 all require review.

## Private, optional run

Use the account holder's terminal in a trusted Git checkout. Follow the [access register](data-access.md), [Upstox usage policy](https://upstox.com/developer/api-documentation/api-usage-policy/) and applicable account terms. Keep the output private.

```powershell
python examples/check_data_boundary.py
python examples/check_actions.py --private
```

Enter the [Analytics Token](https://upstox.com/developer/api-documentation/analytics-token/) at the hidden prompt only. The command checks the current pilot mapping and requests [corporate actions](https://upstox.com/developer/api-documentation/get-corporate-actions/) for the three equity ISINs. It never requests actions for Nifty 50. The endpoint documents no date filter. Responses may include later events. The parser uses expiry_date to select January 2023 before interpreting details. It drops other rows and never requests prices or calculates outcomes. If even receiving later event metadata is unsuitable, run offline only.

A complete parse writes one file in `private/actions/` under the existing Git ignore rule. It contains three equity entries, including empty lists, normalized fields, source, effective window, reference result and UTC retrieval time. A SHA-256 content ID ignores order and retrieval time. A separate file hash covers the full receipt including time. A repeat can create another receipt for identical content. Verify integrity against a trusted hash when replaying. No raw response, provider narrative, credentials or changes to `private/january-pilot/` are intended. The files are unencrypted and local. Keep this folder out of synced or shared locations.

| Status | Interpretation |
| --- | --- |
| PASS | Transport and parsing succeeded, or a specified narrow comparison matched. Empty results do not prove absence. |
| REVIEW | Evidence saved privately. The TCS check is incomplete or another equity has events requiring verification. Exit 1. |
| FAIL | Check identity, access, date scope, malformed data or storage locally. A failed request never publishes a partial batch. Exit 1. |
| HOLD | Always applies after collection. A matching dividend does not establish split treatment, volume units, feed completeness or historical availability. |

Before any real-data training, verify representative splits and bonuses against independent evidence, establish both candle and volume conventions, validate calendars and identities, and document exclusions. Keep real data, hashes, logs and model exports out of Git and CI.




## Historical coverage investigation

The January 2023 TCS reference event could not be
reconciled with the Upstox corporate actions response.

A separate date-scope diagnostic established that the
observed response contained events after January 2023,
with no January or earlier events detected.

No explicit ex-date filtering conflict was detected.

This observation does not establish a universal provider
retention period or explain the missing historical event.

### Research decision

- Treat Upstox corporate actions as supplementary evidence.
- Never interpret missing events as verified absence.
- Require independent evidence for historical adjustments.
- Preserve unresolved coverage as an explicit limitation.
- Keep real-data model training blocked until price and
  volume conventions are independently verified.

No historical candles were modified during this investigation.