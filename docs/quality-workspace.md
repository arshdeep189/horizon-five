# Phase 17E · Data quality and provenance

Open **Data quality** to test the two-stock development replay. Changing a control creates a temporary equity panel in memory. The original forecasts, research results, benchmark and public files stay unchanged. The dashboard never recalculates returns, trains a model or opens a broker archive.

## A missing observation can reverse the answer

Select **ALPHA**, **14 Jun 2023**. The five later sessions are 15, 16, 19, 20 and 21 June. The original price return from 14 to 21 June is approximately **+0.49%**. Select **Missing stock bar**. If the program simply counted the next five available rows, it would use 22 June and report approximately **−1.11%**. That would flip the class and change the question. The correct endpoint remains 21 June and the return on the damaged copy stays unknown.

| Validation case | Equity rows | Distinct stock-dates | Expected decision |
| --- | ---: | ---: | --- |
| Original data | 328 | 328 | Pass the structural check. |
| Missing stock bar | 327 | 327 | Reject the panel. The selected stock lacks its fifth close. |
| Missing equity session | 326 | 326 | Reject the panel. Both stocks lack the same session. |
| Duplicate replaces a bar | 328 | 327 | Reject the duplicate. The missing endpoint is counted separately. |
| High below close | 328 | 328 | Reject an impossible price range. |
| Zero volume | 328 | 328 | Review the zero-volume bar. Withhold the selected outcome. |

The existing [panel validator](data-quality.md) stops at the first failed rule. The workspace also counts missing keys and duplicates independently. The separate [target builder](targets.md) can retain an issued forecast with an unavailable endpoint. A structural panel failure blocks use of the damaged panel. The offline checks exercise missing outcomes separately to verify that the scheduled horizon stays fixed.

## Why 328 bars, 120 forecasts and 80 scored rows?

The [pilot](../src/horizon_five/pilot.py) generates ALPHA, BETA and a separate simulated MARKET index using seed 42. It aligns them to 164 dates on the [2023 session calendar](../src/horizon_five/data/calendar.py) from 2 January through 30 August. The equity series use raw simulated prices, whole shares multiplied by 30 and an empty corporate action history. MARKET contributes one closing value per session and never receives an equity label.

- Two stocks over 164 sessions give 328 expected equity keys. The application checks against this independent calendar even when both equities lose the same date.
- Warm-up and fitting history precede the first evaluation signal. Each of four expanding folds issues forecasts on 15 dates for each stock, giving 120 forecasts.
- In each fold the final five dates lack a fifth later close inside the same fold. The 40 resulting forecasts remain issued and unscored. These exclusions also occur in a complete panel.
- The control offers the remaining 40 signal dates per stock. This isolates the data fault from the fold rule. The original tile chart always represents the original 60 signal dates. One outlined tile marks the selected day.

## Source checks and download

The [input file](quality-panel.json) records ordered raw OHLCV observations and separate index closes from the original synthetic pilot. The reader checks SHA-256 after normalizing Git line endings. It checks the [forecast release](forecast-replay.json) and [development aggregates](research-development.json) the same way. The loader compares equity closes, session dates, benchmark coverage, fold counts and exclusions before enabling any test. A failed source check hides the workspace results and download.

Expand **Data sources, checks and audit download** to inspect the signal, next-session decision cutoff, scheduled endpoint, release identifiers, training cutoff, model version and counts. The JSON export contains only the selected synthetic diagnostic and public provenance. It omits prices, probabilities, realized labels and credentials. Its file identifiers refer to the unchanged sources. The case and stock identify the temporary test. This is a diagnostic record, unsuitable as trading input.

The separate **NSE research** card summarizes the [dated project decision](market-review.md). It does not inspect private files or make a live assessment. A clean fictional panel cannot establish historical data availability, corporate action coverage, adjustment units or permission to use real data.

## Reproduction

From the repository root in the development environment, run the following commands.

```powershell
python examples/check_quality.py
python -m pytest -q tests/test_quality.py
python -m streamlit run streamlit_app.py
```

The offline example independently regenerates the pilot for comparison. Equity keys, shares and benchmark dates must match exactly. Price and index comparisons use absolute tolerance 1e−10 for cross-platform arithmetic. Tests cover all 480 combinations of two stocks, 40 dates and six cases, plus release drift, calendar boundaries, app isolation and audit fields. No token or retained run is needed.
