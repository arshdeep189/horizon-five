# Research protocol

Draft 0.1 · Written before model fitting

## Forecast

One row represents a security and a completed NSE cash session t. Use finalized observations through t, available by 08:30 Asia/Kolkata before the next regular open. Skip late or incomplete inputs. For special sessions, require a verified schedule and a cutoff strictly before opening.

Count five exchange sessions after t. Compare closing prices on a consistent split and bonus basis. Exclude cash dividend income. For comparable closes the forward price return is C(t+5) / C(t) − 1.

- Class 1 means a strictly positive return.
- Class 0 includes ties and losses.
- A missing endpoint leaves the outcome unknown. Preserve the forecast and report why it cannot be scored. Never shift the endpoint forward.

A close of ₹100 followed by an opening price of ₹103 and a fifth close of ₹102 gives class 1. A next-open buyer loses about 0.97% before costs. P4 will evaluate executable returns separately.

## Sample

Pilot TCS, ICICIBANK and RELIANCE with the Nifty 50 price index as context. Verify coverage, corporate actions, volume units, dated identifiers and the exchange calendar before expanding to a fixed panel of 12 stocks. Present-day selection introduces survivorship bias. The results apply to this panel. Historical data revisions can also limit point-in-time claims.

### Phase 6C decision before real-data fitting

The [candidate list and eligibility policy](readiness.md) are frozen independently of outcomes. For each signal date t, use the 60 scheduled sessions through t inclusive. Require a validated bar on each date, a continuous verified identity, reviewed corporate actions, comparable units and a median daily raw close times shares traded of at least ₹100,000,000. Finalized data and identity evidence must be available by the existing cutoff. Retain each rejection reason. Re-evaluate on the next date without backfilling skipped forecasts.

The January sample cannot meet the lookback. No real equity has been admitted. The 2023 calendar supports the controlled exercise only. Keep 2024–2025 sealed.

## Evaluation design

Proposed dates depend on an outcome-blind coverage check. Record any revisions and reasons before inspecting outcomes.

| Stage | Fit | Calibrate | Evaluate |
| --- | --- | --- | --- |
| Development 1 | 2015–2018 | 2019 | 2020 |
| Development 2 | 2015–2019 | 2020 | 2021 |
| Development 3 | 2015–2020 | 2021 | 2022 |
| Development 4 | 2015–2021 | 2022 | 2023 |
| Frozen final evaluation | 2015–2022 | 2023 | 2024–2025 |

Reserve 2014 for warm-up and 2026 for a separate study. Group all stocks by feature date. At every boundary B, exclude earlier examples whose label ends on or after B or was unavailable at fitting time. For B = 801, session 795 ends at 800 and is eligible. Session 796 ends at 801 and must be purged. Historical inputs remain available for later feature windows.

Fit transformations on training data alone. Compare raw probabilities with sigmoid calibration fitted on the separate calibration period. Keep outcomes out of the feature builder. Test that changing future bars leaves earlier forecasts unchanged.

## Model choice and evidence

Compare pooled logistic regression, random forest and XGBoost against smoothed historical frequency and five-session momentum. Start with seed 42. Commit the search budget, feature list and tie rule before running comparisons.

Rank candidates by development log loss, averaging across the same eligible stocks within each date and then equally across dates. Lower is better. Report Brier score, reliability curves, ranking and classification metrics. Use 0.50 only as a reporting threshold.

Lock the recipe before opening the final period. Score only outcomes that mature within that period. Report the mean paired daily loss difference against historical frequency, with a 95% block-bootstrap interval resampling contiguous dates together. A negative difference favors the candidate. An interval spanning zero is inconclusive. Report momentum separately and disclose missing outcomes.
