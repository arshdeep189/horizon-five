# Phase 17A · Forecast comparison

**Question.** Does changing the model or adjusting its probabilities reduce forecast error on later observations? The two experiments use fictional stocks. These results cannot establish predictive power on NSE equities.

## Start locally

Run the following commands from a checkout with Python 3.13 in an activated virtual environment. The dashboard runs from the checkout and uses the package, root stylesheet, Streamlit theme and two reviewed JSON files.

```powershell
python -m pip install -e ".[dev]"
python -m pip check
python -m pytest -q tests/test_dashboard.py
python -m streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit and select **Forecast comparison** beside [Prediction replay](replay.md). Stop the server with Ctrl+C. No broker token, source archive, database, fitted model or earlier experiment run is required.

## A two-minute walkthrough

1. Start with **Model selection**, **Weak**, **Log loss**. The selector won 13 comparisons. Hover over or focus the tallest purple bar to inspect seed 161002. Its additional loss was about 0.0107. Loss differences include their magnitude, so one large setback can offset several small wins. The mean was +0.000150. The registered 95% interval includes zero.
2. Compare **Historical frequency** with **Fixed logistic** in the table. Both the selected and fixed logistic models lost to the simpler frequency benchmark on average in this view. Every win count uses the same reference within the table.
3. Change to **Strong**. The direction of the average changes. The view is descriptive because only the weak-signal log loss comparison was registered as primary. The planted effect is part of the simulator.
4. Return to **Weak** and choose **Recalibration**. Across 100 fold decisions, the policy used 58 fitted mappings and 42 raw fallbacks. All cases count. The average log loss difference was +0.001507 with an interval including zero.
5. Choose **Brier score** to compare squared probability errors. A smaller score is better for both metrics. Avoid comparing their numerical scales directly.
6. Expand **Simulation records and CSV export** to inspect full seed IDs, scores, paired differences and study identifiers. The CSV contains 20 aggregate simulation records for the active view. It has no individual predictions and cannot be used as P4 input.

## What a bar represents

The target is a strictly positive five-session price return. Each bar compares two methods on the same simulation. The horizontal order follows loss difference, independent of chronology. The last two digits label each seed within the selected study. Hover, focus or open the table for the full identifier. Teal bars below zero favor the policy. Purple bars above zero favor the reference. The minimum visible height is one pixel. Use the table for tiny differences.

| Study | Policy | Reference | Public inputs |
| --- | --- | --- | --- |
| Model selection | Choose one of eight candidates using earlier validation windows | Logistic regression with eleven predictors and C = 1 | [Records](selection-by-seed.json) · [Report](selection-results.md) · [Design](nested-selection.md) |
| Recalibration | Sigmoid adjustment with a raw fallback | Original logistic scores | [Records](recalibration-by-seed.json) · [Report](recalibration-results.md) · [Design](recalibration.md) |

Each study uses its own 20 seeds. The same suffix across studies does not identify a shared simulation. For one signal and one method there are 20 × 5 × 200 × 12 = 240,000 forecasts. Each fold excludes the final five dates from scoring. This leaves 234,000 scored stock-dates, with overlap and common shocks. The uncertainty calculation resamples all 20 paired simulation differences with replacement 5,000 times using the registered generator settings. It never treats individual rows as independent.

## Boundaries and verification

- `src/horizon_five/dashboard.py` restricts reads to the two named summaries and checks SHA-256 after normalizing Windows line endings. A missing or changed summary stops the display. Pins detect file drift relative to this checkout. They do not authenticate an external archive. Review any new inputs against the protocol and original receipt before changing a pin.
- `streamlit_app.py` renders the reviewed subset and produces a CSV in memory. Filters belong to each Streamlit session. The app has no mutable shared study state, arbitrary file selection or upload path. It never opens private archives or runs the locked evaluation.
- Tests exercise all twelve combinations, check the registered intervals and report identifiers, and verify separate sessions and error handling. Browser checks with two sessions exercise independent filters and export. Hosting capacity still requires a separate load test.
- The [real-data decision](market-review.md) remains in force. The [locked evaluation](locked-evaluation.md) is separate from these development comparisons. Keep synthetic demonstrations, historical results and any future live estimates visibly distinct.
