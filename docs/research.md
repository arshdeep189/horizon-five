# Phase 17D · Research and evaluation

Open **Research** in the Streamlit dashboard. All numbers are for synthetic five-session price forecasts. Neither study tests a trading strategy or establishes an NSE prediction edge.

## Two studies with different answers

| Study | Issued | Scored | Scored dates | Logistic log loss | Frequency log loss | Logistic minus frequency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Locked simulation | 210 | 200 | 100 | 0.925288 | 0.693147 | +0.232141 |
| Development replay | 120 | 80 | 40 | 0.590568 | 0.659979 | −0.069411 |

The app opens on the [locked study](locked-evaluation.md). The model specification was fixed before the reserved simulation. The logistic model lost to both benchmarks. Frequency was primary. Switching to momentum shows the secondary comparison. The 95% interval against frequency, [+0.130788, +0.328953], lies above zero. It describes uncertainty on one simulated path conditional on the fitted model. The experiment used 5,000 paired stationary bootstrap draws with mean block length 20 dates.

The [development replay](replay.md) uses a different simulated path, a different training schedule and four short expanding folds that informed model development. Its pooled results went the other way. These differences prevent attributing the reversal to a single cause. Keep the studies separate. Only development has interactive stock and fold filters. See the [original research audit](phase-16c-audit.md).

## Three checks to try

1. **Calibration.** On the locked study, look at the 80–100% bin. Among 17 forecasts, the mean probability of a rise was 86.8%. Only 6 rose, or 35.3%. A large separation between the two marks signals a mismatch in this sample. Small bins are noisy.
2. **Confidence.** This view includes both directions. A 15% up probability implies 85% confidence in flat or down. For forecasts with at least 70% confidence, the model got 38 of 101 right despite averaging 80.2% confidence. Each band includes its left edge and excludes the right edge except at 100%. Empty bands keep their place and show dashes.
3. **Development.** With frequency selected and all folds pooled, compare ALPHA (+0.033293) with BETA (−0.172114). The pooled difference masks the disagreement. Return to both stocks and select fold 1. All 20 outcomes were positive, so two-class diagnostics such as ROC-AUC are unavailable. Expand the fold table to inspect training cutoffs and see why the last five signal dates in each fold are excluded.

## How to read the metrics

Log loss penalizes confident mistakes. Brier score is the mean squared probability error. Lower values are better. The comparison subtracts benchmark log loss from logistic log loss for the same observations. It weights stocks equally within each date, then dates equally. The sign refers to loss. A positive difference means the benchmark had lower loss. Values are computed before rounding.

Class, ranking and bin diagnostics count scored rows. The 50% threshold includes a tie in the predicted up class. A zero realized return belongs to flat or down. Each bin counts distinct dates within that bin. Two stocks can occupy different bins on the same date. Overlapping five-session outcomes and common shocks make these rows dependent. The [metric guide](evaluation.md) gives definitions and undefined-value rules. [Development uncertainty](uncertainty.md) explains why the four short folds do not support the locked study’s interval calculation.

## Data sources and verification

The public dashboard reads aggregate JSON with SHA-256 pins after normalizing CRLF. Development also checks the corresponding [forecast release](forecast-replay.json). It uses only the calendar and model metadata from that file for the fold table. The dashboard does no fitting and never opens the original run folder. It has no access path to private provider data through these controls.

- [Development summaries](research-development.json) cover three stock selections and five time selections. The standard audit regenerates seed 42, compares all 120 keys, fold assignments, reporting classes, reasons, endpoints and probabilities, then evaluates the released probabilities with the original benchmark and scoring functions. It allows 1e−8 absolute error for optimizer differences. The tests independently reconstruct labels and training-only benchmark rates from the public close series.
- [Locked summary](research-locked.json) is a six-decimal transcription of the original Phase 16B model card supplied by the project owner. It contains aggregates and identifiers only. The dashboard reconstructs integer rise counts by multiplying each reported rate by its bin size and rounding to the nearest integer. With at most 200 rows the rounding error in the count is at most 0.0001. A digest check detects file changes relative to the code. Only the owner’s read-only receipt check compares the transcription to the original saved aggregates.

Run the standard checks in the installed Python 3.13 environment.

```powershell
python examples/check_research.py
python -m pytest -q tests/test_dashboard.py tests/test_replay.py tests/test_contributions.py tests/test_research.py
python -m streamlit run streamlit_app.py
```

Only in the checkout with the original completed Phase 16B receipt, compare its identity, protocol, paired intervals and all displayed aggregate fields.

```powershell
python examples/check_research.py --verify-locked
```

This separate check reads the existing local receipt and files through the original report reader. It never generates prices, refits or rescores a model, or publishes local files. If it fails, preserve the original folder and investigate the discrepancy. Never repeat the reserved experiment. The dashboard and CI work without this folder.
