# Phase 17B · Replay a five-session forecast

Choose **Prediction replay** to inspect 120 historical forecasts on two fictional equities. This is the [Phase 15 development exercise](inference.md), generated with seed 42. It uses four chronological fits. The [locked simulation](locked-evaluation.md) and the [selection and recalibration studies](dashboard.md) remain separate.

## Run locally

From the repository root, use Python 3.13 in the project environment.

```powershell
python -m pip install -e ".[dev]"
python -m pip check
python -m pytest -q tests/test_dashboard.py tests/test_replay.py
python -m streamlit run streamlit_app.py
```

No credential, market archive or prior model run is required. Stop Streamlit with Ctrl+C.

## Try a match, a miss and an exclusion

| Stock | Signal close | Raw P(up) | What to look for |
| --- | --- | ---: | --- |
| ALPHA | 23 Aug 2023 | 79.6% | The default is the last signal with an endpoint inside its fold. Reveal shows a +2.11% change through 30 August. |
| ALPHA | 12 Jun 2023 | 27.8% | The predicted class is flat or down. The actual change through 19 June is +1.16%. This is a miss. |
| ALPHA | 20 Jun 2023 | 94.3% | The fifth close lands on 27 June, the first day of fold 2. The score is excluded even though the simulator has this price. |
| BETA | 30 Aug 2023 | 75.0% | This is the final signal. The fifth close falls outside the archive. The outcome stays unknown. |

Use the date list or the arrows to advance one exchange session at a time. Stock and date changes hide the outcome. Choosing 20, 40 or 60 sessions changes only the chart. The model always used a 60-session history. Hover to inspect the original closes. When **Reveal outcome** is on, a dashed line connects the signal close to the five subsequent closes.

## How to interpret a forecast

- The signal date is the latest close used for both the inputs and reference price. The simulated decision is at 08:30 IST before the next session. For example, the 23 August signal was available for a modeled decision on 24 August. The retrospective generation timestamp is separate.
- For this fictional evaluation window there are no corporate actions. The five-session price change is `close[t+5] / close[t] − 1`. Any strictly positive change is class 1. Ties and losses are class 0. The displayed call uses an unrounded probability threshold of 0.50. No one could enter at the earlier reference close using this signal.
- The raw logistic probability estimates direction. A 79.6% score implies neither a 79.6% gain nor a verified 79.6% success rate. No live forecast, NSE conclusion, recommendation or profit estimate follows.
- Each fold fits a training-only scaler and L2 logistic regression with C = 1 and eleven features. The last five fitting signals are purged. There are 50, 80, 110 and 140 fitting rows respectively. The calibration window stays unused. The model details panel distinguishes the last fitting signal from its label cutoff and identifies each version and input snapshot.

## Why the table does not change on reveal

Earlier forecasts are reconstructed as of the selected close. Each status answers a separate timing question.

| Status | Meaning |
| --- | --- |
| Match or miss | The fifth close is already available and belongs to the original fold. |
| Pending | The outcome is eligible but has yet to mature by the selected close. |
| Excluded | The fifth close lands on or beyond the next fold boundary. This row stays unscored. |

There are 60 forecast dates for each stock. Five signals per stock per fold cannot be scored. That leaves 80 scored and 40 excluded forecasts. The earlier table omits the current forecast. At the default date, ALPHA has 54 earlier forecasts, of which 35 are scored, four are pending and 15 are excluded. The reveal affects only the selected example. Excluded forecasts stay visible. Pending and excluded results carry no numeric return or actual class. Overlapping five-session changes share observations, so these rows cannot count as independent trials.

## Reproducibility

[The release file](forecast-replay.json) contains the two fictional close series, session dates, model metadata and 120 forecast records. The positional fields are signal date, stock, fold, raw probability and input snapshot ID. The four model versions identify the original Phase 15 numeric bundles. The file includes neither trained weights nor separate outcomes.

The dashboard checks the file digest after normalizing Windows line endings. It reads this public development file on the server and sends only the displayed plot and table to the browser. The forecast schedule includes known calendar dates. Future prices are withheld from the initial chart. Visitors can inspect the complete synthetic study in Git. Hiding an outcome is an educational control, not an unseen test.

Run this separate offline check to regenerate the inputs and refit the development models.

```powershell
python examples/check_replay.py
```

The verifier uses the Phase 15 code from [the recorded checkout](https://github.com/arshdeep189/horizon-five/commit/04b03d7271afe337e7ade0d9629f4e5576fec271), reloads temporary JSON bundles and checks the restored scores against scikit-learn at absolute tolerance 1e−12. Across environments it compares the published dates, fold boundaries, prices (1e−10), probabilities (1e−8) and classes (exact). Version and snapshot IDs can depend on the runtime. The command never overwrites the published file. The dashboard does no fitting and uses no private directory. For a versioned CSV or Parquet development handoff, use the [existing inference workflow](inference.md).
