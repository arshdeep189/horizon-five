# Replay a five-session forecast

Phase 15 checks whether a saved pipeline can reproduce the development experiment using only information available at the signal time. The two securities are fictional. This is a retrospective simulation using the [Phase 14 choice](synthetic-lock.json). The completed [locked synthetic evaluation](research.md) has its own results. This export contains development forecasts only. Real data, live trading and P4 final research remain outside this workflow.

## Run it offline

From an installed checkout, run either command.

```powershell
python examples/check_inference.py
python examples/check_inference.py --save
```

The first command uses temporary directories. The second keeps four model files under `models/` and one JSON audit, one CSV and one Parquet file under `exports/`. Both directories are ignored by Git. Copy the command printed after `VERIFY |` to replay that exact run in another process.

```powershell
python examples/check_inference.py --verify <RUN_ID>
```

Replace the placeholder with the 64 hexadecimal characters printed by the save command. Verification reads the existing records, regenerates the development inputs and calls the restored models. It neither fits a model nor builds outcomes. The saved timestamp stays unchanged. A fresh `--save` produces a different run ID because generation time is part of the audit.

The expected result is four models, 120 forecasts and zero abstentions. The smoke test checks the fitted scikit-learn pipeline against the restored numeric state with absolute tolerance 1e-12 and identical classes. The read-only replay requires exactly matching saved decisions in the same environment. To run the new tests alone, use `python -m pytest -q tests/test_inference.py tests/test_handoff.py`.

## One signal, three clocks

Here is the first synthetic ALPHA example. Dates are from the 2023 pilot calendar. Times below are IST except for the actual runtime.

| Event | Value |
| --- | --- |
| Last training signal | 8 May |
| Its label endpoint and receipt | 15 May at 15:45 |
| Finalized stock and benchmark observations | 6 June at 15:45 |
| Modeled decision time, `as_of_at` | 7 June at 08:30 |
| Earliest simulated regular entry, `earliest_entry_at` | 7 June at 09:15 |
| Target endpoint | 13 June close |
| Actual `generated_at` | UTC wall clock when the replay batch was assembled |
| Raw estimated probability of a positive return | About 0.834961 |
| Reported class at the fixed 0.50 threshold | 1 |

The 6 June close supplies the reference price. The forecast cannot be executed at that close. A gap before the next open could change the sign of an executable return. The opening time is an assumption for this June–August fixture based on [NSE normal market hours](https://www.nseindia.com/market-data/market-timings). Any broader execution study needs dated trading schedules, including special sessions. The release time and the empty corporate-action books are synthetic assumptions.

The forecast concerns direction only. Its raw score does not establish calibration or describe the size of a gain. The replay took place after the historical dates, so it cannot serve as evidence of a live signal.

## One frozen recipe, four different fits

The [original walk-forward design](walk-forward.md) uses the same training start and four expanding histories. Each model learns a training-only StandardScaler and an L2 logistic regression with C = 1. The calibration block stays unused. A later model has seen additional labels, so it must never score an earlier window.

| Fold | Training rows after purge | Last fitting signal | Last label session | Eligible signals, inclusive |
| --- | ---: | --- | --- | --- |
| 1 | 50 | 8 May | 15 May | 6–26 June |
| 2 | 80 | 29 May | 5 June | 27 June–18 July |
| 3 | 110 | 19 June | 26 June | 19 July–8 August |
| 4 | 140 | 11 July | 18 July | 9–30 August |

Training labels are constructed using bars through the last fitting session only. A signal whose fifth session reaches the next block is purged. The last five scheduled signals of each evaluation fold still receive predictions. That gives 4 × 15 × 2 = 120 forecasts, of which the [development evaluation](uncertainty.md) could score 80 within the fold boundaries. Forecasting never requires a future outcome.

For each ordered input, compute `z = (x − training_mean) / training_scale`. Then compute `score = intercept + sum(weight × z)` and `p = 1 / (1 + exp(−score))`. The implementation uses an equivalent stable expression for extreme scores. Refitting the scaler on the latest window would change the inputs to the saved weights.

## Local model contract

The bundle is canonical JSON containing the means, scales, coefficients, intercept and binary class order. The manifest records the ordered features, protocol digest, model settings, horizon and basis, fitting dates, unused calibration interval, latest label receipt, training snapshot ID, dependency versions, source commit when available and a fingerprint of the implementation. The training ID covers the exact fitting features and mature outcomes. A forecast snapshot separately covers the consumed stock and index windows, receipt times, stable identity and action evidence.

The model version is the SHA-256 of the bundle bytes. The loader checks the expected ID and rebuilds the expected schema and configuration. A changed file, incompatible version, invalid parameter or unexpected feature order stops inference. An archived source tree may lack Git metadata. In a working tree the commit identifies the checkout base and the implementation fingerprint describes the code used locally.

Use only trusted local directories and IDs. A digest detects a change relative to a known ID. An attacker who can replace both a record and its trusted ID can defeat that check. There is no upload facility or executable model deserialization. Keep the original environment and model files for reproducibility. Do not edit an old manifest to bypass compatibility checks.

## Score a single day in Python

After a successful save, supply your own trusted run ID.

```python
from datetime import date
from pathlib import Path

from horizon_five.handoff import read_for_p4
from horizon_five.inference import predict_day
from horizon_five.persistence import load_bundle
from horizon_five.pilot import development_pilot

run_id = input("Saved development run ID ").strip()
ledger = read_for_p4(Path("exports"), run_id, purpose="synthetic_development")
first_fold = load_bundle(Path("models"), ledger.versions[0])
snapshot = development_pilot().history(date(2023, 6, 6))
for decision in predict_day(first_fold, snapshot):
    print(decision.symbol, decision.reason, decision.probability_up)
```

The point-in-time request carries a 60-session stock window, the separate market series, receipts, identities and books. Feature construction is shared with training. A wrong mode, unknown security or wrong fold raises an error. A missing bar, duplicate stock observation, invalid price, unknown basis, missing market history or late receipt prevents a forecast for the affected inputs. The audit retains a reason with no probability. An invalid common market window suppresses both symbols. One invalid equity can leave the other eligible.

## P4 development handoff

Use `read_for_p4` with the explicit purpose shown above. It verifies the run against its trusted ID and checks both local files against the canonical audit. It reads both projections back and verifies values and types. Use `ledger.rows()` for validated forecasts and `ledger.decisions` for all scheduled decisions, including abstentions. Editing a projection, mixing modes, supplying an untrusted ID or choosing a final-research or trading purpose fails the check.

| Fields | Meaning |
| --- | --- |
| `schema_version`, `prediction_id`, `security_id`, `symbol`, `exchange`, `prediction_date` | Contract version, stable decision digest, fictional instrument and completed signal day |
| `as_of_at`, `generated_at`, `earliest_entry_at`, `horizon_sessions`, `target_end_session`, `availability_basis` | Decision, actual replay and modeled entry clocks, five-session endpoint and simulated availability |
| `probability_up`, `predicted_class`, `threshold`, `target_definition`, `prediction_kind` | Raw probability, reporting convention, split and bonus adjusted price-return definition excluding cash, and synthetic development status |
| `model_version`, `run_id`, `fold_id`, `training_cutoff`, `calibration_cutoff`, `latest_label_available_at` | Bundle digest, run digest, fold, last training outcome date, null calibration date and most recent label receipt |
| `snapshot_id`, `feature_version`, `source`, `is_synthetic` | Input evidence, feature schema, fixture and mandatory synthetic flag |

CSV uses ISO dates and explicit offsets. Parquet uses date32, UTC timestamps with microsecond resolution, float64 probabilities, integer classes and a Boolean synthetic flag. Both represent the same instants. The CSV is a readable example. Preserve the original files for the strict round trip, including their encoding and column order. A spreadsheet resave may change them.

The JSON file is published last. If a write is interrupted, incomplete files without a verified audit are unusable. Keep realized returns and labels in a separate evaluation table. A later P4 study will need its own untouched evidence and execution assumptions.
