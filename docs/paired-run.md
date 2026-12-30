# Phase 16E.2 · Reproduce the paired development experiment

**Only simulated data.** The [design](paired-controls.md) was committed at `68856b1d5f01a886cbf53c1f089f77ee1633490d` before the first study seed ran. The [results](paired-results.md) report all 20 seeds including losses. This extension leaves the [previous locked result](phase-16c-audit.md) intact.

## Reading the result

The original logistic model changed from losing to historical frequency by 0.002057 mean log loss in the null case to beating it by 0.001555 in the strong case. The paired change was −0.003612. All 20 markets moved in the favorable direction relative to their own null cases. Only 18 beat frequency outright under the strong rule. The bootstrap interval applies to the paired change alone.

| Simulation | Original model wins against frequency | Count model wins against frequency |
|---|---:|---:|
| Null | 2/20 | 11/20 |
| Weak | 3/20 | 20/20 |
| Strong | 18/20 | 20/20 |

Wins alone can be deceptive. In the null simulation, the count model won 11 times yet had slightly higher mean loss than frequency. For weak signals, the count model used the exact input that drives the planted effect and the original model had only an indirect view. This is evidence that the choice of predictor matters for this particular generator.

For a concrete check, consider four high-volume days in the strong simulation. Theory gives 70.42% up. The count model averaged 71.10%, and the observed rate averaged 70.76%. These are equal-weight averages of the within-seed rates. The same model's accuracy was 37.42% in the reversal case. The first-fold log loss rose by 0.197028 compared with the same dates under the unchanged rule. A model that closely learns a relationship can be especially vulnerable when its sign changes.

## Run locally

Use the existing Python 3.13 environment from the repository root. No provider credentials are used. The engineering rehearsal runs in a temporary directory, uses seed 42 and never computes the study interval.

```powershell
python examples/run_paired.py --rehearse
python -m pytest -q tests/test_paired_run.py
```

Choose one way to obtain the local archive. Both use `runs/paired-v1`, an ignored directory. A new study refuses to overwrite this directory.

### Recompute from scratch

Start with an unused output location. For repeatable timings, use a single numerical thread. Each of the 20 progress messages covers one seed. After the receipt is printed, the program verifies the saved files and computes the tables.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python examples/run_paired.py --study
python examples/run_paired.py --report
```

Compare the estimates and counts with the [published table](paired-results.md). Timestamps, platform details, numerical libraries and Parquet encoding can change the receipt of a new execution. Small floating-point variation is possible. Save the printed receipt separately for subsequent checks on the same archive. Repeating a simulation on the same seeds provides a reproduction of the original evidence.

### Inspect an existing archive

If using the original evidence ZIP, extract its `runs` directory into a checkout that has no `runs/paired-v1`. For the supplied archive only, verify against this independently recorded receipt.

```powershell
python examples/run_paired.py --report --receipt ecf3ab2c6088b118ccd3f10291669afadf2f938c8dbd2bf6b46a3a78f9d0b8db
```

Report mode checks the protocol and manifest, verifies the Parquet bytes, reconciles each key and scoring mask and recomputes statistics. It never fits a model, regenerates bars or overwrites a file. The external receipt detects a changed manifest even if someone rewrites the adjacent receipt. Keep an independent copy. A checksum does not attest to authorship.

## What the files contain

| Path under `runs/paired-v1` | Contents |
|---|---|
| `manifest.json` and `receipt.txt` | Protocol identity, registration revision, runtime versions, timestamps, status for every seed and hashes of the 680 Parquet grids |
| `<seed>/<case>-<fold>-forecasts.parquet` | All 2,400 requested rows with five probabilities, count, forecast timestamps, training cutoff, training input digest and model status |
| `<seed>/<case>-<fold>-outcomes.parquet` | Separate outcomes and maturity information, including the 60 excluded rows |
| `paired.csv` | 20 paired records, component losses and switch effects |
| `methods.csv` | 500 seed, case and method summaries including Brier, confusion counts, accuracy, balanced accuracy, precision, recall, F1, AP and ROC AUC |
| `slices.csv` | Reliability bins for all models, count diagnostics for constant cases, and confidence, stock and sector summaries for the primary model |
| `report.md` | Human-readable results for this execution |

When loading CSVs in pandas, use `keep_default_na=False, na_values=[""]` to preserve the literal scenario name `null`. The tables and Markdown are derived views. The manifest authenticates the inputs to these views through the saved receipt. Report mode always recomputes from those inputs and ignores edits to derived tables.

The archive stores one row per security and signal position with all five methods together. Forecast bytes must be written and read back before grading starts. The final five signal dates in each fold have probabilities and no scored outcomes. The 3,978,000 method scores reuse 795,600 scored stock and scenario decisions. The 20 seeds are the replication units.

The training digest covers the ordered raw feature rows, volume counts and training labels, encoded as little-endian float64. Only the eleven original columns enter the primary scaler. Only the count enters the diagnostic scaler. Disappearance and reversal reuse the strong first-fold estimators and rates. The forecast for position 1500 must agree across all three cases.

The reliability bins are [0, 0.2), [0.2, 0.4), [0.4, 0.6), [0.6, 0.8) and [0.8, 1]. Confidence is max(p, 1 − p), with cutoffs at 0.60 and 0.70. Each slice contribution is its sum of loss differences divided by the entire path's scored row count. The full grid is balanced, so these contributions sum to the equal-date difference within each slicing scheme.

## Failure policy and checks

Missing keys, incomplete fits, invalid probabilities, convergence warnings during fitting or a failed integrity check prevent a primary result. Preserve the directory and diagnose the affected seed. An interrupted archive with no manifest cannot be scored. Document any correction separately and retain the previous attempt. Never substitute seeds. CI exercises only temporary engineering data.

For the published run, an independent read joined the forecast and outcome tables by seed, case, fold, position and symbol. All 500 model losses agreed with scikit-learn's log loss to within 3.4 × 10⁻¹⁶. A separate paired resampling calculation reproduced the reported interval. The same run was verified after replacing a deprecated pandas index argument with an explicit uniqueness check. No estimates were selected or tuned from these results.
