# Phase 16F.2 · What did model selection buy us?

**Synthetic development study.** We used twenty new seeds to test a question motivated by [Phase 16E](paired-results.md). The [selection rules](nested-selection.md) were committed in [44c03fc](https://github.com/arshdeep189/horizon-five/commit/44c03fc976ef12a6e655d2bf79c7d260de65cc56) before these paths ran. The earlier locked result remains unchanged.

**The weak-signal comparison was inconclusive.** The policy that chose among eight models had a mean log loss of 0.695257, compared with 0.695108 for fixed logistic regression. The unrounded paired difference averaged +0.000150. Its 95% bootstrap interval [−0.001060, +0.001610] allows both improvement and deterioration. This experiment gives us no clear reason to replace the reference with the selector.

| Signal | Frequency loss | Fixed logistic loss | Selected loss | Selection wins vs logistic | Selection wins vs frequency |
|---|---:|---:|---:|---:|---:|
| Null | 0.693547 | 0.695450 | 0.695076 | 14/20 | 5/20 |
| Weak | 0.693520 | 0.695108 | 0.695257 | 13/20 | 5/20 |
| Strong | 0.693411 | 0.691924 | 0.691073 | 14/20 | 18/20 |

Why did the weak selector win 13 times yet have slightly higher mean loss? Its 13 improvements averaged 0.001498, while its seven setbacks averaged 0.003209. Each path receives the same weight. Counting wins discards the size of the differences.

Historical frequency is a useful second check. Both the fixed model and the selector lost to it on average under the weak signal. The fixed relative-volume-only logistic model averaged 0.693311, the lowest weak-case loss among the eight. It beat frequency on 16 of 20 paths. This is an exploratory observation made after comparing the candidates. Promoting that recipe now and reporting performance on the same paths would reuse the evaluation evidence. A new claim needs a new protocol and fresh paths.

[Full tables](selection-results.md) · [All 60 path records](selection-by-seed.json) · [Registered protocol](selection-protocol.json)

## How to read the comparison

Each fold asks which of eight recipes to use. First, the selector uses two earlier validation periods. It chooses the first recipe within 0.0001 of the lowest unrounded inner log loss. The program saves that choice, refits each candidate using eligible training history and copies the chosen probability into the selected column. It scores the whole decision rule on later dates. It never uses the outer winner to change a choice.

In the first fold, the final training signal is 1294. Its endpoint is 1299. Positions 1300–1499 are reserved for calibration. Their labels cannot enter this fold's selection or fitting. Trailing features at 1500 can use earlier observed bars. Forecasts cover 1500–1699, and targets are available through signal 1694. Each subsequent fold moves forward by 200 sessions.

| Quantity | Calculation | Total |
|---|---|---:|
| Decisions | 20 seeds × 3 scenarios × 5 folds | 300 |
| Inner fits | 300 × 2 earlier windows × 8 candidates | 4,800 |
| Outer refits | 300 × 8 candidates | 2,400 |
| Outer forecasts per column | 300 × 200 dates × 12 securities | 720,000 |
| Excluded per column | 300 × 5 boundary dates × 12 securities | 18,000 |
| Scored per column | 300 × 195 dates × 12 securities | 702,000 |

The same stock outcomes serve all ten columns. Dates share five-session returns, and stocks share market shocks. The twenty paired simulated paths are the units of uncertainty. Only the weak selected-minus-reference contrast has a registered interval. It resamples those twenty differences 5,000 times. The three scenarios within one seed share shocks.

The signals were deliberately injected into opening prices. The models saw ordinary features, including relative volume where the recipe allowed it. The exact five-day count used in the generator was excluded. All probabilities are raw. These results say nothing about NSE predictability, trading costs or investable returns.

## Verify the software

From the repository root with the Python 3.13 environment active, use the engineering seed to check the complete sequence of writes and the replay.

```powershell
python examples/run_selection.py --rehearse
python -m pytest -q tests/test_nested.py
```

The rehearsal checks one weak fold on seed 42 in a temporary directory. Expect 2,400 forecasts, 2,340 scored rows and 60 boundary exclusions. It computes no study interval. CI uses the same rehearsal.

## Audit the published archive

Extract the evidence ZIP at the project root with no existing `runs/selection-v1` folder. Use the receipt below for this exact archive. The receipt checks the manifest, which contains the expected digest of each evidence file. It cannot prove authorship.

```powershell
$receipt = "978e426c2e93307be19461898b4165337400cc37b24e991441dbfa759b6a6699"
python examples/run_selection.py --report --receipt $receipt
```

The report verifies the registered settings and all 1,500 evidence files. It regenerates synthetic closes in memory to check frequency, validation losses, choices and outer targets. It also checks keys, deadlines, eligibility, prediction ranges, selected probabilities and planned exclusions. It performs zero fits and writes no files. Add `--tables` for the Markdown tables or `--records` for the JSON path summaries.

## Reproduce by fitting from scratch

This is an alternative to installing the archive. Use a fresh checkout without `runs/selection-v1`. Set one numerical thread per worker. The optional worker count, from 1 through 8, controls how many independent paths run at once. The report always uses the original ascending seed order.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python examples/run_selection.py --study --workers 2
```

Save the printed manifest receipt separately. Timestamps change with each execution, so use that receipt to audit your own run. Compare scores, choices and counts with the published results. Floating-point behavior and Parquet encoding can vary between environments. Repeating these seeds reproduces the same experiment.

## Evidence and failure handling

Under the ignored `runs/selection-v1` folder, the manifest records protocol and registration identifiers, environment versions, times and hashes. Each `<seed>/<case>/<fold>` directory contains five files.

| File | What it records |
|---|---|
| `inner-1.parquet` and `inner-2.parquet` | Each earlier validation forecast grid, saved before grading |
| `choice.json` | Training boundaries, validation losses, combined scores and the selected name, saved before refitting |
| `outer.parquet` | All forecasts and their timing, including the unscored tail, saved before outcomes |
| `outcomes.parquet` | Observed targets, availability times and reasons for exclusions |

A failed worker records its seed and error. An incomplete run cannot produce a valid study report. Keep the original directory for diagnosis. Document any correction, preserve the full seed list and avoid extending the search after reading results. Never commit the local archive or mix it with private data.

## Verification of this run

The run used Python 3.13.5, NumPy 2.5.5, pandas 3.1.2, PyArrow 26.0.1, scikit-learn 1.7.2 and XGBoost 3.0.5. It ran eight seed workers, with one numerical thread per worker.

A separate calculation recomputed the inner scores from five-position close comparisons, applied the registered tie rule and matched all 300 choices. It joined the outer predictions and targets by position and symbol within each seed, case and fold. The complete grid has exactly twelve stocks on each scored date, so the pooled mean here equals the equal-date mean. Direct scikit-learn calculations agreed on all 600 path-level log losses and 600 Brier scores to within 7 × 10⁻¹⁶. A separate resampling calculation reproduced the primary mean and interval at the published precision.
