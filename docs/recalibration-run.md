# Phase 16G.2 · Keep the original logistic scores for development

**The sigmoid adjustment did not demonstrate a reliable improvement.** On 20 fresh weak-signal paths, applying the policy increased average log loss by 0.001507. The 95% interval runs from −0.000199 to +0.003372. A small improvement and a deterioration both remain plausible. The policy won on six paths and lost on fourteen.

The [decision rule](recalibration-protocol.json) was committed in [f46a968](https://github.com/arshdeep189/horizon-five/commit/f46a96815df46fb1435cb0c2533c8f1be929deaa) before the study. We required a mean reduction greater than 0.0001 and a 95% upper bound below zero. Neither condition was met. Label the retained probabilities **raw logistic estimates**.

[Full tables](recalibration-results.md) · [Path summaries, mapping coefficients and diagnostics](recalibration-by-seed.json) · [Design and rehearsal](recalibration.md)

## What the baselines tell us

| Synthetic signal | Historical frequency | Raw logistic | Sigmoid policy | Policy wins vs raw |
|---|---:|---:|---:|---:|
| Null | 0.693081 | 0.695182 | 0.696887 | 8/20 |
| Weak | 0.693081 | 0.695115 | 0.696622 | 6/20 |
| Strong | 0.693114 | 0.691698 | 0.694792 | 4/20 |

The scores are mean log losses. Lower is better. Historical frequency achieved the lowest average loss under the null and weak signals. Under the strong signal the raw model beat frequency on 16 paths, while the policy beat it on seven. The latter comparisons are descriptive. The registered interval applies only to the weak policy-minus-raw difference.

For example, in the weak case the raw model put 978 forecasts in the 20% to below 40% range. The policy put 9,463 there. That second group averaged 38.04% predicted and 46.90% observed. The bins contain different rows because the adjustment changes bin membership. The main comparison therefore pairs each forecast with its own alternative on the same stock and date.

The model learned a new mapping every fold from 195 usable dates. Each stock shared market shocks with other stocks, and five-session targets overlapped. A relationship seen in that window could change in the next one. The experiment measures the combined effect of fitting and applying the policy. It cannot isolate the cause of deterioration.

## What was evaluated

- Each of 20 seeds generated three matched synthetic markets, each with twelve fictional equities and five expanding folds. Only one fixed eleven-feature model was used. The earlier selection experiment and locked evaluation were left alone.
- Of 300 attempts, 209 produced positive slopes. The other 91 returned raw probabilities because their estimated slopes were nonpositive. Every fallback remains in the reported comparison. A fitted mapping is not necessarily an improvement.
- Each method issued 720,000 evaluation forecasts. The final five dates in each fold had no eligible label inside the block. Their 18,000 forecasts were preserved and excluded from scoring. The three methods share the same 702,000 scored outcomes.
- Paired loss differences were averaged across stocks within each date, then across 975 dates per path, then across 20 seeds. The interval uses 5,000 resamples of whole weak-signal seed differences with PCG64 seed 162700. This accounts for dependence within a path. Its precision is limited by the twenty simulated replications.
- This result concerns a specific synthetic generator and calibration recipe. It establishes no NSE edge, real-world probability calibration or trading profitability.

## Verify a saved run

Use Python 3.13 in the existing environment. The following checks run offline. The rehearsal uses only engineering seed 42 in a temporary folder. The tests also compare published tables with their compact records.

```powershell
python examples/run_recalibration.py --rehearse
python -m pytest -q tests/test_calibration_study.py
```

Extract the evidence archive at the repository root only if `runs/recalibration-v1` is absent. Keep this directory outside Git. Use this receipt for the supplied archive.

```powershell
$receipt = "09a93f41613a0107a0b94ed97eb2f38754ca40d0e9d826a1b0097dc3d61fa878"
python examples/run_recalibration.py --report --receipt $receipt
```

Report mode verifies the protocol, checks the manifest against the external receipt and reads the 1,200 Parquet files in the registered order. It regenerates native synthetic closes to check training frequency, timestamps, outcome keys and every boundary exclusion. It verifies the recorded sigmoid transformation or exact fallback, then recomputes the comparison. Only retrospective diagnostic lines are fitted. The original forecasts, weights and archive never change. Use `--tables` or `--records` with the report command for Markdown or JSON output.

Each `<seed>/<case>/<fold>` directory holds four files. The calibration and evaluation blocks each have a forecast file saved before grading and an outcome file with target, maturity and exclusion information. Evaluation forecasts include the mapping status and coefficients. File hashes detect changes relative to the supplied receipt. They do not establish authorship.

## Reproduce from scratch

Use a fresh checkout with no existing `runs/recalibration-v1`. This is a separate way to reproduce the experiment. No provider credentials are needed.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python examples/run_recalibration.py --study
```

The program saves each forecast block before looking up outcomes and refuses to overwrite an existing run. Keep its printed receipt separately. A new run has new timestamps and therefore a different receipt. Preserve any failed attempt for diagnosis. An incomplete grid blocks the aggregate. Reusing the same seeds adds no new evidence.

## Independent verification

The published run used Python 3.13.5, NumPy 2.5.5, pandas 3.1.2, PyArrow 26.0.1 and scikit-learn 1.7.2. A separate calculation joined observations by stock and position within each seed, case and fold. It checked all 300 mapping decisions and computed 180 log losses and 180 Brier scores directly with scikit-learn. Every date had twelve eligible stocks, so the pooled check gives the same weights as the daily calculation. The maximum absolute discrepancy in scores and paired differences was below 2.3 × 10⁻¹⁶. Independent resampling reproduced the primary mean and interval within 2 × 10⁻¹⁷.

One numerical check deserves a note. In strong-signal seed 162013, fold 1, refitting with SciPy's logit calculation changed a probability by up to 1.92 × 10⁻⁸, exceeding the initial 10⁻⁸ verification tolerance. The two log-odds implementations differed at machine precision before optimization. Repeating the independent fit with the registered NumPy log-minus-log1p calculation reproduced the fitted coefficients exactly. Applying the saved coefficients directly agreed within 2.3 × 10⁻¹⁶. The alternate calculation changed no fallback decisions. It did not enter the primary weak-signal comparison. No forecast, rule or seed was replaced.
