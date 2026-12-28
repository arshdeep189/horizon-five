# Phase 11 · Evaluating five-session probabilities

## Reproduce the exercise

Run `python examples/check_evaluation.py --save` offline. The command reproduces the [Phase 10](baselines.md) models on the same two fictional stocks, seed 42 and four expanding 2023 folds. It checks the original losses and writes an HTML report and JSON to the ignored `runs/` directory. Open the **generated** HTML file with JavaScript enabled. It embeds the same JSON locally and makes no network requests. Omit `--save` for console output only.

The evaluator verifies the evaluation ledger fingerprint, never reads the reserved calibration ledger and never changes probabilities. The JSON records the source evaluation digest, scoring settings, coverage, per-fold and pooled results, daily paired differences, probability bins and precision–recall coordinates. Filenames hash each output separately. This is an uncalibrated development exercise. The 2024–2025 test is sealed and real-market training remains blocked.

## Read the comparison

1. Start with coverage. Of 120 forecasts, 80 on 40 dates have mature labels within their evaluation window. The other 40 have endpoints outside the window. Their targets remain unknown for this comparison. All models use the same scored stock-dates.
2. Compare the primary loss against historical frequency, then against momentum. For each date, average each model's log loss over the same stocks. Subtract the reference mean from the candidate mean. Average the resulting differences equally across dates. Negative values favour the candidate. Repeat for Brier score. Pool dates directly, so a short fold cannot get as much weight as a long one simply because each is one fold.
3. Check classification and ranking separately. These descriptive metrics and the calibration plots pool scored rows. A date with more stocks contributes more rows to these diagnostics. Switching the window reveals performance within a fold. Pooled ranking also reflects changes in base rates and model fits between folds.

For a positive outcome, log loss is $-\ln(p)$. For a negative outcome it is $-\ln(1-p)$. Clip at $10^{-15}$ and $1-10^{-15}$ for logarithms only. Brier loss is $(p-y)^2$. Both prefer smaller values. A prediction of 0.51 and a prediction of 0.99 both imply class 1, yet a negative outcome costs approximately 0.713 and 4.605 in log loss respectively.

## Classification at the fixed 0.50 threshold

Use class 1 for $p\ge0.5$. This threshold is for reporting only. Rows in the confusion matrix are actual classes, columns are predictions. Positive means the five-session price return exceeded zero.

| Actual outcome | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Flat or down | 21 true negatives | 13 false positives |
| Positive | 14 false negatives | 32 true positives |

The table shows the pooled synthetic logistic run.

| Diagnostic | Calculation | Question |
| --- | --- | --- |
| Accuracy | (TP + TN) / N | How many labels were correct? |
| Balanced accuracy | (TP / (TP + FN) + TN / (TN + FP)) / 2 | How well did we identify both classes with equal importance? |
| Precision | TP / (TP + FP) | How often was a predicted positive correct? |
| Recall | TP / (TP + FN) | How many actual positives did we catch? |
| F1 | 2 TP / (2 TP + FP + FN) | How well did precision and recall hold up together? |

Both rate benchmarks predict class 1 on all 80 scored rows. Both get 46 right and miss every negative, giving 57.5% accuracy and 50% balanced accuracy. Their different probabilities produce different losses.

## Ranking and reliability

- **ROC-AUC** measures how often a randomly selected positive receives a higher score than a negative, with half credit for ties. The historical rate is constant inside a fold, yet its pooled ROC-AUC can exceed 0.5 because the rate changes between folds.
- **Average precision (AP)** adds the precision at each recall increase weighted by that increase. **PR-AUC** uses trapezoids between precision–recall points. The interpolation can produce very different numbers with tied scores or few thresholds. The report labels both and draws the trapezoidal curve. The dashed horizontal reference is the observed positive fraction.
- **Reliability** compares mean predicted probability with observed positive frequency. Use fixed ranges [0%, 20%), [20%, 40%), [40%, 60%), [60%, 80%), [80%, 100%]. Include 1 in the last bin. Empty bins have no estimated rates. Each plotted dot shows the row count. The table also counts distinct dates. Perfect agreement lies on the diagonal.
- **Calibration intercept and slope** jointly describe the association between the observed outcome and the log odds of the forecast using unpenalized logistic regression. Ideal values are 0 and 1. The fitted line is an evaluation diagnostic only. Its coefficients never modify predictions or enter training. Constant forecasts, exact 0 or 1 probabilities, separation, a single outcome class or failure to converge suppress this diagnostic. A later calibration model must learn solely on the reserved block.

## Undefined values and limitations

- With no scored outcomes, retain counts and report `NO_OUTCOMES`. If a model lacks any required predictions, mark it `INCOMPLETE` and withhold that comparison. Do not remove difficult rows to obtain a score.
- With only one class, retain loss, confusion counts, accuracy and observed bin rates. The report conservatively suppresses ranking and two-class diagnostics. Fold 1 contains 20 positives and no negatives, so the `SINGLE_CLASS` notice is expected.
- With both actual classes but no predicted positives, precision is undefined. Recall and F1 are zero. Undefined values display as a dash or JSON null, or are absent for unavailable model sections.
- Dates overlap in their five-session outcomes, and stocks share shocks. A lower mean loss here cannot establish statistical significance or profitability. The stored daily pairs support later dependence-aware analysis. No confidence interval, threshold tuning, trade simulation or model selection occurs in this phase.
