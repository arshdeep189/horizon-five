# Phase 17C · Explain one synthetic forecast

Select a stock and date in [Prediction replay](replay.md), then open **Explain forecast**. Both views share the selected stock and date. Explanations use the original fitted model and the inputs available at the signal close. No outcome is needed. All 120 issued forecasts can be explained, including the 40 excluded from scoring at fold boundaries.

## Try ALPHA on 23 August 2023

The raw logistic estimate of a positive five-session return is **79.6%**. The model gives **63.2%** if all inputs equal their training means. This second number is the sigmoid of the intercept. It can differ from the historical proportion of positive returns.

An input’s contribution is its standardized value times its fitted weight. Positive contributions raise the score and negative contributions lower it. The bars show log-odds. The sigmoid converts their sum plus the intercept into a probability.

| Input | Standardized value | Weight | Contribution | Estimate with only this input at its mean |
| --- | ---: | ---: | ---: | ---: |
| Centered RSI · 14 | +0.566 | −1.388 | −0.785 | 89.5% |
| Relative volume · 20 | −1.551 | −0.387 | +0.601 | 68.2% |

RSI was above its training average. Its negative coefficient pulled this forecast down. Relative volume was below its training average. Multiplying two negatives gave a positive contribution. This explains how a model can assign a negative weight to volume while volume raises a particular forecast.

The intercept is +0.542, positive terms sum to +1.678 and negative terms sum to −0.858. The resulting score is +1.362. The calculation uses unrounded values. The displayed probability change for each input holds the other ten fixed. These changes in percentage points do **not** add up because the sigmoid is nonlinear.

## Reading the chart

**Features** ranks [all 11 inputs](features.md) by absolute contribution for this forecast. **Groups** sums the signed contributions within returns, trend, risk, volume and market using the existing research groups. Opposing terms can cancel. The chart scales to the largest absolute bar in each view. Compare the numbers across dates.

**Inspect one input** replaces its value with the training mean, which makes its standardized value zero. The fitted weights stay fixed. Real inputs can move together, so this hypothetical combination might never occur. To study whether a feature improves future forecasts, use a separate ablation experiment with refitting and out-of-sample evaluation. Local contributions cannot establish predictive skill or causation.

## Verification

Run from the project root in the development environment.

```powershell
python examples/check_explanations.py
python -m pytest -q tests/test_dashboard.py tests/test_replay.py tests/test_contributions.py
python -m streamlit run streamlit_app.py
```

The [synthetic evidence](forecast-explanations.json) binds the reviewed replay to four JSON model records and 120 input vectors keyed by snapshot ID. The app checks file digests after normalizing Windows newlines, the model version and training snapshot, the fold window and the reconstructed forecast. Absolute probability error must be at most 1e−12 and the class must match. The dashboard never fits a model or contacts a data provider.

The default audit rebuilds 1,320 feature values from the original seed-42 history windows and checks the input order, with absolute and relative tolerances of 1e−10 for cross-platform arithmetic. The optional `--exact` audit also refits all four development models and checks the entire evidence record. It requires the original software versions and matching numerical results. Neither command overwrites the published evidence.

This exercise uses synthetic development data only. The reserved evaluation and private market archive stay separate. The raw probabilities have no established calibration for NSE equities.
