# Horizon Five releases

## 0.1.0 · Synthetic equity research

[Open the dashboard](https://horizon-five.streamlit.app/) · [Reproduction guide](docs/reproduce.md) · [Research limitations](docs/market-review.md)

This first release asks how reliably a model can assign a probability to a positive five-session return. Every public forecast uses a fictional stock. The evidence supports no claim about NSE performance or trading profitability.

### What the experiments found

- On the locked simulation with no planted signal, logistic regression scored 0.925288 log loss against 0.693147 for historical frequency. The difference was +0.232141 across 200 scored forecasts on 100 dates. The paired 95% block-bootstrap interval was [+0.130788, +0.328953]. Lower loss is better.
- Across 20 paired development simulations, the fixed logistic model beat frequency twice with no signal and 18 times with a strong planted signal. The weak-signal comparisons for model selection and recalibration were inconclusive.
- The dashboard replays raw logistic probabilities. Use the calibration view to compare estimates with observed frequencies.

### What you can run

- Inspect a saved forecast, explain its 11 inputs, compare models, review the locked study and test missing or inconsistent bars in a temporary copy.
- Build features on a shared session calendar, purge overlapping labels and evaluate candidates with nested walk-forward validation.
- Save and restore fitted models and export synthetic development forecasts with decision times and training cutoffs.

### Distribution

Use Python 3.13. The wheel installs the research modules and declares a dependency on the pinned QuantLens 1.1.0 wheel. The source checkout includes the Streamlit app, examples, tests, study protocols and published synthetic evidence. The dashboard needs no provider credentials.

The reserved study has already run. Inspect the published aggregate results in **Research → Locked study**. The development replay and the locked study have separate samples and training schedules.

### Upgrading a development checkout

Reinstall the editable package after the version change with `python -m pip install -e ".[dev]"`. Saved development models record the exact Horizon Five version. The loader rejects bundles saved under `0.1.0.dev0` when running `0.1.0`. Keep the original environment and files for historical verification. To exercise the current version without writing a new archive, run `python examples/check_inference.py`.
