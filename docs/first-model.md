# Can one feature recover a known relationship?

**Phase 3.6 · Synthetic data only**

The [planted signal](planted-signal.md) gives us a known answer. If the model can recover it and fails when the relationship changes, we have a useful demonstration of both learning and model failure.

## Reproduce

Run from the repository root after installing the development dependencies.

```sh
python examples/first_model.py
python examples/first_model.py --seed 42 --runs 10
```

The first command uses seed 42. The second fits separate models for seeds 42 through 51, then reports column means and a win count. No model is selected from these ten runs. The examples use scikit-learn 1.7.2 and the fixed specification below. The reference runs used Python 3.13.5, NumPy 2.5.5, pandas 3.1.2 and SciPy 1.18.1. Small numerical differences are possible across environments.

## Inputs and timing

The daily provider interface accepts a tuple of symbols and inclusive local start and end dates. It returns OHLCV rows indexed by session date and symbol. The synthetic implementation starts at a fixed origin so the same seed, effect and date reproduce the same bar even when requests overlap. It marks source, synthetic status and seed in frame metadata. The experiment configuration holds the effect separately.

The lab accepts only explicitly synthetic inputs. It checks them against the six configured stocks and a separately constructed weekday schedule before computing outcomes. This flag helps prevent accidental mixing of data. Trusted provenance for future private snapshots requires separate verification. No exchange schedule or real stock history is used here.

For each stock at $t$, count the sessions with volume above 100,000 from $t-4$ through $t$. That count $k$ is the only model input. The outcome is 1 when $C_{t+5}>C_t$ and 0 otherwise. A tie is class 0. The outcome date, simulator settings, scenario, stock identity and future prices are excluded from the fit inputs.

| One-based sessions | Role | Dates | Stock rows |
| --- | --- | ---: | ---: |
| 1–4 | Feature warm-up | 4 | 24 |
| 5–2,995 | Fit both forecasts | 2,991 | 17,946 |
| 2,996–3,000 | Purged forecast dates | 5 | 30 |
| 3,001–4,000 | Test forecasts | 1,000 | 6,000 |
| 4,001–4,005 | Supply final outcomes only | 5 | 30 |

The last training outcome matures at session 3,000. The signal at 2,996 would need session 3,001, which belongs to the test block. We exclude it and the next four signals for all six stocks. Their known trading history remains available to later features. A separate scoring check rejects any test date on or before the last fitted label endpoint.

## Two forecasts

**Historical frequency** gives every stock-date the same training-only probability. With $u$ positive outcomes in $n$ observations, use $(u+1)/(n+2)$. The two extra counts keep the forecast away from exact zero and one.

**Logistic regression** estimates a probability from the count.

$$
p(k)=\frac{1}{1+\exp[-(b+wk)]}
$$

The intercept $b$ sets the starting log odds. A positive $w$ makes the forecast rise with the count. A negative $w$ makes it fall. Each extra high-volume day multiplies the odds by $e^w$. The model learns both parameters from past outcomes by minimizing regularized log loss. We fix L2 regularization with $C=1$, the deterministic LBFGS solver and a maximum of 1,000 iterations. The count is already bounded between zero and five. No scaling, tuning or post-fit calibration is performed.

We freeze the six possible probabilities before scoring. The theoretical probabilities from the simulator never enter the fit. The simulator uses a normal distribution, so a logistic curve is only an approximation. For seed 42 the planted fit estimates 81.13% at $k=5$. The simulator gives 81.45% there. Agreement at one point cannot establish calibration.

## Reading the results

Log loss is the negative natural logarithm of the probability assigned to the outcome that actually occurred. A forecast of 80% up costs about 0.223 if the stock rises and 1.609 otherwise. A confident mistake carries a larger penalty.

Each test date has six stocks. This makes the mean across all observations equal to the mean of the six-stock loss averaged over dates. The reported difference is model loss minus baseline loss. Negative values favor logistic regression. A win means the model had lower mean test loss for that seed.

| Train → test | Mean slope | Baseline | Logistic | Difference | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Null → null | +0.01369 | 0.69352 | 0.69348 | −0.00004 | 6/10 |
| Planted → planted | +0.59541 | 0.69333 | 0.64687 | −0.04646 | 10/10 |
| Reversed → reversed | −0.56928 | 0.69358 | 0.64814 | −0.04544 | 10/10 |
| Planted → reversed | +0.59541 | 0.69346 | 0.84429 | +0.15083 | 0/10 |

![Ten synthetic runs compared with a training-only frequency forecast](figures/Horizon-Five-First-Model.png)

In the first three rows the model learns from the same type of market in which it is tested. In the last row we reuse the planted model and its training baseline on the matched reversed test panel. The two simulations share seed, dates, volume and random price shocks. Only the volume effect changes sign. The model assigns the same probabilities to different outcomes. No reversed test labels are used to refit it. This is a transfer stress test across two simulations, without joining their price series.

The null has no designed forecasting signal. Its six wins came with a negligible average difference. Adjacent outcomes share four returns and stocks share market shocks. The counts are descriptive and cannot establish significance. The ten seeds repeat the simulation, not ten independent historical market regimes.

## Scope and interview review

- **Why can the reversed model succeed while the planted model fails on reversed data?** One learned a negative slope. The other retained a positive slope after the direction of the association changed.
- **Why purge five dates?** A signal's outcome must be available before the first test date. Discarding five individual rows would leave other stocks from the same dates in training.
- **What remains untested?** Real data permissions, point-in-time coverage, trading costs, market calibration, walk-forward performance and uncertainty. Those require the later research pipeline. These raw synthetic forecasts stay outside P4.
