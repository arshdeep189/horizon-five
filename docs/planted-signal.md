# Can a 50% up rate hide a useful signal?

**Phase 3.4 · Synthetic data only**

The overall frequency of a positive five-session return can stay near 50% even when an observable feature changes the odds considerably. This experiment gives us a known answer before we train a model.

## Repeat the experiment

Run from the project root with the development environment active.

```sh
python examples/compare_signals.py --runs 10
python examples/compare_signals.py --effect 0
```

Each seed generates three versions of the [Phase 3.3 market](synthetic-market.md) with the same six stocks, sector assignments, volume, benchmark and random shocks. We hold the regime constant with zero log drift. Only the rule linking observed volume to later opening gaps changes.

| Scenario | Volume above 100,000 | Volume at or below 100,000 |
| --- | ---: | ---: |
| Null | 0 | 0 |
| Planted | +0.006 | −0.006 |
| Reversed | −0.006 | +0.006 |

The entries are **additions to the opening log return five sessions later**. For example, a high volume today multiplies the baseline opening price ratio five sessions later by $e^{0.006}$ in the planted market. Price levels carry the change forward. Intraday price ratios stay unchanged. The extra gap variation can change total volatility and correlations.

The threshold comes from the scale of the synthetic volume generator. We chose a deliberately strong effect for teaching. Neither parameter was estimated from trading data.

## What the forecaster knows

At the forecast cutoff after session 5, volumes for sessions 1–5 are final. Count how many exceed 100,000 for this stock. Call the count $k$. Each known volume affects exactly one opening gap inside the forecast window.

| Volume observed at close | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Opening gap affected | 6 | 7 | 8 | 9 | 10 |

For example, four high days and one low day add $4(0.006)-0.006=0.018$ to the five-session log return. The baseline market noise still matters. A loss is possible.

The outcome is 1 if the close at session 10 exceeds the close at session 5 and 0 otherwise. We score only complete windows. At the start, four dates lack a five-day volume history. At the end, five dates lack the future close. For each new seed those windows restart.

## Maths for review

Each high day contributes $+\delta$ and each other day contributes $-\delta$. The total shift is $\delta k-\delta(5-k)=\delta(2k-5)$. The underlying daily log-return shocks are independent across time with standard deviation 0.015. Over five sessions their variances add, giving a noise standard deviation of $0.015\sqrt{5}$, about 0.03354.

The normal cumulative distribution function $\Phi$ gives the probability of a positive return for the specified rule.

$$
P(C_{t+5}>C_t\mid k)=\Phi\left(\frac{\delta(2k-5)}{0.015\sqrt{5}}\right).
$$

For $k=4$ this gives 70.42% in the planted market, 50% in the null and 29.58% under reversal. The null has 50% theoretical probability in every group. Finite samples fluctuate around those values.

## Observed frequencies

The first command pools seeds 42–51. Each run has 10,009 sessions and 10,000 eligible dates. We pool the counts of wins and observations within each group before dividing. The overall rate weights each group by its size.

| High days | Stock-dates per scenario | Null | Planted | Planted theory | Reversed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 18,683 | 49.21% | 17.94% | 18.55% | 81.13% |
| 1 | 93,646 | 49.40% | 29.11% | 29.58% | 69.92% |
| 2 | 187,403 | 49.82% | 42.66% | 42.90% | 56.92% |
| 3 | 187,874 | 50.13% | 57.20% | 57.10% | 42.99% |
| 4 | 93,807 | 50.03% | 70.56% | 70.42% | 29.56% |
| 5 | 18,587 | 50.31% | 81.43% | 81.45% | 19.15% |
| **All** | **600,000** | **49.88%** | **49.89%** | — | **49.89%** |

The second command uses a single seed and disables the effect. All three observed columns must match exactly in each group. A shared value like 45.65% for zero high days is consistent with identical inputs. The theoretical value remains 50%.

## Limits and interview notes

- **Why use paired markets?** Replaying the same random draws isolates what changed when the rule changed. Reversal also checks that we got the direction right.
- **What can go into a future model?** The trailing count is available by the cutoff. Keep the effect, seed, scenario, theoretical probabilities, future closes and realized outcomes outside the inputs. Record the experiment settings separately for reproduction.
- **What would make us investigate leakage?** Repeated strong predictive performance on fresh null runs or earlier features that change when a future row changes. Missing the planted signal also warrants checking the feature, label alignment and training procedure.
- **How strong is the evidence?** The rates describe a simulator. Adjacent labels share four daily returns and stocks share market shocks. Treating all rows as independent would exaggerate precision. No model has been fitted here and no inference about NSE stocks follows.
- **Can we trade this return?** A forecast made after the close can include an opening gap that happens before a next-open entry. P4 must measure executable returns separately.
