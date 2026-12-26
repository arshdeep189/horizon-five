# A controlled experiment in stock correlation

**Phase 3.3 · Synthetic data only**

Why can two companies in the same industry move together today even when neither tells us anything about tomorrow? The simulator lets us change one source of shared variation at a time. The parameters are teaching assumptions, never estimates from NSE data.

## Repeat the experiment

From the project root, run these commands with the same seed. The program requests one extra session because it takes two closes to calculate the first return.

```sh
python examples/compare_market.py --returns 252
python examples/compare_market.py --returns 10000
python examples/compare_market.py --returns 10000 --sector-share 0
```

The first two runs share their initial history. In the third run, the sector's 25% share of variance moves to independent company risk. The total volatility and market share stay fixed. The means below count each unique stock pair once and exclude self-correlations.

| Daily return correlations | Target | 252 returns | 10,000 returns | Sector off, 10,000 returns |
| --- | ---: | ---: | ---: | ---: |
| Same sector, 3 pairs | 0.610 | 0.617 | 0.613 | 0.364 |
| Different sectors, 12 pairs | 0.360 | 0.372 | 0.363 | 0.362 |
| Benchmark and stock, 6 pairs | 0.600 | 0.595 | 0.601 | 0.601 |

These observations use seed 42. When the sector factor is off, the theoretical same-sector target becomes 0.360. Try another seed to see sampling variation.

## Mathematics for review

For any two stocks, use daily log returns $r_t = \log(C_t/C_{t-1})$. Covariance measures whether deviations from their means tend to have the same sign. Correlation divides that covariance by the two standard deviations, giving a unitless measure in $[-1,1]$. It is undefined when either standard deviation is zero.

In a fixed regime, every stock receives the same market surprise $M$, one industry surprise $S_g$ and a company-specific surprise $E_i$. These sources are mutually independent standard normal draws, refreshed on every session.

$$
r_i = \mu + \sigma\left(\sqrt{m} M + \sqrt{s} S_g + \sqrt{1-m-s} E_i\right).
$$

The values $m=0.36$ and $s=0.25$ are shares of variance. A 0.6 multiplier gives a variance of $0.6^2 = 0.36$ for a unit-variance shock. The three contributions add to one, preserving each stock's target daily volatility of 1.5% under the default regime.

- Same sector stocks share two sources. Their covariance is $(m+s)\sigma^2$ and their correlation is $m+s=0.61$.
- Different sectors share only the market. Their covariance is $m\sigma^2$ and their correlation is $m=0.36$.
- The benchmark carries only the market shock. Its volatility is two thirds of the stock volatility, or 1% by default. Its correlation with a stock is $\sqrt{m}=0.60$.
- The theory above assumes constant parameters and positive volatility. Pooling changing regimes can alter the measured relationships.

For example, the same-sector covariance is $0.61(0.015)^2=0.00013725$ in squared decimal-return units. Correlation of 0.61 does not mean the stocks rise together 61% of the time.

## Data contract and limitations

- Six fictional stocks span auto, banking and technology. Stock bars have a unique date and symbol index. The separate benchmark contains closes only. Dates are synthetic weekdays.
- The market shock is generated independently of panel membership. Adding stocks or changing their order preserves the existing histories. Regime switches act on the shared drift and volatility schedule.
- Gap and intraday shocks share the factor structure. Wick and volume draws remain stock-specific. The generator does not model real liquidity or volume relationships.
- Keep raw shocks and future regime schedules out of features. The default regime has independent shocks across time, so shared same-day movements provide no built-in forecasting edge.
- For later interviews, revisit the factor mixture in the market generator and the test that rebuilds a mixed return from three pure sources. The example script measures the correlations from closes.

**Self-check.** Set the market and sector shares both to zero. Explain why sample correlations around zero are expected even though each stock still has 1.5% target daily volatility.
