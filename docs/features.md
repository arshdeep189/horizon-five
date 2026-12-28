# Eleven signal-time inputs

Run `python examples/check_features.py` for an offline demonstration or `python -m pytest -q tests/test_features.py` for the numeric and timing checks. Only fictional data on the 2023 pilot clock is accepted. No model is fitted.

## Timing and interface

`build_features` produces one date at a time. Supply the candidate symbols fixed before scoring, raw synthetic OHLCV, the synthetic MARKET price-index close series, dated identities and per-stock action books. Supply the latest availability of the complete stock and identity snapshot together and the separate availability of the index. Both must be finalized by 08:30 IST on the next exchange session and cannot predate the signal close. Use genuine as-of snapshots. Timestamps cannot recover earlier versions of revised data.

The shared [eligibility screen](readiness.md) returns the same verified 60-session view used to check liquidity. It includes the signal session t. The benchmark needs its own last 21 consecutive sessions. Each new signal uses a new window. An instrument with an unexplained gap stays out until a complete window is available again. No forward filling, padding, rounding of share counts or learned transformations occur here.

- `FeatureBatch.values` contains the ordered float columns below indexed by (date, symbol). Only READY keys enter the matrix.
- `FeatureBatch.audit` records every requested symbol with its first blocking reason or READY. Keep it out of the inputs. If no stocks qualify the matrix has zero rows and 11 columns.
- Pass the saved matrix index to the separate [target builder](targets.md) when scoring. Preserve predictions with unknown outcomes. Fit scalers and other learned steps only inside each training fold.

## Feature definitions

P, H, L and V denote closes, highs, lows and shares in comparable units through t. M is the benchmark close. All returns are natural logs. Values are dimensionless. The minimum below is the mathematical input count. The equity policy always requires 60 observations. Formula examples are independent of each other.

| Ordered name | Formula | Minimum | Interpretation and example |
| --- | --- | ---: | --- |
| log_return_1 | ln(P[t] / P[t−1]) | 2 | Latest move. 100 to 101 gives 0.00995. |
| log_return_5 | ln(P[t] / P[t−5]) | 6 | Recent momentum. 100 to 105 gives 0.04879. |
| log_return_20 | ln(P[t] / P[t−20]) | 21 | Longer trend. 100 to 90 gives −0.10536. |
| lag_return_1 | ln(P[t−1] / P[t−2]) | 3 | Prior move for reversal comparisons. 100 to 102 gives 0.01980. |
| sma_distance_20 | P[t] / mean(P[t−19…t]) − 1 | 20 | Distance from trend. 105 versus 100 gives 0.05. |
| rsi_centered_14 | (RSI14 − 50) / 50 | 15 | Balance of positive and negative moves. RSI 70 gives 0.4. |
| volatility_20 | Sample standard deviation of the last 20 one-session log returns | 21 | Daily dispersion, without annualization. Identical moves give zero. |
| atr_ratio_14 | ATR14 / P[t] | 15 | Intraday range and overnight gaps. ATR 3 at 150 gives 0.02. |
| relative_volume_20 | V[t] / mean(V[t−20…t−1]) | 21 | Current activity versus the preceding 20 days. Two million versus one million gives 2. |
| market_return_5 | ln(M[t] / M[t−5]) | 6 | Short market direction. 1000 to 1050 gives 0.04879. |
| market_return_20 | ln(M[t] / M[t−20]) | 21 | Broader market context. A flat index gives zero. |

QuantLens 1.1.0 supplies SMA, RSI and ATR. RSI uses Wilder means of positive changes and absolute negative changes, assigning 50 to a flat path. True range is max(high, previous close) minus min(low, previous close). ATR is its Wilder mean. Within each 60-session window both indicators seed with 14 changes and update with weight 1/14. This explicit restart can yield different values from a chart with a longer history.

Phase 6B can produce fractional restated volumes. QuantLens validates whole shares, so the volume ratio uses the prior 20 adjusted observations directly. Tests check agreement with QuantLens on whole shares and a hand calculation on fractional shares.

Stock return minus market return can be calculated exactly from two existing columns. Adding it would create exact linear dependence. Normalization alone does not establish stationarity or predictive power.

## Causality exercise

Two fictional stocks share a flat benchmark. On the 60th session both show twice their prior average volume. The example changes only the fifth future close for RISE. Its direction changes from positive to nonpositive. The entire earlier matrix must remain identical. Other tests compare every input with independent calculations, mutate future stock and index observations, isolate neighboring stocks and test late or missing evidence.
