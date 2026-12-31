# Horizon Five · Does sigmoid calibration help?

**Synthetic development study** · [Protocol](recalibration.md) · [Interpretation and replay](recalibration-run.md) · [All path records](recalibration-by-seed.json)

Registration `f46a96815df46fb1435cb0c2533c8f1be929deaa`

Protocol `88919210959c595e21092dc4061d7f7fe8e7d47e38688e33d745de90de5f5369`

Archive receipt `09a93f41613a0107a0b94ed97eb2f38754ca40d0e9d826a1b0097dc3d61fa878`

## Primary comparison

Weak-signal mean policy minus raw log loss **+0.001507**. 95% interval **[-0.000199, +0.003372]**. Result `INCONCLUSIVE`. Development preference `RAW`.

Lower loss is better. Each policy forecast uses the fitted sigmoid or the unchanged base probability when a fallback applies. We average paired differences across stocks, dates and then seeds. The 5,000 bootstrap draws resample whole seed differences. Only this comparison has a registered interval.

## Forecast quality

Each cell averages twenty path scores. Each path has 11,700 scored outcomes on 975 dates. The following results are descriptive.

| Signal | Method | Log loss | Brier |
|---|---|---:|---:|
| null | raw | 0.695182 | 0.251008 |
| null | policy | 0.696887 | 0.251844 |
| null | frequency | 0.693081 | 0.249967 |
| weak | raw | 0.695115 | 0.250972 |
| weak | policy | 0.696622 | 0.251708 |
| weak | frequency | 0.693081 | 0.249967 |
| strong | raw | 0.691698 | 0.249245 |
| strong | policy | 0.694792 | 0.250780 |
| strong | frequency | 0.693114 | 0.249983 |

### Log loss differences across seeds

A win means a strictly lower score for the first method. All differences use the unrounded scores.

| Signal | Difference | Mean | Median | Sample SD | Wins | Ties | Losses |
|---|---|---:|---:|---:|---:|---:|---:|
| null | policy − raw | +0.001705 | +0.001500 | 0.004239 | 8 | 0 | 12 |
| null | raw − frequency | +0.002102 | +0.001914 | 0.002187 | 2 | 0 | 18 |
| null | policy − frequency | +0.003807 | +0.003751 | 0.004304 | 3 | 0 | 17 |
| weak | policy − raw | +0.001507 | +0.001260 | 0.004189 | 6 | 0 | 14 |
| weak | raw − frequency | +0.002034 | +0.001738 | 0.002471 | 4 | 0 | 16 |
| weak | policy − frequency | +0.003541 | +0.002735 | 0.004268 | 2 | 0 | 18 |
| strong | policy − raw | +0.003094 | +0.002425 | 0.004145 | 4 | 0 | 16 |
| strong | raw − frequency | -0.001417 | -0.001841 | 0.002301 | 16 | 0 | 4 |
| strong | policy − frequency | +0.001677 | +0.000621 | 0.004072 | 7 | 0 | 13 |

### Brier differences across seeds

A win means a strictly lower score for the first method. All differences use the unrounded scores.

| Signal | Difference | Mean | Median | Sample SD | Wins | Ties | Losses |
|---|---|---:|---:|---:|---:|---:|---:|
| null | policy − raw | +0.000836 | +0.000737 | 0.002091 | 8 | 0 | 12 |
| null | raw − frequency | +0.001041 | +0.000948 | 0.001080 | 2 | 0 | 18 |
| null | policy − frequency | +0.001877 | +0.001851 | 0.002123 | 3 | 0 | 17 |
| weak | policy − raw | +0.000736 | +0.000630 | 0.002062 | 6 | 0 | 14 |
| weak | raw − frequency | +0.001005 | +0.000864 | 0.001219 | 4 | 0 | 16 |
| weak | policy − frequency | +0.001741 | +0.001332 | 0.002103 | 2 | 0 | 18 |
| strong | policy − raw | +0.001535 | +0.001208 | 0.002035 | 4 | 0 | 16 |
| strong | raw − frequency | -0.000738 | -0.000946 | 0.001129 | 16 | 0 | 4 |
| strong | policy − frequency | +0.000796 | +0.000294 | 0.002009 | 7 | 0 | 13 |

## What the calibrator learned

There were 100 attempts per signal. Medians use successful fits only. Fallback columns show why the original probability was retained.

| Signal | Fitted | Single class | Constant | Slope ≤ 0 | Failed to converge | Median intercept | Median slope |
|---|---:|---:|---:|---:|---:|---:|---:|
| null | 54 | 0 | 0 | 46 | 0 | -0.05965 | +0.61933 |
| weak | 58 | 0 | 0 | 42 | 0 | -0.01808 | +0.63438 |
| strong | 97 | 0 | 0 | 3 | 0 | -0.01016 | +0.79805 |

## Calibration on later outcomes

Each diagnostic regresses observed outcomes on the log odds of the saved forecasts with an unpenalized logistic model. Ideal values are intercept 0 and slope 1. These are medians of available path diagnostics. They never alter forecasts.

| Signal | Method | Available | Median intercept | Median slope |
|---|---|---:|---:|---:|
| null | raw | 20/20 | -0.04916 | -0.14001 |
| null | policy | 20/20 | -0.06766 | -0.28782 |
| weak | raw | 20/20 | -0.04045 | +0.03789 |
| weak | policy | 20/20 | -0.04564 | -0.18582 |
| strong | raw | 20/20 | -0.02678 | +0.69097 |
| strong | policy | 20/20 | -0.02234 | +0.32830 |

## Reliability by forecast range

Within each method and case, pool rows in each forecast range across the twenty simulations. Ranges include the lower edge. The last range also includes 100%. A dash indicates an empty range.

| Signal | Method | Range | Rows | Mean forecast | Observed positive |
|---|---|---|---:|---:|---:|
| null | raw | 0%–20% | 0 | — | — |
| null | raw | 20%–40% | 668 | 38.82% | 46.56% |
| null | raw | 40%–60% | 232,356 | 49.75% | 48.70% |
| null | raw | 60%–80% | 976 | 61.88% | 45.39% |
| null | raw | 80%–100% | 0 | — | — |
| null | policy | 0%–20% | 0 | — | — |
| null | policy | 20%–40% | 7,763 | 38.26% | 47.89% |
| null | policy | 40%–60% | 224,926 | 49.16% | 48.70% |
| null | policy | 60%–80% | 1,311 | 61.57% | 50.27% |
| null | policy | 80%–100% | 0 | — | — |
| weak | raw | 0%–20% | 0 | — | — |
| weak | raw | 20%–40% | 978 | 38.67% | 49.39% |
| weak | raw | 40%–60% | 231,690 | 49.73% | 48.66% |
| weak | raw | 60%–80% | 1,332 | 61.91% | 43.47% |
| weak | raw | 80%–100% | 0 | — | — |
| weak | policy | 0%–20% | 0 | — | — |
| weak | policy | 20%–40% | 9,463 | 38.04% | 46.90% |
| weak | policy | 40%–60% | 222,705 | 49.38% | 48.71% |
| weak | policy | 60%–80% | 1,832 | 61.69% | 48.36% |
| weak | policy | 80%–100% | 0 | — | — |
| strong | raw | 0%–20% | 0 | — | — |
| strong | raw | 20%–40% | 2,781 | 38.54% | 43.98% |
| strong | raw | 40%–60% | 223,484 | 49.44% | 48.66% |
| strong | raw | 60%–80% | 7,719 | 63.18% | 52.91% |
| strong | raw | 80%–100% | 16 | 82.56% | 62.50% |
| strong | policy | 0%–20% | 0 | — | — |
| strong | policy | 20%–40% | 13,737 | 37.76% | 43.48% |
| strong | policy | 40%–60% | 214,109 | 49.18% | 48.97% |
| strong | policy | 60%–80% | 6,142 | 63.12% | 52.80% |
| strong | policy | 80%–100% | 12 | 82.82% | 66.67% |

## All paired paths

Policy minus raw log loss in each matched scenario. Negative values favor the sigmoid policy.

| Seed | Null | Weak | Strong |
|---:|---:|---:|---:|
| 162001 | +0.003092 | +0.003405 | +0.012525 |
| 162002 | -0.001662 | -0.002555 | +0.000639 |
| 162003 | -0.001177 | -0.002124 | -0.001238 |
| 162004 | +0.001863 | +0.002143 | +0.001531 |
| 162005 | -0.000196 | +0.000003 | +0.002449 |
| 162006 | +0.012125 | +0.011067 | +0.011064 |
| 162007 | -0.003529 | -0.004414 | -0.003790 |
| 162008 | +0.001923 | +0.001360 | +0.003139 |
| 162009 | -0.004279 | -0.004779 | -0.001367 |
| 162010 | +0.000499 | +0.000591 | +0.000393 |
| 162011 | +0.001136 | +0.002245 | +0.005731 |
| 162012 | +0.008296 | +0.008905 | +0.002059 |
| 162013 | +0.008734 | +0.008072 | +0.008708 |
| 162014 | -0.000277 | +0.000296 | +0.004831 |
| 162015 | +0.003614 | +0.003038 | +0.003470 |
| 162016 | +0.002290 | +0.001969 | +0.001910 |
| 162017 | +0.003000 | +0.003232 | +0.006057 |
| 162018 | +0.003169 | +0.001161 | +0.002400 |
| 162019 | -0.004059 | -0.003151 | +0.002529 |
| 162020 | -0.000466 | -0.000321 | -0.001161 |
