# Horizon Five · Paired signal recovery

**Synthetic development study.** These simulations cannot establish an NSE edge.

Registration `68856b1d5f01a886cbf53c1f089f77ee1633490d`

Protocol `84a9e624c8eefbcda3cda16bfac03b985b7ab68e8d339d56eaa79c7bf1d36edb`

Run receipt `ecf3ab2c6088b118ccd3f10291669afadf2f938c8dbd2bf6b46a3a78f9d0b8db`

python 3.13.5 · numpy 2.5.5 · pandas 3.1.2 · sklearn 1.7.2 · pyarrow 26.0.1

## Primary comparison

Mean paired change **-0.003612**. 95% paired seed bootstrap interval **[-0.004063, -0.003157]**.

D is the eleven-feature logistic log loss minus historical-frequency loss. Change is D(strong) minus D(null) within the same seed. Lower is better. Only the change has a registered interval. D(strong) answers whether logistic beat frequency under the planted signal.

Each path weights stocks equally within dates and dates equally within the path. All 20 seeds get equal weight. The 5,000 bootstrap draws resample whole pairs. The interval describes variation across these simulations under this generator.

| Loss contrast | Mean | Median | Sample SD | Negative | Ties | Positive |
|---|---:|---:|---:|---:|---:|---:|
| change | -0.003612 | -0.003609 | 0.001039 | 20 | 0 | 0 |
| null | +0.002057 | +0.001410 | 0.002528 | 2 | 0 | 18 |
| weak | +0.001715 | +0.001225 | 0.002522 | 3 | 0 | 17 |
| strong | -0.001555 | -0.001575 | 0.002103 | 18 | 0 | 2 |
| null_count | +0.000032 | -0.000006 | 0.000145 | 11 | 0 | 9 |
| weak_count | -0.003628 | -0.003570 | 0.000915 | 20 | 0 | 0 |
| strong_count | -0.048005 | -0.047877 | 0.004076 | 20 | 0 | 0 |

The count rows use the separate one-feature diagnostic against frequency. Its predictor was chosen with knowledge of the artificial rule. All additional comparisons are descriptive.

## Seed records

| Seed | Null freq. | Null logistic | D(null) | Strong freq. | Strong logistic | D(strong) | Change |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 160001 | 0.693582 | 0.694885 | +0.001303 | 0.693828 | 0.691478 | -0.002350 | -0.003653 |
| 160002 | 0.692264 | 0.692722 | +0.000459 | 0.693081 | 0.689978 | -0.003104 | -0.003562 |
| 160003 | 0.692928 | 0.699863 | +0.006936 | 0.692968 | 0.696003 | +0.003034 | -0.003901 |
| 160004 | 0.693242 | 0.693937 | +0.000695 | 0.693279 | 0.691569 | -0.001710 | -0.002405 |
| 160005 | 0.692185 | 0.700558 | +0.008373 | 0.692892 | 0.695575 | +0.002683 | -0.005690 |
| 160006 | 0.692531 | 0.694046 | +0.001516 | 0.693125 | 0.692853 | -0.000272 | -0.001788 |
| 160007 | 0.693819 | 0.695706 | +0.001887 | 0.693542 | 0.693405 | -0.000138 | -0.002024 |
| 160008 | 0.691906 | 0.695816 | +0.003909 | 0.691745 | 0.690306 | -0.001439 | -0.005349 |
| 160009 | 0.694885 | 0.698219 | +0.003333 | 0.694645 | 0.694413 | -0.000232 | -0.003566 |
| 160010 | 0.691842 | 0.690091 | -0.001751 | 0.692522 | 0.688323 | -0.004199 | -0.002448 |
| 160011 | 0.692145 | 0.695602 | +0.003457 | 0.691778 | 0.690773 | -0.001005 | -0.004462 |
| 160012 | 0.692506 | 0.691186 | -0.001320 | 0.692657 | 0.688206 | -0.004451 | -0.003131 |
| 160013 | 0.693995 | 0.696691 | +0.002696 | 0.693804 | 0.693167 | -0.000637 | -0.003333 |
| 160014 | 0.693206 | 0.696758 | +0.003552 | 0.693165 | 0.692903 | -0.000263 | -0.003814 |
| 160015 | 0.693900 | 0.694755 | +0.000855 | 0.693584 | 0.689463 | -0.004121 | -0.004976 |
| 160016 | 0.693050 | 0.693449 | +0.000399 | 0.692928 | 0.690135 | -0.002793 | -0.003192 |
| 160017 | 0.691764 | 0.691939 | +0.000175 | 0.692254 | 0.689591 | -0.002663 | -0.002838 |
| 160018 | 0.690730 | 0.694606 | +0.003876 | 0.690862 | 0.690434 | -0.000428 | -0.004304 |
| 160019 | 0.693059 | 0.693114 | +0.000055 | 0.693359 | 0.689680 | -0.003679 | -0.003733 |
| 160020 | 0.693135 | 0.693860 | +0.000726 | 0.693486 | 0.690141 | -0.003345 | -0.004071 |

## Performance by case

Mean of the 20 individual path metrics. Each constant case includes five folds. The switch cases cover only fold 1. AP is average precision. All probabilities are raw and the classification threshold is 0.50.

| Case | Method | Log loss | Brier | Accuracy | ROC AUC | AP |
|---|---|---:|---:|---:|---:|---:|
| null | frequency | 0.692834 | 0.249843 | 51.22% | 0.4925 | 0.4976 |
| null | momentum | 0.693024 | 0.249938 | 50.69% | 0.4943 | 0.4974 |
| null | half | 0.693147 | 0.250000 | 50.15% | 0.5000 | 0.5015 |
| null | logistic | 0.694890 | 0.250859 | 50.66% | 0.5011 | 0.5009 |
| null | count_logistic | 0.692866 | 0.249859 | 51.23% | 0.4970 | 0.4998 |
| weak | frequency | 0.692881 | 0.249867 | 51.18% | 0.4946 | 0.4990 |
| weak | momentum | 0.693077 | 0.249965 | 50.56% | 0.4958 | 0.4991 |
| weak | half | 0.693147 | 0.250000 | 50.12% | 0.5000 | 0.5012 |
| weak | logistic | 0.694595 | 0.250711 | 50.92% | 0.5065 | 0.5049 |
| weak | count_logistic | 0.689252 | 0.248059 | 53.51% | 0.5458 | 0.5362 |
| strong | frequency | 0.692975 | 0.249914 | 50.66% | 0.4921 | 0.4967 |
| strong | momentum | 0.693126 | 0.249989 | 50.38% | 0.4953 | 0.4985 |
| strong | half | 0.693147 | 0.250000 | 50.09% | 0.5000 | 0.5009 |
| strong | logistic | 0.691420 | 0.249105 | 53.40% | 0.5412 | 0.5314 |
| strong | count_logistic | 0.644970 | 0.226867 | 62.96% | 0.6667 | 0.6458 |
| disappearance | frequency | 0.693298 | 0.250075 | 49.84% | 0.5000 | 0.5047 |
| disappearance | momentum | 0.693138 | 0.249995 | 50.92% | 0.5082 | 0.5091 |
| disappearance | half | 0.693147 | 0.250000 | 50.47% | 0.5000 | 0.5047 |
| disappearance | logistic | 0.696388 | 0.251569 | 50.78% | 0.5156 | 0.5191 |
| disappearance | count_logistic | 0.743758 | 0.272306 | 50.09% | 0.5030 | 0.5075 |
| reversal | frequency | 0.693340 | 0.250096 | 50.02% | 0.5000 | 0.5080 |
| reversal | momentum | 0.693417 | 0.250135 | 50.71% | 0.5083 | 0.5125 |
| reversal | half | 0.693147 | 0.250000 | 50.80% | 0.5000 | 0.5080 |
| reversal | logistic | 0.702448 | 0.254566 | 48.35% | 0.4813 | 0.4980 |
| reversal | count_logistic | 0.841427 | 0.317246 | 37.42% | 0.3379 | 0.4307 |

## What happens when the rule changes?

Mean log loss over the same first 195 scored dates in each seed. A positive change means higher loss than under the unchanged strong rule. The models and scalers stay fixed. Only gaps from position 1501 onward change.

| Method | Strong fold 1 | Disappearance Δ | Reversal Δ |
|---|---:|---:|---:|
| frequency | 0.693268 | +0.000031 | +0.000072 |
| momentum | 0.693077 | +0.000061 | +0.000340 |
| half | 0.693147 | +0.000000 | +0.000000 |
| logistic | 0.690590 | +0.005799 | +0.011858 |
| count_logistic | 0.644398 | +0.099359 | +0.197028 |

## Does the count model recover the known rule?

The input is the number of the last five sessions with volume above 100,000. Forecast and outcome rates average each seed's within-count rate equally. Theory comes from the simulator, outside the training matrix.

| Case | Count | Observations | Theory | Mean forecast | Observed up |
|---|---:|---:|---:|---:|---:|
| null | 0 | 7306 | 50.00% | 50.17% | 49.27% |
| null | 1 | 36867 | 50.00% | 50.26% | 49.66% |
| null | 2 | 73057 | 50.00% | 50.37% | 50.17% |
| null | 3 | 72946 | 50.00% | 50.48% | 50.24% |
| null | 4 | 36401 | 50.00% | 50.61% | 50.54% |
| null | 5 | 7423 | 50.00% | 50.74% | 50.29% |
| weak | 0 | 7306 | 41.15% | 41.20% | 40.04% |
| weak | 1 | 36867 | 44.66% | 44.84% | 44.34% |
| weak | 2 | 73057 | 48.22% | 48.56% | 48.37% |
| weak | 3 | 72946 | 51.78% | 52.30% | 51.98% |
| weak | 4 | 36401 | 55.34% | 56.02% | 55.86% |
| weak | 5 | 7423 | 58.85% | 59.68% | 59.42% |
| strong | 0 | 7306 | 18.55% | 18.89% | 17.96% |
| strong | 1 | 36867 | 29.58% | 29.54% | 29.24% |
| strong | 2 | 73057 | 42.90% | 43.05% | 43.07% |
| strong | 3 | 72946 | 57.10% | 57.69% | 57.30% |
| strong | 4 | 36401 | 70.42% | 71.10% | 70.76% |
| strong | 5 | 7423 | 81.45% | 81.60% | 81.90% |

## Scope

The 340 case and fold combinations include 816,000 decisions and 795,600 mature outcomes per method. The five methods share those outcomes. Twenty seeds limit precision. Prior development decisions, the designed volume mechanism, common shocks and overlapping horizons limit generalization. The earlier locked result stands separately. There is no execution or trading-profit test here.
