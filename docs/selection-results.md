# Horizon Five · Nested selection results

**Synthetic development data only.** [Design](nested-selection.md) · [Interpretation and reproduction](selection-run.md)

Registration `44c03fc976ef12a6e655d2bf79c7d260de65cc56`

Protocol `7eba7e38c84a8f2876a447fe0080e2738b68bc4a3a60a51deb1ce38c5789ad46`

Archive receipt `978e426c2e93307be19461898b4165337400cc37b24e991441dbfa759b6a6699`

## Did model selection improve weak-signal forecasts?

Selected minus fixed logistic log loss averaged **+0.000150**. The 95% paired seed bootstrap interval was **[-0.001060, +0.001610]** (`INCONCLUSIVE`). Negative differences favor selection.

The registered comparison uses 20 paired paths and 5,000 whole-seed resamples. First average stock differences within a date, then average the 975 scored dates within each path. Each seed has equal weight. All other comparisons are descriptive.

## Policy comparisons

Each row compares the selected policy with the named benchmark. Wins count seeds with strictly lower log loss. Ties here are exact. The 0.0001 tie rule applies only to inner selection.

| Signal | Benchmark | Mean Δ | Median Δ | Sample SD | Wins | Ties | Losses |
|---|---|---:|---:|---:|---:|---:|---:|
| null | reference | -0.000374 | -0.000497 | 0.002047 | 14 | 0 | 6 |
| null | frequency | +0.001529 | +0.001749 | 0.001535 | 5 | 0 | 15 |
| weak | reference | +0.000150 | -0.000512 | 0.003139 | 13 | 0 | 7 |
| weak | frequency | +0.001737 | +0.001174 | 0.003341 | 5 | 0 | 15 |
| strong | reference | -0.000851 | -0.001345 | 0.002716 | 14 | 0 | 6 |
| strong | frequency | -0.002339 | -0.002858 | 0.002840 | 18 | 0 | 2 |

## All eight candidates and both comparison columns

Each signal has 100 decisions. Picks count the five choices on each of 20 paths. The selected column copies the chosen candidate after refitting. The expanding frequency forecast always uses the full eligible training history. All probabilities are raw. Lower log loss and Brier scores are better.

Differences and win counts in these tables use the fixed reference. The reference uses eleven features and logistic regression with C = 1.

### Null signal

| Method | Picks | Log loss | Brier | Mean Δ | Median Δ | SD | Wins | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reference` | 5 | 0.695450 | 0.251145 | +0.000000 | +0.000000 | 0.000000 | 0 | 20 |
| `lr_c_0.0001` | 21 | 0.693969 | 0.250411 | -0.001481 | -0.001452 | 0.001377 | 17 | 0 |
| `lr_c_0.001` | 4 | 0.694712 | 0.250780 | -0.000738 | -0.000837 | 0.000911 | 16 | 0 |
| `volume_only` | 46 | 0.693560 | 0.250206 | -0.001890 | -0.001877 | 0.001739 | 17 | 0 |
| `without_volume` | 2 | 0.695435 | 0.251138 | -0.000015 | +0.000008 | 0.000082 | 9 | 0 |
| `recent_500` | 10 | 0.700486 | 0.253569 | +0.005036 | +0.004341 | 0.005412 | 2 | 0 |
| `forest_2` | 5 | 0.694589 | 0.250717 | -0.000861 | -0.001493 | 0.001611 | 15 | 0 |
| `boost_1` | 7 | 0.695102 | 0.250971 | -0.000348 | -0.000774 | 0.001802 | 13 | 0 |
| `frequency` | — | 0.693547 | 0.250200 | -0.001903 | -0.001962 | 0.001741 | 17 | 0 |
| `selected` | — | 0.695076 | 0.250948 | -0.000374 | -0.000497 | 0.002047 | 14 | 0 |

### Weak signal

| Method | Picks | Log loss | Brier | Mean Δ | Median Δ | SD | Wins | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reference` | 5 | 0.695108 | 0.250974 | +0.000000 | +0.000000 | 0.000000 | 0 | 20 |
| `lr_c_0.0001` | 18 | 0.693795 | 0.250323 | -0.001313 | -0.001375 | 0.001251 | 17 | 0 |
| `lr_c_0.001` | 3 | 0.694407 | 0.250628 | -0.000701 | -0.000644 | 0.000841 | 16 | 0 |
| `volume_only` | 46 | 0.693311 | 0.250082 | -0.001796 | -0.001724 | 0.001579 | 17 | 0 |
| `without_volume` | 3 | 0.695306 | 0.251074 | +0.000199 | +0.000170 | 0.000259 | 4 | 0 |
| `recent_500` | 14 | 0.699942 | 0.253301 | +0.004834 | +0.004406 | 0.005260 | 2 | 0 |
| `forest_2` | 7 | 0.694379 | 0.250613 | -0.000728 | -0.001233 | 0.001591 | 15 | 0 |
| `boost_1` | 4 | 0.694800 | 0.250820 | -0.000308 | -0.000823 | 0.001810 | 14 | 0 |
| `frequency` | — | 0.693520 | 0.250186 | -0.001587 | -0.001640 | 0.001612 | 16 | 0 |
| `selected` | — | 0.695257 | 0.251029 | +0.000150 | -0.000512 | 0.003139 | 13 | 0 |

### Strong signal

| Method | Picks | Log loss | Brier | Mean Δ | Median Δ | SD | Wins | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `reference` | 3 | 0.691924 | 0.249366 | +0.000000 | +0.000000 | 0.000000 | 0 | 20 |
| `lr_c_0.0001` | 0 | 0.692074 | 0.249464 | +0.000151 | +0.000091 | 0.001079 | 9 | 0 |
| `lr_c_0.001` | 2 | 0.691419 | 0.249128 | -0.000505 | -0.000507 | 0.000614 | 17 | 0 |
| `volume_only` | 27 | 0.690432 | 0.248627 | -0.001492 | -0.001381 | 0.001069 | 19 | 0 |
| `without_volume` | 0 | 0.694878 | 0.250862 | +0.002954 | +0.002972 | 0.000843 | 0 | 0 |
| `recent_500` | 9 | 0.696074 | 0.251360 | +0.004150 | +0.003789 | 0.004384 | 2 | 0 |
| `forest_2` | 3 | 0.690587 | 0.248720 | -0.001337 | -0.001278 | 0.001242 | 17 | 0 |
| `boost_1` | 56 | 0.689597 | 0.248224 | -0.002327 | -0.002411 | 0.001292 | 18 | 0 |
| `frequency` | — | 0.693411 | 0.250132 | +0.001487 | +0.001399 | 0.001490 | 4 | 0 |
| `selected` | — | 0.691073 | 0.248933 | -0.000851 | -0.001345 | 0.002716 | 14 | 0 |

## All paired paths

Each value is the selected policy's log loss minus the named benchmark. The [full records](selection-by-seed.json) include every fold choice, loss, Brier score and paired difference. The three cases share shocks within a seed.

| Seed | Null vs ref | Weak vs ref | Strong vs ref | Null vs freq | Weak vs freq | Strong vs freq |
|---:|---:|---:|---:|---:|---:|---:|
| 161001 | +0.000248 | -0.001229 | -0.000080 | +0.002221 | +0.000008 | -0.002109 |
| 161002 | -0.001388 | +0.010734 | +0.008124 | +0.003510 | +0.014553 | +0.007897 |
| 161003 | -0.000082 | -0.000019 | -0.001034 | +0.003723 | +0.002848 | -0.002936 |
| 161004 | -0.000295 | -0.000350 | -0.002267 | +0.002976 | +0.002657 | -0.002060 |
| 161005 | -0.000299 | -0.000389 | +0.000094 | -0.000356 | -0.000587 | -0.002338 |
| 161006 | -0.002114 | -0.001855 | -0.001714 | +0.000242 | -0.000182 | -0.003013 |
| 161007 | +0.002315 | +0.002966 | -0.001286 | +0.003055 | +0.002893 | -0.005361 |
| 161008 | +0.002820 | +0.002691 | +0.002491 | +0.002394 | +0.002321 | -0.000599 |
| 161009 | -0.001141 | +0.000293 | +0.000053 | +0.000377 | +0.001832 | -0.001128 |
| 161010 | +0.003095 | +0.002698 | +0.000948 | +0.004018 | +0.003867 | +0.000734 |
| 161011 | -0.003583 | -0.003402 | -0.001961 | -0.000049 | -0.000504 | -0.002987 |
| 161012 | -0.001744 | -0.002987 | -0.001620 | -0.000387 | -0.001165 | -0.002557 |
| 161013 | -0.000696 | -0.000635 | -0.003351 | +0.001785 | +0.001571 | -0.005065 |
| 161014 | +0.002468 | +0.001235 | -0.000481 | +0.002812 | +0.001449 | -0.002357 |
| 161015 | -0.001157 | -0.001138 | -0.002657 | +0.000340 | +0.000413 | -0.004157 |
| 161016 | -0.000239 | -0.001013 | -0.003881 | +0.001712 | +0.000900 | -0.003866 |
| 161017 | -0.001773 | -0.001419 | -0.001403 | +0.000272 | +0.000189 | -0.002928 |
| 161018 | +0.001977 | +0.001845 | +0.000469 | -0.000179 | -0.000708 | -0.005034 |
| 161019 | -0.001668 | -0.001808 | -0.004289 | +0.002348 | +0.002314 | -0.004121 |
| 161020 | -0.004233 | -0.003228 | -0.003180 | -0.000241 | +0.000069 | -0.002789 |
