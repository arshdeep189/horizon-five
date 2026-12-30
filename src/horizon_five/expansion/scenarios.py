"""Matched synthetic inputs. No scores, fitted parameters or hidden columns."""

import numpy as np
import pandas as pd

from horizon_five.data.controls import (
    HORIZON,
    REFERENCE_VOLUME,
    generate_control_market,
    high_volume_counts,
)
from horizon_five.data.market import SyntheticMarket
from horizon_five.expansion.clock import FIRST, SYMBOLS, UNIVERSE, grid
from horizon_five.expansion.panel import Panel
from horizon_five.expansion.protocol import (
    CLOCK,
    COUNT,
    ENGINEERING_SEED,
    SCENARIOS,
    SWITCH,
    Scenario,
)

_PRICES = ["open", "high", "low", "close"]


def _switched(strong: SyntheticMarket, case: Scenario) -> SyntheticMarket:
    """Replace later gap contributions while retaining the price level at the switch."""
    bars = strong.bars.copy(deep=True)
    volume = bars.volume.unstack("symbol").to_numpy()
    # Gap 1501 is driven by volume 1496, even though that volume predates the switch.
    origins = volume[SWITCH - HORIZON : -HORIZON]
    signs = np.where(origins > REFERENCE_VOLUME, 1, -1)
    correction = (case.subsequent - case.initial) * signs.cumsum(axis=0)
    first = SWITCH * len(SYMBOLS)
    keys = bars.index[first:]
    with np.errstate(over="raise", under="raise", invalid="raise"):
        factor = np.exp(correction).reshape(-1, 1)
        bars.loc[keys, _PRICES] = bars.loc[keys, _PRICES].to_numpy() * factor
    return SyntheticMarket(bars, strong.benchmark.copy(), strong.sectors.copy())


def engineering_markets() -> dict[str, SyntheticMarket]:
    """Rehearse the planned cases with one fixed development seed only."""
    paths = {}
    for case in SCENARIOS:
        if case.initial == case.subsequent:
            paths[case.name] = generate_control_market(
                CLOCK.size, seed=ENGINEERING_SEED, effect=case.initial, universe=UNIVERSE
            )
        else:
            paths[case.name] = _switched(paths[case.fit_source], case)
    return paths


def count_feature(panel: Panel) -> pd.DataFrame:
    """Return the standalone positive-control predictor for complete synthetic paths."""
    size = panel.clock.size
    keys = grid(FIRST, size)
    if (
        not panel.bars.index.identical(grid(0, size))
        or not panel.eligibility.index.identical(keys)
        or panel.eligibility.isna().any()
        or not panel.eligibility.eq("READY").all()
    ):
        raise ValueError("Count diagnostic requires a complete eligible synthetic grid")
    trailing = high_volume_counts(panel.bars.volume)
    counts = trailing.loc[FIRST:, list(SYMBOLS)].to_numpy().reshape(-1)
    return pd.DataFrame({COUNT: counts}, index=keys)
