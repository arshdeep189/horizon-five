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
    SEEDS,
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
    return paired_markets(ENGINEERING_SEED)


def paired_markets(seed: int) -> dict[str, SyntheticMarket]:
    """Build the matched cases for one planned simulation or the engineering rehearsal."""
    if type(seed) is not int or seed not in (ENGINEERING_SEED, *SEEDS):
        raise ValueError("Unregistered paired seed")
    paths = {}
    for case in SCENARIOS:
        if case.initial == case.subsequent:
            paths[case.name] = generate_control_market(
                CLOCK.size, seed=seed, effect=case.initial, universe=UNIVERSE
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


def check_gaps(base: SyntheticMarket, path: SyntheticMarket, case: Scenario) -> None:
    """Recover the imposed gap from actual opening prices and prior closes."""
    pd.testing.assert_series_equal(path.benchmark, base.benchmark, check_exact=True)
    pd.testing.assert_series_equal(path.bars.volume, base.bars.volume, check_exact=True)
    width = len(SYMBOLS)

    def gaps(market: SyntheticMarket) -> np.ndarray:
        opens = market.bars.open.to_numpy().reshape(-1, width)
        closes = market.bars.close.to_numpy().reshape(-1, width)
        return np.log(opens[1:] / closes[:-1])

    positions = np.arange(1, CLOCK.size)
    expected = np.zeros((len(positions), width))
    t = positions[positions >= HORIZON]
    volume = base.bars.volume.to_numpy().reshape(-1, width)
    signs = np.where(volume[t - HORIZON] > REFERENCE_VOLUME, 1, -1)
    delta = np.where(t < SWITCH, case.initial, case.subsequent)
    expected[t - 1] = signs * delta[:, None]
    np.testing.assert_allclose(gaps(path) - gaps(base), expected, atol=1e-12, rtol=0)
    for name in ("high", "low", "close"):
        np.testing.assert_allclose(
            path.bars[name] / path.bars.open, base.bars[name] / base.bars.open, atol=1e-12, rtol=0
        )
