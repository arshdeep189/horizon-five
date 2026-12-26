"""Paired synthetic controls for five-session direction experiments.

A fixed sideways regime makes the zero-effect case a genuine null. These
parameters are test fixtures and have no empirical interpretation for NSE data.
"""

from collections.abc import Mapping
from math import sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

from horizon_five.data.market import DEFAULT_UNIVERSE, SyntheticMarket, generate_market
from horizon_five.data.regimes import SIDEWAYS

HORIZON = 5
REFERENCE_VOLUME = 100_000
PLANTED_EFFECT = 0.006
_PRICE_COLUMNS = ["open", "high", "low", "close"]


def _check_effect(effect: float) -> None:
    if type(effect) not in (int, float) or not -1.0 <= effect <= 1.0:
        raise ValueError("effect must be a finite log gap in [-1, 1]")


def _price_multipliers(volume: pd.Series, effect: float) -> np.ndarray:
    """Each volume surprise first changes its stock's price five sessions later."""
    sign = pd.Series(np.where(volume > REFERENCE_VOLUME, 1, -1), index=volume.index)
    lagged = sign.groupby(level="symbol").shift(HORIZON, fill_value=0)
    # Cumulation makes the gap permanent. No automatic reversal on the next day.
    running = lagged.groupby(level="symbol").cumsum().to_numpy()
    return np.exp(effect * running)


def generate_control_market(
    sessions: int,
    *,
    seed: int = 42,
    effect: float = 0.0,
    universe: Mapping[str, str] = DEFAULT_UNIVERSE,
) -> SyntheticMarket:
    """Return Phase 3.3's default null or a matched panel with a signed log-gap effect.

    For volume above 100,000 at t, add effect to the opening log gap at t+5.
    At or below that threshold subtract it. Zero leaves every value unchanged.
    Keep hidden control settings out of the returned features.
    """
    _check_effect(effect)
    market = generate_market(sessions, seed=seed, universe=universe, regime=SIDEWAYS)
    if effect == 0 or sessions <= HORIZON:
        return market

    bars = market.bars
    try:
        with np.errstate(over="raise", under="raise", invalid="raise"):
            multiplier = _price_multipliers(bars["volume"], effect)
            # Scale every OHLC price together, preserving intraday ratios and the wicks.
            adjusted = bars[_PRICE_COLUMNS].to_numpy() * multiplier[:, None]
    except FloatingPointError as exc:
        raise ValueError("prices outside numerical range; reduce effect or sessions") from exc
    bars[_PRICE_COLUMNS] = adjusted
    return market


def high_volume_counts(volume: pd.Series) -> pd.DataFrame:
    """Trailing counts by date and symbol, including today. For complete synthetic panels only."""
    wide = volume.unstack("symbol").sort_index()
    if not np.isfinite(wide.to_numpy()).all():
        raise ValueError("control requires a complete volume panel")
    return (wide > REFERENCE_VOLUME).rolling(HORIZON).sum()


def reference_probability(count: int, *, effect: float) -> float:
    """Analytic calibration target for this simulator only. Never use as a model input."""
    if type(count) is not int or not 0 <= count <= HORIZON:
        raise ValueError("count must be an integer from 0 to 5")
    _check_effect(effect)
    mean = effect * (2 * count - HORIZON)
    noise_sd = sqrt(HORIZON) * SIDEWAYS.volatility
    return NormalDist().cdf(mean / noise_sd)
