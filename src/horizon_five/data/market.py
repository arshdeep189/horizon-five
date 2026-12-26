"""One common market factor, one per sector and one per fictional stock."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite, sqrt
from types import MappingProxyType

import numpy as np
import pandas as pd

from horizon_five.data.regimes import SIDEWAYS, Regime
from horizon_five.data.synthetic import _bars_from_shocks, _validated_parameters

BENCHMARK = "MARKET"
DEFAULT_UNIVERSE = MappingProxyType(
    {f"{sector}_{member}": sector for sector in ("TECH", "BANK", "AUTO") for member in ("A", "B")}
)


@dataclass(frozen=True, slots=True)
class FactorShares:
    """Fractions of log-return variance. The remainder is company-specific."""

    market: float = 0.36
    sector: float = 0.25

    def __post_init__(self) -> None:
        for share in (self.market, self.sector):
            if type(share) not in (int, float) or not isfinite(share) or not 0 <= share <= 1:
                raise ValueError("factor shares must be finite numbers between 0 and 1")
        if self.market + self.sector > 1:
            raise ValueError("market and sector shares cannot sum to more than 1")

    @property
    def company(self) -> float:
        return 1.0 - (self.market + self.sector)


@dataclass(slots=True)
class SyntheticMarket:
    """Stock OHLCV indexed by (date, symbol), benchmark closes and separate sector metadata."""

    bars: pd.DataFrame
    benchmark: pd.Series
    sectors: dict[str, str]

    def log_returns(self) -> pd.DataFrame:
        """Daily close-to-close moves, excluding the first date with no observed prior row."""
        prices = self.bars["close"].unstack("symbol").reindex(columns=list(self.sectors))
        prices[BENCHMARK] = self.benchmark
        return np.log(prices).diff().iloc[1:]


def _draws(seed: int, kind: str, name: str, sessions: int, width: int) -> np.ndarray:
    """Give each named factor its own stable stream, independent of universe order."""
    key = tuple(f"{kind}:{name}".encode())
    sequence = np.random.SeedSequence(seed, spawn_key=key)
    rng = np.random.Generator(np.random.PCG64(sequence))
    return rng.standard_normal((sessions, width))


def generate_market(
    sessions: int,
    *,
    seed: int = 42,
    universe: Mapping[str, str] = DEFAULT_UNIVERSE,
    shares: FactorShares = FactorShares(),
    regime: Regime = SIDEWAYS,
    switches: Mapping[int, Regime] | None = None,
) -> SyntheticMarket:
    """Generate fictional stocks and a standalone benchmark on identical weekday labels.

    All stocks share a drift and volatility schedule. The benchmark carries the
    market shock alone, at two thirds of stock volatility and the same log drift.
    Factor shares describe the conditional variance when volatility is positive.
    Only gap and intraday shocks are shared. Wicks and volume use private draws.
    """
    drift, volatility = _validated_parameters(sessions, seed, regime, switches)
    if not isinstance(shares, FactorShares):
        raise TypeError("shares must be a FactorShares instance")
    if not isinstance(universe, Mapping) or not universe:
        raise ValueError("universe must be a nonempty mapping of symbols to sectors")
    for symbol, sector in universe.items():
        for label in (symbol, sector):
            if not isinstance(label, str) or not label or label.strip() != label:
                raise ValueError("symbols and sectors must be nonempty, trimmed strings")
        if symbol.upper() == BENCHMARK:
            raise ValueError("MARKET is reserved for the synthetic benchmark")

    sectors = dict(sorted(universe.items()))
    common = _draws(seed, "market", BENCHMARK, sessions, 5)
    # The benchmark is external to the panel. Adding a stock cannot change it.
    reference = _bars_from_shocks(drift, volatility * (2 / 3), common, seed)
    benchmark = reference["close"].rename(BENCHMARK)
    sector_draws = {
        group: _draws(seed, "sector", group, sessions, 2) for group in sorted(set(sectors.values()))
    }
    frames = {}
    for symbol, group in sectors.items():
        shocks = _draws(seed, "stock", symbol, sessions, 5)
        # Use square roots because variances add for independent shocks.
        shocks[:, :2] = (
            sqrt(shares.market) * common[:, :2]
            + sqrt(shares.sector) * sector_draws[group]
            + sqrt(shares.company) * shocks[:, :2]
        )
        frames[symbol] = _bars_from_shocks(drift, volatility, shocks, seed)

    bars = pd.concat(frames, names=["symbol", "date"]).swaplevel().sort_index()
    bars.attrs.update(is_synthetic=True, seed=seed)
    benchmark.attrs.update(is_synthetic=True, seed=seed)
    return SyntheticMarket(bars, benchmark, sectors)
