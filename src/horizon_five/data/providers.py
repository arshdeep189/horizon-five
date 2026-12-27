"""Provider interface for inclusive ranges of daily equity bars."""

from dataclasses import dataclass
from datetime import date
from typing import Protocol

import pandas as pd

from horizon_five.data.controls import generate_control_market
from horizon_five.data.market import DEFAULT_UNIVERSE
from horizon_five.data.synthetic import synthetic_sessions


class DailyBarProvider(Protocol):
    """Return canonical OHLCV indexed by local (date, symbol), with source metadata."""

    def fetch(self, *, symbols: tuple[str, ...], start: date, end: date) -> pd.DataFrame:
        """Read the inclusive local date range without padding absent sessions."""
        ...


@dataclass(frozen=True, slots=True)
class SyntheticProvider:
    """Offline provider for the fixed Phase 3 universe and weekday calendar."""

    seed: int = 42
    effect: float = 0.0

    def fetch(self, *, symbols: tuple[str, ...], start: date, end: date) -> pd.DataFrame:
        """Simulate from the same origin so overlapping requests agree exactly."""
        origin = synthetic_sessions(1)[0].date()
        if type(start) is not date or type(end) is not date or not origin <= start <= end:
            raise ValueError(f"Expected inclusive dates from {origin} onward, start <= end")
        if not symbols or isinstance(symbols, str) or len(set(symbols)) != len(symbols):
            raise ValueError("Request unique symbols from the synthetic universe")
        if not set(symbols).issubset(DEFAULT_UNIVERSE):
            raise ValueError("Unknown synthetic symbol")
        length = len(pd.bdate_range(origin, end))
        market = generate_control_market(
            length,
            seed=self.seed,
            effect=self.effect,
            universe={symbol: DEFAULT_UNIVERSE[symbol] for symbol in symbols},
        )
        dates = market.bars.index.get_level_values("date")
        bars = market.bars.loc[dates >= pd.Timestamp(start)].copy()
        bars.attrs.update(source="horizon-five.synthetic", is_synthetic=True, seed=self.seed)
        return bars
