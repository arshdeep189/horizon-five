"""Point-in-time predictors for the 2023 synthetic research clock."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype
from quantlens.indicators.directional import atr
from quantlens.indicators.momentum import rsi
from quantlens.indicators.trend import sma

from horizon_five.data.adjustments import Book
from horizon_five.data.calendar import CALENDAR_ID, forecast_cutoff, session_close
from horizon_five.data.market import BENCHMARK
from horizon_five.data.universe import POLICY_ID, WINDOW, prepare_synthetic

FEATURES = (
    "log_return_1",
    "log_return_5",
    "log_return_20",
    "lag_return_1",
    "sma_distance_20",
    "rsi_centered_14",
    "volatility_20",
    "atr_ratio_14",
    "relative_volume_20",
    "market_return_5",
    "market_return_20",
)
SCHEMA = "horizon-five/features/v1"


@dataclass(frozen=True, slots=True)
class FeatureBatch:
    """A model matrix and the separate disposition of every requested stock."""

    values: pd.DataFrame
    audit: pd.Series


def _market_window(
    benchmark: pd.Series, days: pd.DatetimeIndex, available: datetime
) -> np.ndarray | None:
    day = days[-1].date()
    if (
        not isinstance(available, datetime)
        or pd.isna(available)
        or available.utcoffset() is None
        or not session_close(day) <= available <= forecast_cutoff(day)
    ):
        return None
    index = benchmark.index
    segment = benchmark.loc[(index >= days[-21]) & (index <= days[-1])]
    if not segment.index.equals(days[-21:]):
        return None
    values = segment.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all() or (values <= 0).any():
        return None
    return values


def _compute(frame: pd.DataFrame, market: np.ndarray) -> tuple[float, ...]:
    """Use the last indicator values from exactly WINDOW finalized equity bars."""
    close = frame["close"]
    prices = close.to_numpy(dtype=float)
    volume = frame["volume"].to_numpy(dtype=float)
    with np.errstate(over="raise", divide="raise", invalid="raise", under="raise"):
        changes = np.log(prices[-20:] / prices[-21:-1])
        level = sma(close, period=20).iloc[-1]
        strength = rsi(close, period=14).iloc[-1]
        spread = atr(frame["high"], frame["low"], close, period=14).iloc[-1]
        # Keep fractional restated shares. Exclude today's activity from the baseline.
        relative = volume[-1] / volume[-21:-1].mean()
        row = (
            changes[-1],
            np.log(prices[-1] / prices[-6]),
            np.log(prices[-1] / prices[-21]),
            changes[-2],
            prices[-1] / level - 1,
            (strength - 50) / 50,
            changes.std(ddof=1),
            spread / prices[-1],
            relative,
            np.log(market[-1] / market[-6]),
            np.log(market[-1] / market[-21]),
        )
    if not np.isfinite(row).all():
        raise FloatingPointError("Nonfinite feature")
    return row


def build_features(
    bars: pd.DataFrame,
    benchmark: pd.Series,
    *,
    day: date,
    symbols: tuple[str, ...],
    identities: Mapping[str, pd.Series],
    books: Mapping[str, Book],
    available_at: datetime,
    benchmark_at: datetime,
) -> FeatureBatch:
    """Build one signal date from a frozen request list and as-of evidence.

    available_at covers the equity and identity snapshot together. benchmark_at
    timestamps the separate price index. Return no imputed or ineligible rows.
    """
    cutoff = forecast_cutoff(day)
    if (
        not isinstance(symbols, tuple)
        or not symbols
        or len(set(symbols)) != len(symbols)
        or any(not isinstance(s, str) or not s or s.strip() != s for s in symbols)
    ):
        raise ValueError("Expected a nonempty tuple of unique symbol names")
    if (
        not isinstance(benchmark, pd.Series)
        or benchmark.attrs.get("is_synthetic") is not True
        or benchmark.name != BENCHMARK
        or not isinstance(benchmark.index, pd.DatetimeIndex)
        or benchmark.index.tz is not None
        or benchmark.index.hasnans
        or not (is_float_dtype(benchmark.dtype) or is_integer_dtype(benchmark.dtype))
    ):
        raise ValueError("Expected synthetic MARKET closes on session dates")
    rows = []
    accepted = []
    reasons = []
    ordered = sorted(symbols)
    for symbol in ordered:
        if symbol not in books or symbol not in identities:
            reasons.append("MISSING_EVIDENCE")
            continue
        decision, window = prepare_synthetic(
            bars,
            symbol=symbol,
            day=day,
            identities=identities[symbol],
            book=books[symbol],
            available_at=available_at,
        )
        if window is None:
            reasons.append(decision.reasons[0])
            continue
        frame = window.droplevel("symbol")
        market = _market_window(benchmark, frame.index, benchmark_at)
        if market is None:
            reasons.append("MARKET_UNAVAILABLE")
            continue
        try:
            row = _compute(frame, market)
        except (FloatingPointError, OverflowError):
            reasons.append("UNSAFE_FEATURE")
            continue
        accepted.append(symbol)
        rows.append(row)
        reasons.append("READY")

    def keys(names: list[str]) -> pd.MultiIndex:
        return pd.MultiIndex.from_product(
            [pd.DatetimeIndex([day]), names], names=["date", "symbol"]
        )

    values = pd.DataFrame(rows, index=keys(accepted), columns=FEATURES, dtype=float)
    values.attrs.update(
        schema=SCHEMA,
        calendar=CALENDAR_ID,
        policy=POLICY_ID,
        lookback=WINDOW,
        cutoff=cutoff.isoformat(),
        role="features",
        is_synthetic=True,
    )
    audit = pd.Series(reasons, index=keys(ordered), name="reason", dtype="string")
    return FeatureBatch(values, audit)
