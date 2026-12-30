"""Trailing synthetic features in bounded batches, with no learned transformations."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from horizon_five.data.universe import WINDOW
from horizon_five.expansion.clock import FIRST, POLICY, SCHEMA, SYMBOLS, grid
from horizon_five.expansion.panel import HOLDS, Panel
from horizon_five.features import FEATURES, FeatureBatch


def _windows(series: pd.Series) -> np.ndarray:
    """View the aligned grid as (window start, stock, trailing session)."""
    raw = series.to_numpy(dtype=np.float64, na_value=np.nan).reshape(-1, len(SYMBOLS))
    return sliding_window_view(raw, WINDOW, axis=0)


def _sma(close: np.ndarray) -> np.ndarray:
    # Retain the reference's update order inside every independent window.
    total = sum(close[:, :20].T)
    for day in range(20, WINDOW):
        total += close[:, day] - close[:, day - 20]
    return total / 20


def _wilder(values: np.ndarray, *, ranges: bool = False) -> np.ndarray:
    """QuantLens 1.1.0 uses a NumPy mean for ATR and sequential sums for RSI."""
    first = values[:, :14]
    level = first.mean(axis=1) if ranges else sum(first.T) / 14
    for current in values[:, 14:].T:
        level = (13 * level + current) / 14
    return level


def _compute_batch(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    volume: np.ndarray,
    market: np.ndarray,
) -> np.ndarray:
    """Rows are independent 60-bar histories. Only the time axis is recursive."""
    with np.errstate(over="raise", divide="raise", invalid="raise", under="raise"):
        delta = np.diff(close, axis=1)
        gain = _wilder(np.maximum(delta, 0.0))
        loss = _wilder(np.maximum(-delta, 0.0))
        total = gain + loss
        ratio = np.divide(gain, total, out=np.full_like(gain, 0.5), where=total != 0)
        previous = close[:, :-1]
        ranges = np.maximum(
            high[:, 1:] - low[:, 1:],
            np.maximum(abs(high[:, 1:] - previous), abs(low[:, 1:] - previous)),
        )
        atr = _wilder(ranges, ranges=True)
        changes = np.log(close[:, -20:] / close[:, -21:-1])
        last = close[:, -1]
        result = np.column_stack(
            (
                changes[:, -1],
                np.log(last / close[:, -6]),
                np.log(last / close[:, -21]),
                changes[:, -2],
                last / _sma(close) - 1,
                (100.0 * ratio - 50) / 50,
                changes.std(axis=1, ddof=1),
                atr / last,
                volume[:, -1] / volume[:, -21:-1].mean(axis=1),
                np.log(market[:, -1] / market[:, -6]),
                np.log(market[:, -1] / market[:, -21]),
            )
        )
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite synthetic feature")
    return result


def build_matrix(panel: Panel, *, batch_size: int = 2048) -> FeatureBatch:
    """Build once per prepared scenario. Keep all decisions in the separate audit.

    Reuse the raw matrix within this path only. Eligibility is known at the
    decision cutoff. Outcome availability and fold membership play no role.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Require a positive integer batch size")
    size = panel.clock.size
    audit = panel.eligibility.copy()
    allowed = ("READY", "HISTORY_UNAVAILABLE", "ZERO_VOLUME", "MARKET_UNAVAILABLE", *HOLDS)
    if (
        not panel.bars.index.identical(grid(0, size))
        or not panel.benchmark.index.identical(pd.RangeIndex(size, name="position"))
        or not audit.index.identical(grid(FIRST, size))
        or not audit.isin(allowed).all()
    ):
        raise ValueError("Misaligned synthetic panel or invalid eligibility")
    ready = np.flatnonzero(audit.eq("READY").to_numpy(dtype=bool))
    output = np.empty((len(ready), len(FEATURES)), dtype=np.float64)
    stocks = [_windows(panel.bars[name]) for name in ("close", "high", "low", "volume")]
    benchmark = panel.benchmark.to_numpy(dtype=np.float64, na_value=np.nan)
    market = sliding_window_view(benchmark, 21)
    for offset in range(0, len(ready), batch_size):
        chunk = slice(offset, offset + batch_size)
        # Offset zero in the audit ends at position 59. Keep original ordinals
        # across holds, so skipping an input never shifts another stock or date.
        start, symbol = np.divmod(ready[chunk], len(SYMBOLS))
        output[chunk] = _compute_batch(
            *(view[start, symbol] for view in stocks), market[start + WINDOW - 21]
        )
    x = pd.DataFrame(output, index=audit.index.take(ready), columns=FEATURES)
    x.attrs.update(
        calendar=panel.clock.identifier,
        policy=POLICY,
        schema=SCHEMA,
        role="features",
        is_synthetic=True,
        lookback=WINDOW,
        seed=panel.seed,
    )
    return FeatureBatch(x, audit)
