"""Validate complete daily equity panels against an independent session schedule."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype

OHLCV = ("open", "high", "low", "close", "volume")


class PanelError(ValueError):
    """A stable rule code and a human-readable explanation of the first failed rule."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {detail}")


@dataclass(frozen=True, slots=True)
class PanelSummary:
    """Coverage of an accepted stock panel. Zero volume is recorded for review."""

    rows: int
    sessions: int
    symbols: int
    zero_volume_rows: int


def _check_dates(dates: pd.Index) -> None:
    if (
        not isinstance(dates, pd.DatetimeIndex)
        or dates.tz is not None
        or dates.hasnans
        or not dates.equals(dates.normalize())
    ):
        raise PanelError("date", "Expected timezone-free session dates at midnight without NaT")


def _check_symbols(names: pd.Index) -> None:
    if any(not isinstance(s, str) or not s or s != s.strip() for s in names.unique()):
        raise PanelError("symbol", "Expected nonempty, trimmed symbol strings")


def _expected_keys(sessions: pd.DatetimeIndex, symbols: Sequence[str]) -> pd.MultiIndex:
    _check_dates(sessions)
    if sessions.empty or sessions.has_duplicates or not sessions.is_monotonic_increasing:
        raise PanelError("calendar", "Expected a nonempty, strictly increasing calendar")
    if isinstance(symbols, str):
        raise PanelError("universe", "Pass a sequence of symbols, even for one stock")
    names = pd.Index(symbols)
    _check_symbols(names)
    if names.empty or names.has_duplicates:
        raise PanelError("universe", "Expected a nonempty universe with unique symbols")
    return pd.MultiIndex.from_product([sessions, names.sort_values()], names=["date", "symbol"])


def _reject_keys(code: str, keys: pd.MultiIndex, field: str = "rows") -> None:
    if len(keys):
        date, symbol = keys[0]
        raise PanelError(code, f"{field} | {len(keys)} affected, first at {date.date()} / {symbol}")


def _check_index(index: pd.Index, expected: pd.MultiIndex) -> None:
    if not isinstance(index, pd.MultiIndex) or list(index.names) != ["date", "symbol"]:
        raise PanelError("index", "Expected a (date, symbol) MultiIndex")
    _check_dates(index.get_level_values("date"))
    _check_symbols(index.get_level_values("symbol"))
    _reject_keys("duplicate", index[index.duplicated()])
    if not index.is_monotonic_increasing:
        raise PanelError("order", "Sort by date and then symbol before validation")
    # The calendar and universe must not be inferred from the rows under inspection.
    if not index.equals(expected):
        _reject_keys("unexpected", index.difference(expected, sort=False))
        _reject_keys("missing", expected.difference(index, sort=False))


def validate_panel(
    bars: pd.DataFrame, *, sessions: pd.DatetimeIndex, symbols: Sequence[str]
) -> PanelSummary:
    """Require one raw OHLCV bar per scheduled stock-date, without changing any input.

    Supply an external schedule and a fixed universe. The complete-panel rule is
    for synthetic experiments. Real eligibility changes need a dated membership map.
    """
    expected = _expected_keys(sessions, symbols)
    if not isinstance(bars, pd.DataFrame) or not bars.columns.equals(pd.Index(OHLCV)):
        raise PanelError("schema", "Expected exactly open, high, low, close, volume in order")
    _check_index(bars.index, expected)

    for column in OHLCV:
        values = bars[column]
        if not (is_integer_dtype(values.dtype) or is_float_dtype(values.dtype)):
            raise PanelError("dtype", f"{column} must be real numeric data")
        invalid = values.isna() | ~np.isfinite(values)
        _reject_keys("nonfinite", bars.index[invalid], column)
        if column != "volume":
            _reject_keys("price", bars.index[values <= 0], column)

    volume = bars["volume"]
    if not is_integer_dtype(volume.dtype):
        raise PanelError("volume_dtype", "Raw share volume requires an integer dtype")
    _reject_keys("volume", bars.index[volume < 0], "negative volume")
    outside = (
        (bars["low"] > bars["open"])
        | (bars["low"] > bars["close"])
        | (bars["high"] < bars["open"])
        | (bars["high"] < bars["close"])
    )
    _reject_keys("range", bars.index[outside], "open or close outside low to high")
    return PanelSummary(len(bars), len(sessions), len(symbols), int((volume == 0).sum()))
