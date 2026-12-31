"""Outcome-blind checks for the frozen request and the 2023 comparison pilot."""

import csv
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import pandas as pd

from horizon_five.data.calendar import fifth_session, sessions
from horizon_five.data.development import END, START
from horizon_five.data.history import _EQUITY_KEYS
from horizon_five.data.universe import CANDIDATES, WINDOW
from horizon_five.data.upstox import PILOT_SYMBOLS
from horizon_five.data.validation import OHLCV, validate_panel

_DAYS = tuple(sessions(START, END).date)
_POSITIONS = {day: i for i, day in enumerate(_DAYS)}
_WINDOWS = tuple(
    (i, _POSITIONS[endpoint])
    for i, endpoint in enumerate(map(fifth_session, _DAYS))
    if i >= WINDOW - 1 and endpoint in _POSITIONS
)
HEADER = ("date", "symbol", "isin", *OHLCV, "source_id")
_PRICE = re.compile(r"[0-9]{1,10}(?:\.[0-9]{1,8})?")


@dataclass(frozen=True, slots=True)
class Membership:
    """Compare public ticker names. Dated identity requires separate evidence."""

    missing: tuple[str, ...]
    unexpected: tuple[str, ...]


def compare_request(symbols: str) -> Membership:
    """Check the 12-name development request, independent of order and pilot names."""
    names = [name.strip() for name in symbols.split(",")]
    if any(not re.fullmatch(r"[A-Za-z0-9&-]{1,24}", name) for name in names):
        raise ValueError("Expected comma-separated ticker symbols")
    unique = {name.upper() for name in names}
    if len(unique) != len(names):
        raise ValueError("Duplicate ticker symbol")
    return Membership(
        tuple(name for name in CANDIDATES if name not in unique),
        tuple(sorted(unique.difference(CANDIDATES))),
    )


@dataclass(frozen=True, slots=True)
class Scope:
    """Calendar limits independent of any observed prices, access rights or outcomes."""

    sessions: int
    first_signal: date
    last_signal: date
    windows_per_stock: int


def pilot_scope() -> Scope:
    """Count possible signals using the original exchange clock and in-period endpoints."""
    return Scope(len(_DAYS), _DAYS[_WINDOWS[0][0]], _DAYS[_WINDOWS[-1][0]], len(_WINDOWS))


@dataclass(frozen=True, slots=True)
class Comparison:
    """Disjoint daily categories and a separate count of fully compared signal windows."""

    symbol: str
    missing: int
    price_only: int
    volume_only: int
    both: int
    agree: int
    windows: int


@dataclass(frozen=True, slots=True)
class _Reference:
    prices: tuple[Decimal, ...]
    shares: int


def _parse(lines: Iterable[str]) -> dict[tuple[str, date], _Reference]:
    """Read one normalized source. A declared source ID cannot prove independence."""
    reader = csv.reader(lines, strict=True)
    if tuple(next(reader, [])) != HEADER:
        raise ValueError("Unexpected H1 reference header")
    expected = {d.isoformat(): d for d in _DAYS}
    result = {}
    source = None
    for row in reader:
        if len(row) != len(HEADER):
            raise ValueError("Unexpected H1 reference width")
        day, symbol, isin, *prices, volume, tag = row
        if day not in expected or _EQUITY_KEYS.get(symbol) != "NSE_EQ|" + isin:
            raise ValueError("Unexpected pilot date or identity")
        key = symbol, expected[day]
        if key in result:
            raise ValueError("Duplicate reference key")
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", tag)
            or "upstox" in re.sub("[^a-z0-9]", "", tag.lower())
            or (source is not None and source != tag)
        ):
            raise ValueError("Expected one independent reference source")
        source = tag
        if not all(_PRICE.fullmatch(p) for p in prices) or not re.fullmatch(r"[0-9]{1,18}", volume):
            raise ValueError("Expected decimal INR and integer shares")
        values = tuple(map(Decimal, prices))
        opening, high, low, close = values
        if not (0 < low <= opening <= high and low <= close <= high and int(volume) > 0):
            raise ValueError("Review reference range or volume")
        result[key] = _Reference(values, int(volume))
    if not result:
        raise ValueError("Empty reference")
    return result


def reconcile(bars: pd.DataFrame, lines: Iterable[str]) -> tuple[Comparison, ...]:
    """Compare daily values without adjusting prices, creating labels or making forecasts.

    Require all 60 input bars to agree and the fifth subsequent close to agree for
    the diagnostic window count. A missing reference stays on the original clock.
    """
    days = sessions(START, END)
    if validate_panel(bars, sessions=days, symbols=PILOT_SYMBOLS).zero_volume_rows:
        raise ValueError("Review archive volume")
    reference = _parse(lines)
    reports = []
    for symbol in PILOT_SYMBOLS:
        missing = price_only = volume_only = both = 0
        matches = []
        closes = []
        rows = bars.xs(symbol, level="symbol").itertuples(index=False, name=None)
        for day, row in zip(_DAYS, rows, strict=True):
            ref = reference.get((symbol, day))
            if ref is None:
                missing += 1
                matches.append(False)
                closes.append(False)
                continue
            # Compare shortest round-trip archive decimals, with no relative tolerance.
            prices = tuple(Decimal(str(p)) for p in row[:-1])
            same_price = prices == ref.prices
            same_volume = int(row[-1]) == ref.shares
            matches.append(same_price and same_volume)
            closes.append(prices[-1] == ref.prices[-1])
            price_only += int(not same_price and same_volume)
            volume_only += int(same_price and not same_volume)
            both += int(not same_price and not same_volume)
        windows = sum(all(matches[i + 1 - WINDOW : i + 1]) and closes[j] for i, j in _WINDOWS)
        reports.append(
            Comparison(symbol, missing, price_only, volume_only, both, sum(matches), windows)
        )
    return tuple(reports)
