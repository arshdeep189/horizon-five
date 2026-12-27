"""Five-session synthetic scoring. Keep realized outcomes out of feature inputs."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from fractions import Fraction
from math import isfinite, prod

import pandas as pd

from horizon_five.data.adjustments import Book, _changes
from horizon_five.data.calendar import (
    CALENDAR_ID,
    fifth_session,
    forecast_cutoff,
    session_close,
    sessions,
)
from horizon_five.data.universe import CANDIDATES
from horizon_five.data.validation import _check_dates, _check_symbols, validate_panel

_CALENDAR = sessions(date(2023, 1, 1), date(2023, 12, 31))
_RESERVED = frozenset((*CANDIDATES, "NIFTY 50", "MARKET"))


@dataclass(frozen=True, slots=True)
class _Bar:
    close: Fraction
    volume: int
    available: datetime


@dataclass(frozen=True, slots=True)
class _Outcome:
    status: str
    maturity: datetime | None = None
    change: Fraction | None = None


def _timestamp(value: datetime) -> datetime:
    if not isinstance(value, datetime) or pd.isna(value) or value.utcoffset() is None:
        raise ValueError("Expected a known timezone-aware timestamp")
    return value.astimezone(UTC)


def _keys(index: pd.MultiIndex) -> None:
    if not isinstance(index, pd.MultiIndex) or list(index.names) != ["date", "symbol"]:
        raise ValueError("Expected a (date, symbol) index")
    dates, names = index.get_level_values(0), index.get_level_values(1)
    _check_dates(dates)
    _check_symbols(names)
    if (
        not index.is_unique
        or not dates.isin(_CALENDAR).all()
        or any(s.upper() in _RESERVED for s in names.unique())
    ):
        raise ValueError("Expected unique fictional equity keys on 2023 exchange sessions")


def _observations(bars: pd.DataFrame, available_at: pd.Series) -> dict[tuple[date, str], _Bar]:
    if (
        bars.attrs.get("is_synthetic") is not True
        or bars.attrs.get("price_basis") != "raw"
        or bars.attrs.get("volume_basis") != "raw"
        or "adjusted_through" in bars.attrs
    ):
        raise ValueError("Require raw synthetic OHLCV")
    _keys(bars.index)
    if not isinstance(available_at, pd.Series) or not available_at.index.equals(bars.index):
        raise ValueError("Require exactly one aligned availability timestamp per bar")
    # Validate every supplied bar. Deliberately keep gaps for the independent forecast grid.
    for name, frame in bars.groupby(level="symbol", observed=True):
        observed = _CALENDAR.intersection(frame.index.get_level_values("date"), sort=False)
        validate_panel(frame, sessions=observed, symbols=(name,))
    result = {}
    for (stamp, symbol), price, volume, receipt in zip(
        bars.index, bars["close"], bars["volume"], available_at, strict=True
    ):
        day = stamp.date()
        ready = _timestamp(receipt)
        if ready < session_close(day):
            raise ValueError("Bar availability predates the session close")
        result[day, symbol] = _Bar(Fraction(str(price)), int(volume), ready)
    return result


def _score(
    day: date,
    end: date | None,
    symbol: str,
    observations: dict[tuple[date, str], _Bar],
    book: Book | None,
    as_of: datetime,
) -> _Outcome:
    if end is None:
        return _Outcome("OUTSIDE_CALENDAR")
    if as_of < session_close(end):
        return _Outcome("PENDING")
    start = observations.get((day, symbol))
    if start is None:
        return _Outcome("MISSING_ANCHOR")
    if start.available > forecast_cutoff(day):
        return _Outcome("LATE_ANCHOR")
    finish = observations.get((end, symbol))
    if finish is None:
        return _Outcome("MISSING_ENDPOINT")
    if finish.available > as_of:
        return _Outcome("PENDING")
    if not start.volume or not finish.volume:
        return _Outcome("ZERO_VOLUME")
    if not isinstance(book, Book) or book.symbols != (symbol,):
        return _Outcome("UNRESOLVED_ACTIONS")
    try:
        # The anchor already trades ex any action effective on day itself.
        changes = _changes(book, sessions(day, end)[1:], as_of)
    except ValueError:
        return _Outcome("UNRESOLVED_ACTIONS")
    factor = prod(changes.values(), start=Fraction(1))
    change = finish.close * factor / start.close - 1
    try:
        numeric = float(change)
    except OverflowError:
        return _Outcome("UNSAFE_RETURN")
    if not isfinite(numeric) or numeric <= -1 or (change != 0 and numeric == 0):
        return _Outcome("UNSAFE_RETURN")
    maturity = max(start.available, finish.available, _timestamp(book.known_at))
    return _Outcome("SCORED", maturity, change)


def build_targets(
    bars: pd.DataFrame,
    *,
    forecasts: pd.MultiIndex,
    available_at: pd.Series,
    books: Mapping[str, Book],
    as_of: datetime,
) -> pd.DataFrame:
    """Score the supplied forecast keys in their original order on the 2023 pilot clock.

    Input symbols represent stable fictional identities. Each book is a reviewed
    snapshot for one security. Supply the correct vintage for the scoring time.
    A missing bar is absent from bars, never encoded as a zero price.
    """
    clock = _timestamp(as_of)
    _keys(forecasts)
    observations = _observations(bars, available_at)
    rows = []
    for stamp, symbol in forecasts:
        day = stamp.date()
        end = fifth_session(day)
        outcome = _score(day, end, symbol, observations, books.get(symbol), clock)
        change = outcome.change
        rows.append(
            (
                end,
                outcome.maturity,
                None if change is None else float(change),
                None if change is None else int(change > 0),
                outcome.status,
            )
        )
    frame = pd.DataFrame(
        rows,
        index=forecasts,
        columns=["label_end", "mature_at", "forward_return", "target", "status"],
    )
    frame["label_end"] = pd.to_datetime(frame["label_end"])
    frame["mature_at"] = pd.to_datetime(frame["mature_at"], utc=True)
    frame = frame.astype({"target": "Int8", "forward_return": "Float64", "status": "string"})
    frame.attrs.update(
        calendar=CALENDAR_ID,
        horizon=5,
        basis="price_only",
        as_of=clock.isoformat(),
        is_synthetic=True,
        role="outcomes",
    )
    return frame


def training_mask(outcomes: pd.DataFrame, *, boundary: date, fit_at: datetime) -> pd.Series:
    """Exclude immature outcomes and labels touching the next block on any stock."""
    clock = _timestamp(fit_at)
    if clock > forecast_cutoff(boundary):
        raise ValueError("Fit time exceeds the first held-out forecast cutoff")
    return (
        (
            outcomes["status"].eq("SCORED")
            & outcomes["target"].notna()
            & outcomes["label_end"].lt(pd.Timestamp(boundary))
            & outcomes["mature_at"].le(clock)
        )
        .fillna(False)
        .rename("trainable")
    )
