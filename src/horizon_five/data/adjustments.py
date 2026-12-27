"""Build an as-of share-unit view of a synthetic daily panel. No provider ingestion."""

from dataclasses import dataclass
from datetime import date, datetime
from fractions import Fraction
from typing import Literal

import numpy as np
import pandas as pd

from horizon_five.data.actions import bonus_factor, split_factor
from horizon_five.data.calendar import CALENDAR_ID, forecast_cutoff, session_close, sessions
from horizon_five.data.validation import OHLCV, validate_panel


@dataclass(frozen=True, slots=True)
class Action:
    """A reviewed event. The numerator is total new shares for splits, extra for bonuses."""

    symbol: str
    effective: date
    known_at: datetime
    kind: Literal["split", "bonus", "dividend"]
    numerator: int | None = None
    denominator: int | None = None


@dataclass(frozen=True, slots=True)
class Book:
    """One synthetic evidence snapshot covering every named security and session."""

    reference: str
    symbols: tuple[str, ...]
    start: date
    end: date
    known_at: datetime
    actions: tuple[Action, ...]
    complete: bool = False


def _available(stamp: datetime, cutoff: datetime) -> None:
    if (
        not isinstance(stamp, datetime)
        or pd.isna(stamp)
        or stamp.utcoffset() is None
        or stamp > cutoff
    ):
        raise ValueError("Unknown or late evidence timestamp")


def _factor(action: Action) -> Fraction:
    if action.kind == "dividend" and action.numerator is None and action.denominator is None:
        return Fraction(1)
    a, b = action.numerator, action.denominator
    if a is None or b is None:
        raise ValueError("Missing share counts or unsupported action")
    if action.kind == "split" and a != b:
        return split_factor(new_shares=a, old_shares=b)
    if action.kind == "bonus":
        return bonus_factor(extra_shares=a, held_shares=b)
    raise ValueError("Ambiguous or unsupported action")


def _changes(
    book: Book, days: pd.DatetimeIndex, cutoff: datetime
) -> dict[tuple[date, str], Fraction]:
    first, last = days[0].date(), days[-1].date()
    if (
        book.complete is not True
        or not isinstance(book.actions, tuple)
        or not isinstance(book.reference, str)
        or not book.reference.strip()
        or type(book.start) is not date
        or type(book.end) is not date
        or book.start > first
        or book.end < last
    ):
        raise ValueError("Incomplete action coverage")
    _available(book.known_at, cutoff)
    changes = {}
    for action in book.actions:
        if not isinstance(action, Action) or type(action.effective) is not date:
            raise ValueError("Expected a reviewed action with a session date")
        if not first <= action.effective <= last:
            continue
        if action.symbol not in book.symbols or pd.Timestamp(action.effective) not in days:
            raise ValueError("Action identity or effective session mismatch")
        _available(action.known_at, book.known_at)
        factor = _factor(action)
        if factor == 1:
            continue
        key = (action.effective, action.symbol)
        if key in changes:
            raise ValueError("Duplicate or ambiguous same-day share actions")
        changes[key] = factor
    return changes


def adjust_history(
    raw: pd.DataFrame, *, start: date, through: date, available_at: datetime, book: Book
) -> pd.DataFrame:
    """Return a separate view in through-session units, never a full-sample feature table.

    Supply a finalized, as-of synthetic panel and a dated coverage assertion.
    Each request recomputes from raw inputs. Later bars never enter validation.
    """
    cutoff = forecast_cutoff(through)
    _available(available_at, cutoff)
    if available_at < session_close(through):
        raise ValueError("Snapshot predates session close")
    if (
        raw.attrs.get("is_synthetic") is not True
        or raw.attrs.get("price_basis") != "raw"
        or raw.attrs.get("volume_basis") != "raw"
        or "adjusted_through" in raw.attrs
    ):
        raise ValueError("Require synthetic raw prices and raw share volumes")
    days = sessions(start, through)
    if days[0].date() != start:
        raise ValueError("History must begin on a session")
    if not isinstance(raw.index, pd.MultiIndex) or list(raw.index.names) != ["date", "symbol"]:
        raise ValueError("Expected date and symbol index")
    dates = raw.index.get_level_values("date")
    if not isinstance(dates, pd.DatetimeIndex) or dates.tz is not None or dates.hasnans:
        raise ValueError("Cannot establish session scope")
    panel = raw.loc[(dates >= days[0]) & (dates <= days[-1])].copy()
    summary = validate_panel(panel, sessions=days, symbols=book.symbols)
    if summary.zero_volume_rows:
        raise ValueError("Resolve zero-volume sessions before adjustment")
    changes = _changes(book, days, cutoff)
    running = dict.fromkeys(book.symbols, Fraction(1))
    factors = []
    # Record F before incorporating today's event. Today's close is already ex-action.
    for stamp, symbol in reversed(panel.index.tolist()):
        factors.append(running[symbol])
        running[symbol] *= changes.get((stamp.date(), symbol), 1)
    try:
        multiplier = np.array(factors[::-1], dtype=float)
    except OverflowError:
        raise ValueError("Unsafe share multiplier") from None
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        for column in OHLCV[:-1]:
            panel[column] = panel[column].to_numpy(dtype=float) / multiplier
        panel["volume"] = panel["volume"].to_numpy(dtype=float) * multiplier
    values = panel.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Unsafe adjusted values")
    panel.attrs.update(
        price_basis="split_bonus",
        volume_basis="split_bonus",
        adjusted_through=through.isoformat(),
        calendar=CALENDAR_ID,
        action_reference=book.reference,
        cutoff=cutoff.isoformat(),
        raw_available_at=available_at.isoformat(),
        book_known_at=book.known_at.isoformat(),
    )
    return panel
