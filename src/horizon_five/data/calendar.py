"""Dated NSE cash-market pilot calendar. No inference from available bars."""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30), "IST")
CALENDAR_ID = "nse-cm-2023-v1/54757+57285+59124"
# NSE/CMTR/54757 with June 28 moved to June 29 by NSE/CMTR/57285.
_HOLIDAYS = frozenset(
    date(2023, month, day)
    for month, day in (
        (1, 26),
        (3, 7),
        (3, 30),
        (4, 4),
        (4, 7),
        (4, 14),
        (5, 1),
        (6, 29),
        (8, 15),
        (9, 19),
        (10, 2),
        (10, 24),
        (11, 14),
        (11, 27),
        (12, 25),
    )
)
_MUHURAT = date(2023, 11, 12)  # NSE/CMTR/59124
_DAYS = tuple(
    day
    for day in (date(2023, 1, 1) + timedelta(days=i) for i in range(365))
    if (day.weekday() < 5 and day not in _HOLIDAYS) or day == _MUHURAT
)


def sessions(start: date, end: date) -> pd.DatetimeIndex:
    """Return an inclusive slice of the reconstructed 2023 exchange schedule."""
    if type(start) is not date or type(end) is not date or start.year != 2023 or end.year != 2023:
        raise ValueError("Only plain dates in the 2023 cash calendar are supported")
    if end < start:
        raise ValueError("Reversed calendar range")
    return pd.DatetimeIndex([d for d in _DAYS if start <= d <= end], name="date")


def _position(day: date) -> int:
    if type(day) is not date or day not in _DAYS:
        raise ValueError("Expected a 2023 cash trading session")
    return _DAYS.index(day)


def fifth_session(day: date) -> date | None:
    """Stay on the exchange clock even when a stock has no bar on a session."""
    pos = _position(day) + 5
    return _DAYS[pos] if pos < len(_DAYS) else None


def session_close(day: date) -> datetime:
    """Earliest possible completion of normal market trading, in IST."""
    _position(day)
    close = time(19, 15) if day == _MUHURAT else time(15, 30)
    return datetime.combine(day, close, IST)


def forecast_cutoff(day: date) -> datetime:
    """Project deadline, including the verified Sunday session. Never guess next year."""
    pos = _position(day) + 1
    if pos == len(_DAYS):
        raise ValueError("Next session outside calendar coverage")
    return datetime.combine(_DAYS[pos], time(8, 30), IST)


@dataclass(frozen=True, slots=True)
class SessionAudit:
    """One equity. Suspension claims must come from separate dated evidence."""

    missing: tuple[date, ...]
    suspended: tuple[date, ...]
    unexpected: tuple[date, ...]


def audit_sessions(
    observed: pd.DatetimeIndex, *, start: date, end: date, suspended: tuple[date, ...] = ()
) -> SessionAudit:
    """Keep unexplained gaps separate from confirmed full-session suspensions."""
    expected = set(sessions(start, end).date)
    if (
        not isinstance(observed, pd.DatetimeIndex)
        or observed.tz is not None
        or observed.hasnans
        or not observed.equals(observed.normalize())
        or observed.has_duplicates
        or not observed.is_monotonic_increasing
    ):
        raise ValueError("Expected distinct, ordered, timezone-free session dates")
    seen = set(observed.date)
    if any(type(d) is not date or d not in expected or d in seen for d in suspended):
        raise ValueError("Suspension conflicts with the schedule or a supplied bar")
    held = set(suspended)
    return SessionAudit(
        tuple(sorted(expected - seen - held)), tuple(sorted(held)), tuple(sorted(seen - expected))
    )
