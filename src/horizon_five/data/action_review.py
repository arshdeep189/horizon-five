"""Compare H1 2023 metadata against known cash events. Never certify completeness."""

from datetime import date
from decimal import Decimal

import requests

from horizon_five.data.action_feed import _date, _event_details, _request, _rows
from horizon_five.data.actions import Event, check_tcs
from horizon_five.data.calendar import sessions
from horizon_five.data.development import END, START
from horizon_five.data.history import _EQUITY_KEYS
from horizon_five.data.upstox import PilotError, validate_token

_DATES = frozenset(sessions(START, END).date)
_JUNE = date(2023, 6, 15)


def _in_scope(row: dict) -> Event | None:
    """Check for explicit ex-dates conflicting with the API date filter."""
    effective = _date(row["expiry_date"])
    if START <= effective <= END:
        if effective not in _DATES:
            raise PilotError("Action outside the H1 calendar.")
        return _event_details(row, effective)
    for detail in row.get("event_details", []):
        name = " ".join(detail["name"].lower().replace("-", " ").split())
        if (
            name.startswith("ex ")
            and name.endswith("date")
            and START <= _date(detail["value"]) <= END
        ):
            raise PilotError("Action crosses the H1 date filter.")
    return None


def _january(events: tuple[Event, ...]) -> str:
    if not events:
        return "MISSING"
    result = check_tcs(events)
    if result == "total only":
        return "COMBINED_ONLY"
    if result == "components" and all(e.explicit_ex for e in events):
        return "COMPONENTS_MATCH"
    return "REVIEW"


def _june(events: tuple[Event, ...]) -> str:
    if not events:
        return "MISSING"
    event = events[0]
    if (
        len(events) == 1
        and event.kind == "dividend"
        and event.explicit_ex
        and event.effective == _JUNE
        and event.record in (None, _JUNE)
        and event.cash == Decimal(24)
        and event.reported_ratio is None
    ):
        return "CASH_MATCH"
    return "REVIEW"


def review_h1(symbol: str, payload: object) -> str:
    """Handle zero, partial, duplicate, unknown and additional metadata explicitly."""
    if symbol not in _EQUITY_KEYS:
        raise PilotError("Unknown pilot symbol.")
    try:
        events = tuple(e for row in _rows(payload) if (e := _in_scope(row)) is not None)
    except (KeyError, ValueError, TypeError, AttributeError):
        raise PilotError("Cannot validate action metadata.") from None
    if symbol != "TCS":
        return "EVENTS_REQUIRE_REVIEW" if events else "NO_ROWS_UNVERIFIED"
    jan = _january(tuple(e for e in events if e.effective.month == 1))
    jun = _june(tuple(e for e in events if e.effective.month == 6))
    other = " | ADDITIONAL_EVENTS" if any(e.effective.month not in (1, 6) for e in events) else ""
    return f"January {jan} | June {jun}{other}"


def fetch_review(session: requests.Session, symbol: str, *, token: str) -> str:
    """No writes. Upstox returns issuer history, including out-of-window metadata."""
    if symbol not in _EQUITY_KEYS:
        raise PilotError("Unknown pilot symbol.")
    validate_token(token)
    isin = _EQUITY_KEYS[symbol].split("|")[1]
    return review_h1(symbol, _request(session, isin, token))
