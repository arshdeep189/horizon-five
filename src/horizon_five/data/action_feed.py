"""Bounded Upstox Fundamentals requests and private January 2023 evidence."""

import json
import re
from dataclasses import asdict
from datetime import UTC, date, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import requests

from horizon_five.data.actions import Event, check_tcs
from horizon_five.data.history import END, START, _check_pilot, january_sessions
from horizon_five.data.storage import _publish
from horizon_five.data.upstox import Pilot, PilotError, validate_token

_URL = "https://api.upstox.com/v2/fundamentals/{isin}/corporate-actions"
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_LIMIT = 2 * 1024 * 1024
_SESSIONS = frozenset(january_sessions().date)


def _date(value: object) -> date:
    text = str(value).strip()
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text):
        return date.fromisoformat(text)
    # Parse the documented English month independently of the host locale.
    match = re.fullmatch(r"([0-9]{1,2}) ([a-z]{3}) ([0-9]{4})", text.lower())
    if not match:
        raise ValueError
    day, month, year = match.groups()
    return date(int(year), _MONTHS.index(month) + 1, int(day))


def _amount(value: object) -> Decimal:
    text = str(value).strip()
    if not re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,12})?", text):
        raise ValueError
    amount = Decimal(text)
    if amount <= 0:
        raise ValueError
    return amount.normalize()


def _event(row: dict, effective: date) -> Event:
    if effective not in _SESSIONS:
        raise PilotError("Event outside January trading sessions. Review effective date.")
    return _event_details(row, effective)


def _event_details(row: dict, effective: date) -> Event:
    """Decode a row after the caller has established its window and session."""
    kind = row["name"].strip().lower()
    if kind not in {"dividend", "split", "bonus", "rights"}:
        kind = "other"
    dates = {}
    cash = _amount(row["amount"]) if kind == "dividend" else None
    ratio = row.get("ratio")
    if ratio is not None and not re.fullmatch(r"[0-9]{1,10} *: *[0-9]{1,10}", ratio):
        raise ValueError
    details = row["event_details"]
    if not isinstance(details, list):
        raise ValueError
    for detail in details:
        label = " ".join(detail["name"].lower().replace("-", " ").split())
        if label.startswith("ex ") and label.endswith("date"):
            label = "ex"
        if label in {"announcement date", "record date", "ex"}:
            if label in dates:
                raise PilotError("Duplicate event date detail.")
            dates[label] = _date(detail["value"])
        if label == "amount" and cash != _amount(detail["value"]):
            raise PilotError("Conflicting dividend amounts.")
    if dates.get("ex", effective) != effective:
        raise PilotError("Conflicting effective and ex-dates.")
    return Event(
        kind,
        effective,
        dates.get("announcement date"),
        dates.get("record date"),
        "ex" in dates,
        cash,
        ratio,
    )


def _rows(payload: object) -> list:
    if (
        not isinstance(payload, dict)
        or payload.get("status") != "success"
        or not isinstance(payload.get("data"), list)
    ):
        raise PilotError("Unexpected corporate actions response.")
    return payload["data"]


def january_events(payload: object) -> tuple[Event, ...]:
    """Keep only in-window evidence. Never guess the scope of an undated row."""
    events = []
    for row in _rows(payload):
        try:
            effective = _date(row["expiry_date"])
        except (KeyError, TypeError, ValueError):
            raise PilotError("Cannot establish event scope. Review expiry_date.") from None
        if START <= effective <= END:
            try:
                events.append(_event(row, effective))
            except (KeyError, AttributeError, TypeError, ValueError):
                raise PilotError("Malformed January corporate action.") from None
    return tuple(events)


def _request(session: requests.Session, isin: str, token: str) -> object:
    try:
        with session.get(
            _URL.format(isin=isin),
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            # Match the quote pilot. Honor proxy and CA settings, but never netrc auth.
            auth=lambda request: request,
            timeout=(8, 30),
            allow_redirects=False,
            stream=True,
        ) as response:
            if response.status_code != 200:
                raise PilotError(f"Corporate actions HTTP {response.status_code}.")
            body = bytearray()
            for chunk in response.iter_content(65536):
                if len(body) + len(chunk) > _LIMIT:
                    raise PilotError("Corporate actions response exceeds size limit.")
                body.extend(chunk)
        return json.loads(body, parse_float=Decimal)
    except (requests.RequestException, OSError) as exc:
        # In streamed responses a read timeout can be wrapped in ConnectionError.
        # Report only recognized types. Exception text can contain sensitive details.
        reasons = {
            "ConnectTimeout": "Connect timeout",
            "ReadTimeout": "Read timeout",
            "ReadTimeoutError": "Read timeout",
            "Timeout": "Request timeout",
            "ProxyError": "Proxy error",
            "SSLError": "TLS error",
            "NameResolutionError": "DNS error",
            "gaierror": "DNS error",
            "ChunkedEncodingError": "Interrupted download",
            "ContentDecodingError": "Response decoding error",
            "InvalidHeader": "Invalid request header",
            "ConnectionResetError": "Connection reset",
            "ConnectionAbortedError": "Connection aborted",
            "ConnectionRefusedError": "Connection refused",
            "OSError": "Network or certificate configuration error",
        }
        reason = "Connection error"
        cause = exc
        for _ in range(8):
            if type(cause).__name__ in reasons:
                reason = reasons[type(cause).__name__]
                break
            cause = cause.__cause__ or cause.__context__
            if cause is None:
                break
        raise PilotError(f"Corporate actions | {reason}.") from None
    except (ValueError, RecursionError):
        raise PilotError("Invalid corporate actions JSON.") from None


def _encode(obj: object) -> bytes:
    # Dates and decimal cash values are written as strings, never floats.
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def collect(pilot: Pilot, token: str, *, root: Path) -> tuple[str, bool]:
    """Save one complete, unverified three-equity batch. No candle archive access."""
    _check_pilot(pilot)
    validate_token(token)
    if any(path.is_symlink() or path.is_junction() for path in (root.parent, root)):
        raise PilotError("Use a regular private directory.")
    records = {}
    with requests.Session() as session:
        for stock in pilot.equities:
            isin = stock.instrument_key.split("|")[1]
            try:
                events = january_events(_request(session, isin, token))
            except PilotError as exc:
                raise PilotError(f"{stock.symbol} | {exc}") from None
            records[stock.symbol] = {
                "isin": isin,
                "events": sorted((asdict(event) for event in events), key=_encode),
            }
            if stock.symbol == "TCS":
                match = check_tcs(events)
    extra = any(row["events"] for symbol, row in records.items() if symbol != "TCS")
    content = {
        "schema": "january-actions-v1",
        "source": _URL,
        "filter": [START, END],
        "basis": "unverified",
        "securities": records,
    }
    evidence = _encode(
        {
            "content": content,
            "content_sha256": sha256(_encode(content)).hexdigest(),
            "observed_at": datetime.now(UTC).isoformat(),
            "reference": "NSE/FAOP/55205",
            "tcs_match": match,
        }
    )
    checksum = sha256(evidence).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    _publish(root / f"{checksum}.json", evidence, checksum)
    return match, extra
