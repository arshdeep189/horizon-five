"""Read-only Upstox pilot checks. No orders, account endpoints or persistent cache."""

import gzip
import io
import json
import re
import zlib
from dataclasses import dataclass
from http.client import HTTPException
from math import isfinite
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

import requests
from quantlens.data.nse import NSE_URL, Stock, parse_stocks
from quantlens.data.upstox import NIFTY_INDEX

PILOT_SYMBOLS = ("TCS", "ICICIBANK", "RELIANCE")
_QUOTE_URL = "https://api.upstox.com/v3/market-quote/ltp"
_DIRECTORY_LIMIT = 96 * 1024 * 1024


class PilotError(RuntimeError):
    """Safe diagnostic without a provider body, credentials or quote data."""


@dataclass(frozen=True, slots=True)
class Pilot:
    """Current equity mappings in pilot order, with a separate index key."""

    equities: tuple[Stock, ...]
    benchmark: str

    @property
    def keys(self) -> tuple[str, ...]:
        return (*(stock.instrument_key for stock in self.equities), self.benchmark)


def resolve_pilot(records: list) -> Pilot:
    """Resolve only exact NSE equity series and the Nifty 50 price index."""
    if not isinstance(records, list):
        raise PilotError("Unexpected instrument directory format.")
    candidates = []
    matches = 0
    for row in records:
        if not isinstance(row, dict) or row.get("exchange") != "NSE":
            continue
        if row.get("segment") == "NSE_EQ" and row.get("instrument_type") == "EQ":
            symbol = row.get("trading_symbol")
            if isinstance(symbol, str) and symbol.strip().upper() in PILOT_SYMBOLS:
                candidates.append(row)
        elif (
            row.get("segment") == "NSE_INDEX"
            and row.get("instrument_type") == "INDEX"
            and row.get("instrument_key") == NIFTY_INDEX
        ):
            matches += 1

    if matches != 1:
        raise PilotError("Expected exactly one Nifty 50 price index.")
    try:
        stocks = parse_stocks(candidates)
    except ValueError:
        raise PilotError("Invalid or conflicting equity mappings.") from None
    if len(candidates) != len(PILOT_SYMBOLS) or set(stocks) != set(PILOT_SYMBOLS):
        raise PilotError("Expected one valid EQ row per pilot stock.")
    equities = tuple(stocks[symbol] for symbol in PILOT_SYMBOLS)
    if len({stock.instrument_key for stock in equities}) != len(equities):
        raise PilotError("Multiple symbols resolved to the same instrument key.")
    return Pilot(equities, NIFTY_INDEX)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _read(stream, limit: int) -> bytes:
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise PilotError("Response exceeds the pilot size limit.")
    return data


def _access_reason(response: bytes) -> str:
    """Allow only a provider code through, never free text or response headers."""
    try:
        error = json.loads(response)["errors"][0]
        code = error.get("errorCode") or error.get("error_code")
        if isinstance(code, str) and re.fullmatch(r"UDAPI[0-9]{4,8}", code):
            return code
    except (
        OSError,
        HTTPException,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        RecursionError,
    ):
        pass
    return "No recognized provider code"


def _get(request: Request, limit: int) -> bytes:
    try:
        with build_opener(_NoRedirect()).open(request, timeout=45) as response:
            if response.status != 200:
                raise PilotError("Unexpected HTTP response.")
            return _read(response, limit)
    except HTTPError as exc:
        with exc:
            if exc.code in (401, 403):
                reason = _access_reason(exc.read(16384))
                raise PilotError(f"Access denied (HTTP {exc.code}) | {reason}") from None
        if exc.code == 429:
            raise PilotError("Rate limited. Pause before another attempt.") from None
        raise PilotError(f"Request rejected (HTTP {exc.code}).") from None
    except (OSError, HTTPException, ValueError):
        raise PilotError("Network or TLS failure. Check the connection and try later.") from None


def fetch_pilot() -> Pilot:
    """Read public metadata without sending authorization or writing the directory."""
    raw = _get(Request(NSE_URL, method="GET"), _DIRECTORY_LIMIT)
    try:
        if raw.startswith(b"\x1f\x8b"):
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as source:
                raw = _read(source, _DIRECTORY_LIMIT)
        records = json.loads(raw)
    except (OSError, EOFError, ValueError, zlib.error, RecursionError):
        raise PilotError("Invalid public instrument directory.") from None
    return resolve_pilot(records)


def _quote_bytes(query: str, token: str) -> bytes:
    """Use a separate session for the fixed quote endpoint. Never retry a denial."""
    try:
        with requests.Session() as session:
            with session.get(
                f"{_QUOTE_URL}?{query}",
                headers={"Accept": "application/json", "Authorization": f"Bearer {token}"},
                auth=lambda request: request,  # Prevent netrc from overriding the bearer header.
                timeout=(8, 30),
                allow_redirects=False,
                stream=True,
            ) as response:
                code = response.status_code
                if code in (401, 403):
                    reason = _access_reason(next(response.iter_content(16384), b""))
                    raise PilotError(f"Access denied (HTTP {code}) | {reason}")
                if code == 429:
                    raise PilotError("Rate limited. Pause before another attempt.")
                if code != 200:
                    raise PilotError(f"Request rejected (HTTP {code}).")
                body = bytearray()
                for chunk in response.iter_content(8192):
                    body.extend(chunk)
                    if len(body) > 65536:
                        raise PilotError("Quote response exceeds the pilot size limit.")
                return bytes(body)
    except (requests.RequestException, OSError, ValueError):
        raise PilotError("Network or TLS failure. Check the connection and try later.") from None


def validate_token(token: str) -> None:
    """Reject invalid header input without echoing the supplied credential."""
    if (
        not token
        or not isinstance(token, str)
        or not token.isascii()
        or not token.isprintable()
        or " " in token
    ):
        raise PilotError("Enter the raw Analytics Token without spaces or a Bearer prefix.")


def check_quote_access(pilot: Pilot, *, token: str) -> None:
    """Issue one authenticated GET and verify four instrument keys without returning prices."""
    validate_token(token)
    query = urlencode({"instrument_key": ",".join(pilot.keys)}, quote_via=quote)
    raw = _quote_bytes(query, token)
    try:
        payload = json.loads(raw)
    except (ValueError, RecursionError):
        raise PilotError("Invalid quote response.") from None
    if not isinstance(payload, dict) or payload.get("status") != "success":
        raise PilotError("Provider did not confirm quote access.")
    data = payload.get("data")
    if not isinstance(data, dict) or len(data) != len(pilot.keys):
        raise PilotError("Expected four quote records.")
    pending = set(pilot.keys)
    for item in data.values():
        if not isinstance(item, dict):
            raise PilotError("Malformed quote record.")
        key = item.get("instrument_token")
        if not isinstance(key, str) or key not in pending:
            raise PilotError("Unexpected or duplicate quote identity.")
        pending.remove(key)
        price = item.get("last_price")
        if (
            type(price) not in (float, int)
            or price <= 0
            or (type(price) is float and not isfinite(price))
        ):
            raise PilotError("A quote has no valid last price.")
