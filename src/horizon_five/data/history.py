"""Single-month Upstox daily bar pilot. No cache or price adjustments."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from time import perf_counter

import pandas as pd
from quantlens.data.upstox import (
    NIFTY_INDEX,
    UpstoxBlocked,
    UpstoxError,
    UpstoxUnavailable,
    fetch_daily_candles,
)

from horizon_five.data.sync import Window
from horizon_five.data.upstox import Pilot, PilotError, validate_token
from horizon_five.data.validation import PanelError, validate_panel

PILOT_CALENDAR = "NSE/CMTR/54757 (January 2023 only)"
START = date(2023, 1, 1)
END = date(2023, 1, 31)
SYMBOLS = ("TCS",)
# January identity cross-checks and limitations are in docs/acquisition-pilot.md.
_EQUITY_KEYS = {
    "TCS": "NSE_EQ|INE467B01029",
    "ICICIBANK": "NSE_EQ|INE090A01021",
    "RELIANCE": "NSE_EQ|INE002A01018",
}
_INDEX = "Nifty 50"
_KEYS = {**_EQUITY_KEYS, _INDEX: NIFTY_INDEX}


def january_sessions() -> pd.DatetimeIndex:
    """January 2023 NSE equities only. See NSE/CMTR/54757 and docs/tcs-history.md."""
    return pd.bdate_range(START, END, name="date").drop(pd.Timestamp("2023-01-26"))


@dataclass(frozen=True, slots=True)
class TcsPilotProvider:
    """DailyBarProvider limited to the approved development window and one security."""

    pilot: Pilot
    read_token: Callable[[], str] = field(repr=False)

    def fetch(self, *, symbols: tuple[str, ...], start: date, end: date) -> pd.DataFrame:
        """Check identity before prompting and return only a calendar-checked panel."""
        if (symbols, start, end) != (SYMBOLS, START, END):
            raise PilotError("History pilot permits TCS for January 2023 only.")
        keys = [s.instrument_key for s in self.pilot.equities if s.symbol == "TCS"]
        if keys != [_EQUITY_KEYS["TCS"]]:
            raise PilotError("TCS mapping disagrees with the historical ISIN check.")

        token = self.read_token()
        validate_token(token)
        return _fetch_window("TCS", token, START, END)


def _fetch_window(symbol: str, token: str, start: date, end: date) -> pd.DataFrame:
    """Read a pre-authorized instrument window, preserving all provider values."""
    if symbol not in _KEYS or not START <= start <= end <= END:
        raise PilotError("Outside the January pilot scope.")
    before = perf_counter()
    try:
        frame = fetch_daily_candles(_KEYS[symbol], start, end, access_token=token)
    except UpstoxBlocked as exc:
        # Translate known QuantLens 1.1.0 diagnostics without forwarding free text.
        reason = "History request blocked."
        if str(exc).startswith("Access denied"):
            reason = "History access denied. Check the token and permissions."
        elif str(exc).startswith(("Upstox rate limit", "Upstox requested a pause")):
            reason = "History rate limited or paused. Wait before retrying."
        elif str(exc).startswith("Secure connection"):
            reason = "History TLS check failed. Keep certificate verification enabled."
        raise PilotError(reason) from None
    except UpstoxUnavailable:
        raise PilotError("History temporarily unavailable. Try again later.") from None
    except (UpstoxError, ValueError, OverflowError):
        raise PilotError("History response failed HTTP or candle validation.") from None
    elapsed = perf_counter() - before
    fetched = datetime.now(UTC)
    bars = frame.assign(symbol=symbol).set_index("symbol", append=True)
    calendar = january_sessions()
    sessions = calendar[(calendar >= pd.Timestamp(start)) & (calendar <= pd.Timestamp(end))]
    try:
        quality = validate_panel(bars, sessions=sessions, symbols=(symbol,))
    except PanelError as exc:
        if exc.code in {"missing", "unexpected"}:
            dates = bars.index.get_level_values("date")
            missing = len(sessions.difference(dates))
            extra = len(dates.difference(sessions))
            raise PilotError(
                f"Calendar mismatch | missing {missing} | unexpected {extra}"
            ) from None
        raise PilotError(f"History panel rejected | {exc.code}") from None

    bars.attrs.update(
        source="upstox.v3.historical-candle",
        is_synthetic=False,
        instrument_key=_KEYS[symbol],
        requested_start=start.isoformat(),
        requested_end=end.isoformat(),
        fetched_at_utc=fetched.isoformat(),
        fetch_seconds=elapsed,
        calendar=PILOT_CALENDAR,
        expected_sessions=len(sessions),
        zero_volume_rows=quality.zero_volume_rows,
        price_basis="unverified",
        volume_basis="unverified",
    )
    return bars


@dataclass(frozen=True, slots=True, eq=False)
class PilotHistory:
    """Return both validated frames together. Keep observations out of repr and logs."""

    equities: pd.DataFrame = field(repr=False)
    benchmark: pd.DataFrame = field(repr=False)
    fetch_seconds: float


def _read_leg(symbol: str, token: str, start: date = START, end: date = END) -> pd.DataFrame:
    """Label failures with the planned request, never the provider's payload."""
    try:
        bars = _fetch_window(symbol, token, start, end)
    except PilotError as exc:
        raise PilotError(f"{symbol} | {start} to {end} | {exc}") from None
    if symbol != _INDEX and bars.attrs["zero_volume_rows"]:
        raise PilotError(f"{symbol} | Review zero equity volume before proceeding.")
    return bars


def _check_pilot(pilot: Pilot) -> None:
    keys = {stock.symbol: stock.instrument_key for stock in pilot.equities}
    if len(pilot.equities) != len(_EQUITY_KEYS) or keys != _EQUITY_KEYS:
        raise PilotError("Equity mappings disagree with the January pilot.")
    if pilot.benchmark != NIFTY_INDEX:
        raise PilotError("Expected the Nifty 50 price index.")


@dataclass(frozen=True, slots=True)
class PilotRangeProvider:
    """Private sync adapter restricted to the existing three stocks and January 2023."""

    pilot: Pilot
    read_token: Callable[[], str] = field(repr=False)

    def fetch_range(self, *, symbols: tuple[str, ...], start: date, end: date) -> Window:
        _check_pilot(self.pilot)
        if (
            tuple(sorted(_EQUITY_KEYS)) != tuple(sorted(symbols))
            or not START <= start <= end <= END
        ):
            raise PilotError("Outside the January pilot scope.")
        token = self.read_token()
        validate_token(token)
        panels = [_read_leg(name, token, start, end) for name in _EQUITY_KEYS]
        index = _read_leg(_INDEX, token, start, end).droplevel("symbol").drop(columns="volume")
        index.attrs.update(kind="price_index", volume_basis="excluded")
        bars = pd.concat(panels).sort_index()
        bars.attrs = {
            k: panels[0].attrs[k]
            for k in ("source", "is_synthetic", "price_basis", "volume_basis", "calendar")
        }
        # QuantLens owns the HTTP retry policy and does not expose its attempt count.
        return Window(bars, index, retries=None)


def fetch_pilot_history(pilot: Pilot, *, read_token: Callable[[], str]) -> PilotHistory:
    """Audit one fixed panel and a two-part read of TCS. Discard partial batches."""
    _check_pilot(pilot)
    token = read_token()
    validate_token(token)
    before = perf_counter()
    frames = {symbol: _read_leg(symbol, token) for symbol in _EQUITY_KEYS}
    benchmark = _read_leg(_INDEX, token).droplevel("symbol").drop(columns="volume")
    benchmark.attrs.update(kind="price_index", volume_basis="excluded")

    # Check the assembled keys before any join can discard unmatched dates.
    equities = pd.concat(frames.values()).sort_index()
    sessions = january_sessions()
    try:
        validate_panel(equities, sessions=sessions, symbols=tuple(_EQUITY_KEYS))
    except PanelError as exc:
        raise PilotError(f"Combined equity panel rejected | {exc.code}") from None
    if not benchmark.index.equals(sessions):
        raise PilotError("Benchmark dates do not match the equity calendar.")

    # Inclusive calendar partitions. Both sides of the boundary are trading days.
    left = _read_leg("TCS", token, START, date(2023, 1, 16))
    right = _read_leg("TCS", token, date(2023, 1, 17), END)
    stitched = pd.concat([left, right])
    full = frames["TCS"]
    if not stitched.index.equals(full.index) or not stitched.eq(full).all().all():
        raise PilotError("TCS | Partition mismatch. Investigate before accepting history.")

    equities.attrs = {
        "source": full.attrs["source"],
        "is_synthetic": False,
        "price_basis": "unverified",
        "volume_basis": "unverified",
        "instruments": {symbol: dict(frame.attrs) for symbol, frame in frames.items()},
        "partition_check": (dict(left.attrs), dict(right.attrs)),
    }
    return PilotHistory(equities, benchmark, perf_counter() - before)
