"""Single-month Upstox daily bar pilot. No cache or price adjustments."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from time import perf_counter

import pandas as pd
from quantlens.data.upstox import (
    UpstoxBlocked,
    UpstoxError,
    UpstoxUnavailable,
    fetch_daily_candles,
)

from horizon_five.data.upstox import Pilot, PilotError, validate_token
from horizon_five.data.validation import PanelError, validate_panel

START = date(2023, 1, 1)
END = date(2023, 1, 31)
SYMBOLS = ("TCS",)
_TCS_KEY = "NSE_EQ|INE467B01029"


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
        if keys != [_TCS_KEY]:
            raise PilotError("TCS mapping disagrees with the historical ISIN check.")

        token = self.read_token()
        validate_token(token)
        before = perf_counter()
        try:
            frame = fetch_daily_candles(_TCS_KEY, START, END, access_token=token)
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
        bars = frame.assign(symbol="TCS").set_index("symbol", append=True)
        sessions = january_sessions()
        try:
            quality = validate_panel(bars, sessions=sessions, symbols=SYMBOLS)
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
            instrument_key=_TCS_KEY,
            requested_start=START.isoformat(),
            requested_end=END.isoformat(),
            fetched_at_utc=fetched.isoformat(),
            fetch_seconds=elapsed,
            calendar="NSE/CMTR/54757 (January 2023 only)",
            expected_sessions=len(sessions),
            zero_volume_rows=quality.zero_volume_rows,
            price_basis="unverified",
            volume_basis="unverified",
        )
        return bars
