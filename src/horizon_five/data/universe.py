"""Frozen candidate universe and outcome-blind, per-session synthetic eligibility."""

from dataclasses import dataclass, field
from datetime import date, datetime
from fractions import Fraction
from hashlib import sha256
from statistics import median
from types import MappingProxyType

import pandas as pd

from horizon_five.data.adjustments import Book, adjust_history
from horizon_five.data.calendar import CALENDAR_ID, forecast_cutoff, sessions
from horizon_five.data.catalog import _json
from horizon_five.data.upstox import PILOT_SYMBOLS
from horizon_five.data.validation import PanelError

# Research groups, not dated exchange classifications or index membership.
GROUPS = MappingProxyType(
    {
        "technology": ("TCS", "INFY"),
        "banking": ("ICICIBANK", "HDFCBANK"),
        "consumer staples": ("ITC", "HINDUNILVR"),
        "energy": ("RELIANCE", "ONGC"),
        "autos": ("MARUTI", "M&M"),
        "pharmaceuticals": ("SUNPHARMA", "DRREDDY"),
    }
)
CANDIDATES = tuple(name for pair in GROUPS.values() for name in pair)
WINDOW = 60
MIN_INR = 100_000_000
POLICY_ID = sha256(
    _json(
        {
            "version": "phase6c-v1",
            "calendar": CALENDAR_ID,
            "groups": dict(GROUPS),
            "pilot": PILOT_SYMBOLS,
            "lookback_including_signal": WINDOW,
            "median_raw_close_x_shares_min_inr": MIN_INR,
        }
    ).encode()
).hexdigest()


@dataclass(frozen=True, slots=True)
class Decision:
    """Eligibility concerns a single prediction date. It is never a trading signal."""

    symbol: str
    day: date
    reasons: tuple[str, ...]
    median_inr: Fraction | None = field(default=None, repr=False)
    policy_id: str = field(default=POLICY_ID, init=False)

    @property
    def status(self) -> str:
        if not self.reasons:
            return "ELIGIBLE"
        return "EXCLUDE" if self.reasons == ("LOW_LIQUIDITY",) else "HOLD"


def history_reasons(count: int) -> tuple[str, ...]:
    """A short window is a data limitation, never evidence of low liquidity."""
    return ("SHORT_HISTORY",) if count < WINDOW else ()


def screen_synthetic(
    bars: pd.DataFrame,
    *,
    symbol: str,
    day: date,
    identities: pd.Series,
    available_at: datetime,
    book: Book,
) -> Decision:
    """Check a single fictional equity on the actual 2023 session clock.

    Supply an as-of panel, a date-indexed identity history for this symbol and a
    single-symbol action book. available_at covers both observations and identities.
    Never use a future endpoint or an observed-row shift to select forecasts.
    """

    decision, _ = prepare_synthetic(
        bars, symbol=symbol, day=day, identities=identities, available_at=available_at, book=book
    )
    return decision


def prepare_synthetic(
    bars: pd.DataFrame,
    *,
    symbol: str,
    day: date,
    identities: pd.Series,
    available_at: datetime,
    book: Book,
) -> tuple[Decision, pd.DataFrame | None]:
    """Return the existing decision and its exact as-of history only when eligible."""

    def hold(code: str) -> tuple[Decision, None]:
        return Decision(symbol, day, (code,)), None

    if (
        not isinstance(symbol, str)
        or not symbol.strip()
        or symbol.strip() != symbol
        or symbol.upper() in (*CANDIDATES, "MARKET", "NIFTY 50")
        or bars.attrs.get("is_synthetic") is not True
    ):
        raise ValueError("Only explicitly synthetic equities are accepted")
    if book.symbols != (symbol,):
        return hold("BOOK_MISMATCH")
    try:
        forecast_cutoff(day)
    except ValueError:
        return hold("NO_FORECAST_CLOCK")
    days = sessions(date(2023, 1, 1), day)[-WINDOW:]
    if reasons := history_reasons(len(days)):
        return Decision(symbol, day, reasons), None
    if (
        not isinstance(identities.index, pd.DatetimeIndex)
        or identities.index.tz is not None
        or identities.name != symbol
    ):
        return hold("IDENTITY_UNKNOWN")
    ids = identities.loc[identities.index.isin(days)]
    if not ids.index.equals(days) or any(
        not isinstance(x, str) or not x.strip() or x != x.strip() for x in ids
    ):
        return hold("IDENTITY_UNKNOWN")
    if ids.nunique() != 1:
        return hold("IDENTITY_CHANGE")
    if not isinstance(bars.index, pd.MultiIndex) or list(bars.index.names) != ["date", "symbol"]:
        return hold("INVALID_INDEX")
    stock = bars.loc[bars.index.get_level_values("symbol") == symbol]
    try:
        # Reuse the existing guards for coverage, units, event timing and raw validity.
        comparable = adjust_history(
            stock, start=days[0].date(), through=day, available_at=available_at, book=book
        )
    except PanelError as exc:
        return hold(f"PANEL_{exc.code.upper()}")
    except ValueError:
        return hold("UNVERIFIED_INPUT")
    # Products are invariant under share-unit changes. Compare exact raw products
    # to avoid integer overflow or threshold changes from restatement rounding.
    window = stock.loc[comparable.index]
    typical = median(
        Fraction(str(price)) * int(volume)
        for price, volume in zip(window["close"], window["volume"], strict=True)
    )
    reasons = () if typical >= MIN_INR else ("LOW_LIQUIDITY",)
    return Decision(symbol, day, reasons, typical), None if reasons else comparable
