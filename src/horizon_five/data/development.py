"""A separate, unadjusted-by-us archive for the first half of 2023. No model adapter."""

from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
from quantlens.data.upstox import NIFTY_INDEX, UpstoxBlocked, UpstoxError, fetch_daily_candles

from horizon_five.data.benchmark import validate_benchmark
from horizon_five.data.calendar import CALENDAR_ID, sessions
from horizon_five.data.catalog import PanelSpec
from horizon_five.data.history import _EQUITY_KEYS, START, _check_pilot, january_sessions
from horizon_five.data.readiness import audited_head
from horizon_five.data.snapshots import Snapshot, SnapshotSpec, save_snapshot
from horizon_five.data.upstox import PILOT_SYMBOLS, Pilot, PilotError, validate_token
from horizon_five.data.validation import PanelError, validate_panel

END = date(2023, 6, 30)
SPEC = SnapshotSpec(
    panel=PanelSpec(
        source="upstox.v3.historical-candle",
        is_synthetic=False,
        calendar=CALENDAR_ID,
        universe="nse-eq-h1-2023-tcs-icicibank-reliance-v1",
        actions="unverified",
        price_basis="unverified",
        volume_basis="unverified",
    ),
    benchmark_key=NIFTY_INDEX,
    benchmark_basis="unverified",
    query_start=START,
    query_end=END,
    terms_ref="upstox-api-usage-policy",
    terms_reviewed_on=date(2026, 12, 28),
)


def _candles(key: str, days: pd.DatetimeIndex, token: str) -> pd.DataFrame:
    """Use QuantLens pacing, error classes and strict IST daily parser. Never log bodies."""
    try:
        return fetch_daily_candles(key, days[0].date(), days[-1].date(), access_token=token)
    except UpstoxBlocked:
        raise PilotError("Upstox blocked the request. Check access, TLS or rate limits.") from None
    except (UpstoxError, ValueError, OverflowError):
        raise PilotError("History unavailable or malformed. Check provider coverage.") from None


def _equity(symbol: str, key: str, days: pd.DatetimeIndex, token: str) -> pd.DataFrame:
    bars = _candles(key, days, token).assign(symbol=symbol).set_index("symbol", append=True)
    try:
        report = validate_panel(bars, sessions=days, symbols=(symbol,))
    except PanelError as exc:
        raise PilotError(f"{symbol} | Daily panel rejected | {exc.code}") from None
    if report.zero_volume_rows:
        raise PilotError(f"{symbol} | Zero share volume requires review.")
    return bars


def replay(root: Path) -> Snapshot:
    """Reject valid archives from other studies as well as corrupted local files."""
    state = audited_head(root)
    meta = state.manifest
    if (
        meta["equities"]["spec"] != asdict(SPEC.panel)
        or meta["benchmark"]["spec"] != SPEC.index_spec()
        or meta["terms_ref"] != SPEC.terms_ref
        or meta["terms_reviewed_on"] != SPEC.terms_reviewed_on.isoformat()
        or meta["symbols"] != sorted(PILOT_SYMBOLS)
        or meta["query_start"] != START.isoformat()
        or meta["query_end"] != END.isoformat()
    ):
        raise PilotError("Unexpected H1 archive scope or basis.")
    days = sessions(START, END)
    validate_benchmark(state.benchmark, days)
    if validate_panel(state.equities, sessions=days, symbols=PILOT_SYMBOLS).zero_volume_rows:
        raise PilotError("Zero volume in archived equity panel.")
    return state


def acquire(root: Path, pilot: Pilot, *, token: str) -> Snapshot:
    """Bootstrap an empty archive only. Validate all four legs before publication."""
    if (
        root.parent.is_symlink()
        or root.parent.is_junction()
        or root.is_symlink()
        or root.is_junction()
        or (root.exists() and any(root.iterdir()))
    ):
        raise PilotError("Expected a new, direct H1 archive path.")
    _check_pilot(pilot)
    validate_token(token)
    days = sessions(START, END)
    panels = [_equity(symbol, _EQUITY_KEYS[symbol], days, token) for symbol in PILOT_SYMBOLS]
    bars = pd.concat(panels).sort_index()
    bars.attrs = asdict(SPEC.panel)
    validate_panel(bars, sessions=days, symbols=PILOT_SYMBOLS)
    benchmark = _candles(NIFTY_INDEX, days, token).drop(columns="volume")
    benchmark.attrs = SPEC.index_spec()
    try:
        validate_benchmark(benchmark, days)
    except ValueError:
        raise PilotError("Nifty 50 | Check calendar coverage and OHLC integrity.") from None
    root.mkdir(parents=True, exist_ok=True)
    save_snapshot(
        root,
        bars,
        benchmark,
        spec=SPEC,
        sessions=days,
        symbols=PILOT_SYMBOLS,
        observed_at=datetime.now(UTC),
    )
    return replay(root)


def compare_january(state: Snapshot, january: Snapshot) -> tuple[int, int]:
    """Count revised stock and index rows without modifying either snapshot."""
    days = january_sessions()
    validate_panel(january.equities, sessions=days, symbols=PILOT_SYMBOLS)
    validate_benchmark(january.benchmark, days)

    def revisions(old: pd.DataFrame, new: pd.DataFrame) -> int:
        return int(old.ne(new.loc[old.index]).any(axis=1).sum())

    return revisions(january.equities, state.equities), revisions(
        january.benchmark, state.benchmark
    )
