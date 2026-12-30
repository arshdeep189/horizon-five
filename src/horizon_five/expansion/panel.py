"""Align raw generator output without imputing gaps or rescaling native shares."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from horizon_five.data.calendar import IST
from horizon_five.data.market import BENCHMARK, SyntheticMarket
from horizon_five.data.universe import WINDOW
from horizon_five.data.validation import validate_panel
from horizon_five.expansion.clock import FIRST, POLICY, SCHEMA, SYMBOLS, UNIVERSE, Clock, grid
from horizon_five.features import FEATURES, FeatureBatch, _compute

# A per-decision evidence hold describes the whole as-of review for that key.
HOLDS = ("MISSING_EVIDENCE", "IDENTITY_CHANGE", "UNRESOLVED_ACTIONS")


def _receipts(
    observed: pd.Index, full: pd.Index, closes: pd.DatetimeIndex, supplied: pd.Series | None
) -> pd.Series:
    stamps = pd.Series(closes, index=full)
    if supplied is None:
        return (stamps.loc[observed] + pd.Timedelta(minutes=15)).reindex(full)
    if (
        not isinstance(supplied, pd.Series)
        or not supplied.index.equals(observed)
        or not isinstance(supplied.dtype, pd.DatetimeTZDtype)
        or supplied.isna().any()
        or (supplied < stamps.loc[observed]).any()
    ):
        raise ValueError("Require one aligned, timezone-aware receipt at or after each close")
    return supplied.dt.tz_convert(IST).reindex(full)


def _available(stamps: pd.Series, width: int, cutoffs: pd.DatetimeIndex) -> np.ndarray:
    """Check every timestamp to nanosecond precision, including late prior receipts."""
    values = pd.DatetimeIndex(stamps).as_unit("ns").asi8.reshape(len(cutoffs), -1)
    windows = sliding_window_view(values, width, axis=0)[WINDOW - width :]
    deadline = cutoffs.as_unit("ns").asi8[FIRST:, None, None]
    return ((windows != pd.NaT.value) & (windows <= deadline)).all(axis=-1)


def _validate(clock: Clock, path: SyntheticMarket, gaps: bool) -> pd.MultiIndex:
    bars, index = path.bars, path.benchmark
    dates = clock.dates
    expected = pd.MultiIndex.from_product([dates, SYMBOLS], names=["date", "symbol"])
    if (
        type(gaps) is not bool
        or path.sectors != UNIVERSE
        or any(x.attrs.get("is_synthetic") is not True for x in (bars, index))
        or type(bars.attrs.get("seed")) is not int
        or bars.attrs["seed"] != index.attrs.get("seed")
        or any(
            "adjusted_through" in x.attrs or x.attrs.get("price_basis", "raw") != "raw"
            for x in (bars, index)
        )
        or bars.attrs.get("volume_basis", "raw") != "raw"
    ):
        raise ValueError("Require matching raw synthetic inputs and the fixed fictional universe")
    if (
        index.name != BENCHMARK
        or index.dtype.kind not in "fiu"
        or not index.index.is_unique
        or not index.index.is_monotonic_increasing
        or not index.index.isin(dates).all()
        or (not gaps and not index.index.equals(dates))
        or not np.isfinite(index.to_numpy(dtype=float, na_value=np.nan)).all()
        or (index <= 0).any()
    ):
        raise ValueError("Invalid synthetic benchmark or schedule")
    if not gaps:
        validate_panel(bars, sessions=dates, symbols=SYMBOLS)
    else:
        # Only whole missing observations are allowed. Never relax the OHLCV rules.
        keys = bars.index
        if (
            not isinstance(keys, pd.MultiIndex)
            or keys.names != expected.names
            or not keys.is_unique
            or not keys.is_monotonic_increasing
            or bars.empty
            or not keys.isin(expected).all()
        ):
            raise ValueError("Invalid stock keys in outage fixture")
        for symbol, part in bars.groupby(level="symbol", observed=True):
            validate_panel(part, sessions=part.index.get_level_values("date"), symbols=(symbol,))
    return expected


@dataclass(frozen=True, slots=True)
class Panel:
    """Validated synthetic inputs. Store raw values separately from decision metadata."""

    clock: Clock
    seed: int
    bars: pd.DataFrame
    benchmark: pd.Series
    receipts: pd.Series
    market_receipts: pd.Series
    eligibility: pd.Series

    def reference(self, position: int) -> FeatureBatch:
        """Slow single-date reference for parity tests. Expose only eligible trailing rows."""
        if type(position) is not int or not FIRST <= position < self.clock.size:
            raise ValueError("Position outside the feature schedule")
        audit = self.eligibility.loc[position:position].copy()
        ready = audit.index[audit.eq("READY")]
        market = self.benchmark.iloc[position - 20 : position + 1].to_numpy(dtype=float)
        rows = []
        history = self.bars.loc[position - FIRST : position]
        for _, symbol in ready:
            window = history.xs(symbol, level="symbol")
            rows.append(_compute(window, market))
        x = pd.DataFrame(rows, index=ready, columns=FEATURES, dtype=float)
        x.attrs.update(
            calendar=self.clock.identifier,
            policy=POLICY,
            schema=SCHEMA,
            role="features",
            is_synthetic=True,
            lookback=WINDOW,
            cutoff=self.clock.cutoffs[position].isoformat(),
        )
        return FeatureBatch(x, audit)


def prepare_panel(
    clock: Clock,
    path: SyntheticMarket,
    *,
    allow_gaps: bool = False,
    receipts: pd.Series | None = None,
    market_receipts: pd.Series | None = None,
    holds: Mapping[tuple[int, str], str] | None = None,
) -> Panel:
    """Build the scheduled grid. A missing or late receipt cannot qualify as available."""
    expected = _validate(clock, path, allow_gaps)
    raw, index = path.bars, path.benchmark
    closes, cutoffs = clock.closes, clock.cutoffs
    received = _receipts(raw.index, expected, closes.repeat(len(SYMBOLS)), receipts)
    market_at = _receipts(index.index, clock.dates, closes, market_receipts)
    bars = raw.reindex(expected).copy()
    benchmark = index.reindex(clock.dates).copy()
    keys = grid(0, clock.size)
    bars.index = received.index = keys
    benchmark.index = market_at.index = pd.RangeIndex(clock.size, name="position")
    live = _available(received, WINDOW, cutoffs)
    market_live = _available(market_at, 21, cutoffs)
    zero = bars.volume.eq(0).fillna(False).to_numpy(dtype=bool).reshape(clock.size, -1)
    zero_window = sliding_window_view(zero, WINDOW, axis=0).any(axis=-1)
    reasons = np.select(
        [~live, zero_window, ~market_live],
        ["HISTORY_UNAVAILABLE", "ZERO_VOLUME", "MARKET_UNAVAILABLE"],
        default="READY",
    )
    audit = pd.Series(
        reasons.ravel(), index=grid(FIRST, clock.size), name="eligibility", dtype="string"
    )
    for (position, symbol), reason in (holds or {}).items():
        if (
            type(position) is not int
            or not FIRST <= position < clock.size
            or symbol not in SYMBOLS
            or reason not in HOLDS
        ):
            raise ValueError("Unknown decision or evidence reason")
        audit.at[(position, symbol)] = reason
    return Panel(clock, raw.attrs["seed"], bars, benchmark, received, market_at, audit)
