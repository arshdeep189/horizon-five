"""Incremental refresh of a fixed equity universe and an aligned price index."""

import sqlite3
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Protocol

import pandas as pd

from horizon_five.data.benchmark import validate_benchmark
from horizon_five.data.catalog import _json
from horizon_five.data.snapshots import Snapshot, SnapshotSpec, _snapshot_transaction, load_snapshot
from horizon_five.data.storage import StorageError
from horizon_five.data.validation import OHLCV, _check_dates, _expected_keys, validate_panel


@dataclass(frozen=True, slots=True, eq=False)
class Window:
    """One inclusive, aligned provider response. None means retry count unavailable."""

    equities: pd.DataFrame = field(repr=False)
    benchmark: pd.DataFrame = field(repr=False)
    retries: int | None = None


class RangeProvider(Protocol):
    """The adapter owns pacing, authentication and any bounded retries."""

    def fetch_range(self, *, symbols: tuple[str, ...], start: date, end: date) -> Window:
        """Return only the requested sessions, with source and instrument identity."""
        ...


@dataclass(frozen=True, slots=True)
class Request:
    start: str
    end: str
    sessions: int
    retries: int | None


@dataclass(frozen=True, slots=True)
class SyncResult:
    """Counts distinguish new sessions from corrections to existing rows."""

    snapshot_id: str
    requests: tuple[Request, ...]
    added_sessions: int
    revised_equities: int
    revised_benchmark: int


def plan_ranges(
    sessions: pd.DatetimeIndex,
    cached: pd.DatetimeIndex,
    *,
    overlap: int = 3,
    reconcile: bool = False,
) -> tuple[pd.DatetimeIndex, ...]:
    """Group consecutive requested sessions by calendar year, never by weekday offsets."""
    if type(overlap) is not int or overlap < 0 or type(reconcile) is not bool:
        raise ValueError("Use nonnegative integer overlap and boolean reconcile")
    for days in (sessions, cached):
        _check_dates(days)
        if days.has_duplicates or not days.is_monotonic_increasing:
            raise ValueError("Expected strictly increasing session dates")
    if len(cached.difference(sessions)):
        raise ValueError("Refresh cannot remove cached sessions")
    wanted = ~sessions.isin(cached)
    if reconcile:
        wanted[:] = True
    elif overlap:
        wanted |= sessions.isin(cached[-overlap:])
    groups = []
    for i, selected in enumerate(wanted):
        if selected:
            if i == 0 or not wanted[i - 1] or sessions[i].year != sessions[i - 1].year:
                groups.append([])
            groups[-1].append(i)
    return tuple(sessions.take(group) for group in groups)


def _check_base(
    base: Snapshot, spec: SnapshotSpec, sessions: pd.DatetimeIndex, names: tuple[str, ...]
) -> None:
    old = base.manifest
    if (
        old["equities"]["spec"] != asdict(spec.panel)
        or old["benchmark"]["spec"] != spec.index_spec()
        or old["symbols"] != list(names)
        or old["terms_ref"] != spec.terms_ref
        or old["terms_reviewed_on"] != spec.terms_reviewed_on.isoformat()
    ):
        raise ValueError("Incompatible source, universe, basis or terms. Start a new series.")
    start, end = pd.Timestamp(old["query_start"]), pd.Timestamp(old["query_end"])
    if spec.query_start > start.date() or spec.query_end < end.date():
        raise ValueError("Refresh cannot narrow the query")
    prior = sessions[(sessions >= start) & (sessions <= end)]
    if not prior.equals(base.benchmark.index):
        raise ValueError("Schedule changed inside the cached query. Rebuild independently.")


def _fetch(
    provider: RangeProvider, spec: SnapshotSpec, dates: pd.DatetimeIndex, names: tuple[str, ...]
) -> Window:
    try:
        block = provider.fetch_range(symbols=names, start=dates[0].date(), end=dates[-1].date())
    except Exception:
        # Never forward a raw provider exception, response body or request headers.
        raise StorageError("Range request failed. No snapshot committed.") from None
    if not isinstance(block, Window) or (
        block.retries is not None and (type(block.retries) is not int or block.retries < 0)
    ):
        raise ValueError("Invalid range response")
    validate_panel(block.equities, sessions=dates, symbols=names)
    validate_benchmark(block.benchmark, dates)
    for frame, expected, required in (
        (block.equities, asdict(spec.panel), ("source", "is_synthetic")),
        (block.benchmark, spec.index_spec(), ("source", "is_synthetic", "instrument_key")),
    ):
        if not all(k in frame.attrs for k in required) or any(
            frame.attrs[k] != value for k, value in expected.items() if k in frame.attrs
        ):
            raise ValueError("Conflicting or missing range provenance")
        # A mixed int/float concat can round large integer prices before Parquet checks.
        for col in OHLCV[:-1]:
            if pd.api.types.is_integer_dtype(frame[col]) and (frame[col] > 2**53).any():
                raise ValueError("Integer price outside the exact float64 range")
    if (block.equities["volume"] > 2**63 - 1).any():
        raise ValueError("Volume outside the signed int64 range")
    return block


def _merge(old: pd.DataFrame | None, parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Only validated windows may replace matching dates. Never impute an absent row."""
    # Normalise validated share counts before mixing signed and unsigned batches.
    fresh = pd.concat([p.astype({"volume": "int64"}) if "volume" in p else p for p in parts])
    if old is None:
        return fresh
    retained = old.loc[~old.index.isin(fresh.index)]
    return pd.concat([retained, fresh]).sort_index()


def _changes(old: pd.DataFrame, new: pd.DataFrame) -> pd.Index:
    """Compare exact observations at old keys, including volume and intraday extremes."""
    return old.index[old.ne(new.loc[old.index]).any(axis=1)]


def _record_batch(
    db: sqlite3.Connection,
    result: SyncResult,
    stamp: str,
    base_id: str | None,
    overlap: int,
    reconcile: bool,
) -> None:
    db.execute("""
        CREATE TABLE IF NOT EXISTS sync_batches (
            snapshot_id TEXT NOT NULL,
            observed_at_utc TEXT NOT NULL,
            base_id TEXT REFERENCES snapshots(snapshot_id),
            overlap INTEGER NOT NULL CHECK(overlap >= 0),
            reconcile INTEGER NOT NULL CHECK(reconcile IN (0,1)),
            report_json TEXT NOT NULL,
            PRIMARY KEY(snapshot_id, observed_at_utc),
            FOREIGN KEY(snapshot_id, observed_at_utc)
                REFERENCES snapshot_observations(snapshot_id, observed_at_utc)
        )
    """)
    identity = (result.snapshot_id, stamp)
    details = (base_id, overlap, int(reconcile), _json(asdict(result)))
    db.execute(
        """INSERT INTO sync_batches VALUES (?, ?, ?, ?, ?, ?)
                  ON CONFLICT(snapshot_id,observed_at_utc) DO NOTHING""",
        (*identity, *details),
    )
    row = db.execute(
        """SELECT base_id, overlap, reconcile, report_json FROM sync_batches
                       WHERE snapshot_id=? AND observed_at_utc=?""",
        identity,
    ).fetchone()
    if row != details:
        raise StorageError("Conflicting sync history at this receipt time")


def sync_snapshot(
    root: Path,
    provider: RangeProvider,
    *,
    spec: SnapshotSpec,
    sessions: pd.DatetimeIndex,
    symbols: Sequence[str],
    base_id: str | None = None,
    overlap: int = 3,
    reconcile: bool = False,
    observed_at: datetime | None = None,
) -> SyncResult:
    """Refresh an explicit base or bootstrap an archive. Supply observed_at for test clocks."""
    _expected_keys(sessions, symbols)
    names = tuple(sorted(symbols))
    if not spec.query_start <= sessions[0].date() <= sessions[-1].date() <= spec.query_end:
        raise ValueError("Schedule outside requested dates")
    if observed_at is not None and (
        type(observed_at) is not datetime or observed_at.utcoffset() is None
    ):
        raise ValueError("Expected an aware receipt time")
    base = None if base_id is None else load_snapshot(root, base_id)
    cached = sessions[:0]
    if base is not None:
        _check_base(base, spec, sessions, names)
        cached = base.benchmark.index
        if observed_at is not None and observed_at < datetime.fromisoformat(
            base.observations_utc[0]
        ):
            raise ValueError("Receipt predates the base snapshot")
    groups = plan_ranges(sessions, cached, overlap=overlap, reconcile=reconcile)
    if not groups:
        # No source read means no observation. The base retains its original query bounds.
        return SyncResult(base.snapshot_id, (), 0, 0, 0)
    blocks = [_fetch(provider, spec, dates, names) for dates in groups]
    stamp = datetime.now(UTC) if observed_at is None else observed_at
    requests = tuple(
        Request(
            dates[0].date().isoformat(), dates[-1].date().isoformat(), len(dates), block.retries
        )
        for dates, block in zip(groups, blocks, strict=True)
    )
    stocks = _merge(base.equities if base else None, [b.equities for b in blocks])
    index = _merge(base.benchmark if base else None, [b.benchmark for b in blocks])
    with _snapshot_transaction(
        root,
        stocks,
        index,
        spec=spec,
        sessions=sessions,
        symbols=names,
        observed_at=stamp,
        parent_id=base_id,
    ) as (db, key, utc):
        result = SyncResult(
            key,
            requests,
            len(sessions) - len(cached),
            len(_changes(base.equities, stocks)) if base else 0,
            len(_changes(base.benchmark, index)) if base else 0,
        )
        _record_batch(db, result, utc, base_id, overlap, reconcile)
        return result
