"""Reproducible equity and price-index snapshots with an immutable JSON manifest."""

import json
import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path

import pandas as pd

from horizon_five.data.benchmark import read_benchmark, store_benchmark, validate_benchmark
from horizon_five.data.catalog import PanelSpec, _json
from horizon_five.data.storage import StorageError, _panel_transaction, load_panel


@dataclass(frozen=True, slots=True)
class SnapshotSpec:
    """A single source, calendar and inclusive query window for both objects."""

    panel: PanelSpec
    benchmark_key: str
    benchmark_basis: str
    query_start: date
    query_end: date
    terms_ref: str
    terms_reviewed_on: date

    def __post_init__(self) -> None:
        for value in (self.benchmark_key, self.benchmark_basis, self.terms_ref):
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError("Expected nonempty, trimmed snapshot identifiers")
        if any(
            type(d) is not date for d in (self.query_start, self.query_end, self.terms_reviewed_on)
        ):
            raise ValueError("Use date values for bounds and terms review")
        if self.query_start > self.query_end:
            raise ValueError("Reversed query range")

    def index_spec(self) -> dict:
        return {
            "format": "horizon-five/price-index-ohlc/v1",
            "source": self.panel.source,
            "calendar": self.panel.calendar,
            "is_synthetic": self.panel.is_synthetic,
            "instrument_key": self.benchmark_key,
            "price_basis": self.benchmark_basis,
            "kind": "price_index",
            "volume_basis": "excluded",
        }


@dataclass(frozen=True, slots=True, eq=False)
class Snapshot:
    """A verified local replay. Neither raw frame is printed in the representation."""

    snapshot_id: str
    manifest: dict = field(repr=False)
    observations_utc: tuple[str, ...]
    equities: pd.DataFrame = field(repr=False)
    benchmark: pd.DataFrame = field(repr=False)


def _schema(db: sqlite3.Connection) -> None:
    # Individual statements keep the existing SQLite transaction open.
    db.execute("""
        CREATE TABLE IF NOT EXISTS benchmark_files (
            version_id TEXT PRIMARY KEY NOT NULL,
            file_sha256 TEXT NOT NULL CHECK(length(file_sha256) = 64)
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS snapshots (
            snapshot_id TEXT PRIMARY KEY NOT NULL,
            manifest_json TEXT NOT NULL,
            equity_id TEXT NOT NULL REFERENCES panel_files(version_id),
            benchmark_id TEXT NOT NULL REFERENCES benchmark_files(version_id),
            parent_id TEXT REFERENCES snapshots(snapshot_id)
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS snapshot_observations (
            snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id),
            observed_at_utc TEXT NOT NULL,
            PRIMARY KEY (snapshot_id, observed_at_utc)
        )
    """)


def _digest(body: str) -> str:
    return sha256(body.encode("utf-8")).hexdigest()


def _record(db: sqlite3.Connection, key: str) -> tuple[dict, tuple[str, ...]]:
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Expected a full lowercase snapshot ID")
    row = db.execute(
        """SELECT manifest_json, equity_id, benchmark_id, parent_id
           FROM snapshots WHERE snapshot_id = ?""",
        (key,),
    ).fetchone()
    if row is None:
        raise StorageError("Unknown snapshot ID")
    body, equity_id, benchmark_id, parent = row
    if _digest(body) != key:
        raise StorageError("Snapshot manifest checksum mismatch")
    manifest = json.loads(body)
    if (equity_id, benchmark_id, parent) != (
        manifest["equities"]["version_id"],
        manifest["benchmark"]["version_id"],
        manifest["parent_id"],
    ):
        raise StorageError("Snapshot links disagree with the manifest")
    observations = tuple(
        r[0]
        for r in db.execute(
            """SELECT observed_at_utc FROM snapshot_observations
           WHERE snapshot_id = ? ORDER BY observed_at_utc""",
            (key,),
        )
    )
    if not observations:
        raise StorageError("Missing snapshot observation history")
    return manifest, observations


def _check_parent(
    db: sqlite3.Connection, parent: str | None, spec: SnapshotSpec, stamp: str
) -> dict | None:
    if parent is None:
        return None
    previous, observations = _record(db, parent)
    prev = previous["equities"]["spec"]
    if (prev["source"], prev["is_synthetic"], previous["benchmark"]["spec"]["instrument_key"]) != (
        spec.panel.source,
        spec.panel.is_synthetic,
        spec.benchmark_key,
    ):
        raise ValueError("Parent belongs to another source or benchmark")
    if stamp < observations[0]:
        raise ValueError("Observation predates its parent")
    return previous


def save_snapshot(
    root: Path,
    equities: pd.DataFrame,
    benchmark: pd.DataFrame,
    *,
    spec: SnapshotSpec,
    sessions: pd.DatetimeIndex,
    symbols: Sequence[str],
    observed_at: datetime,
    parent_id: str | None = None,
) -> str:
    """Commit one aligned snapshot. Identical refreshes reuse the current parent."""
    with _snapshot_transaction(
        root,
        equities,
        benchmark,
        spec=spec,
        sessions=sessions,
        symbols=symbols,
        observed_at=observed_at,
        parent_id=parent_id,
    ) as (_, key, _):
        return key


@contextmanager
def _snapshot_transaction(
    root: Path,
    equities: pd.DataFrame,
    benchmark: pd.DataFrame,
    *,
    spec: SnapshotSpec,
    sessions: pd.DatetimeIndex,
    symbols: Sequence[str],
    observed_at: datetime,
    parent_id: str | None = None,
) -> Iterator[tuple[sqlite3.Connection, str, str]]:
    """Keep the snapshot and its optional synchronization record in one transaction."""
    if (
        sessions.empty
        or not spec.query_start <= sessions[0].date() <= sessions[-1].date() <= spec.query_end
    ):
        raise ValueError("Session range outside the declared query")
    validate_benchmark(benchmark, sessions)
    index_spec = spec.index_spec()
    for key, value in index_spec.items():
        if key in benchmark.attrs and benchmark.attrs[key] != value:
            raise ValueError(f"Conflicting benchmark metadata for {key}")

    with _panel_transaction(
        root, equities, spec=spec.panel, sessions=sessions, symbols=symbols, observed_at=observed_at
    ) as (db, receipt, checksum):
        _schema(db)
        stamp = observed_at.astimezone(UTC).isoformat(timespec="microseconds")
        previous = _check_parent(db, parent_id, spec, stamp)
        index = store_benchmark(db, root, benchmark, index_spec)
        manifest = {
            "format": "horizon-five/snapshot/v1",
            "parent_id": parent_id,
            "query_start": spec.query_start.isoformat(),
            "query_end": spec.query_end.isoformat(),
            "terms_ref": spec.terms_ref,
            "terms_reviewed_on": spec.terms_reviewed_on.isoformat(),
            "sessions": [d.date().isoformat() for d in sessions],
            "symbols": sorted(symbols),
            "equities": {
                "version_id": receipt.version_id,
                "file_sha256": checksum,
                "rows": len(equities),
                "spec": asdict(spec.panel),
            },
            "benchmark": index,
        }
        # A refresh of the current state must not create a child of itself.
        if previous is not None and manifest == {**previous, "parent_id": parent_id}:
            manifest = previous
        body = _json(manifest)
        key = _digest(body)
        db.execute(
            """INSERT INTO snapshots
               (snapshot_id, manifest_json, equity_id, benchmark_id, parent_id)
               VALUES (?, ?, ?, ?, ?) ON CONFLICT(snapshot_id) DO NOTHING""",
            (key, body, receipt.version_id, index["version_id"], manifest["parent_id"]),
        )
        db.execute(
            """INSERT INTO snapshot_observations VALUES (?, ?)
               ON CONFLICT(snapshot_id, observed_at_utc) DO NOTHING""",
            (key, stamp),
        )
        _record(db, key)
        yield db, key, stamp


def load_snapshot(root: Path, snapshot_id: str) -> Snapshot:
    """Replay by full ID, using only the local catalog and the two pinned files."""
    uri = (root / "catalog.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='snapshots'").fetchone():
            raise StorageError("Catalog contains no snapshots")
        manifest, observations = _record(db, snapshot_id)
        if manifest["parent_id"] is not None:
            _record(db, manifest["parent_id"])
        index = manifest["benchmark"]
        stored = db.execute(
            "SELECT file_sha256 FROM benchmark_files WHERE version_id = ?", (index["version_id"],)
        ).fetchone()
        if stored != (index["file_sha256"],):
            raise StorageError("Benchmark checksum disagrees with the snapshot")
    sessions = pd.DatetimeIndex(manifest["sessions"], name="date")
    panel = manifest["equities"]
    equities = load_panel(
        root,
        panel["version_id"],
        sessions=sessions,
        symbols=manifest["symbols"],
        expected_checksum=panel["file_sha256"],
    )
    benchmark = read_benchmark(root, index, sessions)
    return Snapshot(snapshot_id, manifest, observations, equities, benchmark)
