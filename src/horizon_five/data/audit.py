"""Read-only offline checks of snapshot lineage, catalog evidence and refresh reports."""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from horizon_five.data.snapshots import Snapshot, load_snapshot
from horizon_five.data.storage import StorageError
from horizon_five.data.sync import _changes, plan_ranges


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Counts cover the snapshot graph. Other objects are reported, never deleted."""

    snapshots: int
    observations: int
    batches: int
    equity_files: int
    benchmark_files: int
    unreferenced_files: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise StorageError(message)


def _audit_snapshot(db: sqlite3.Connection, state: Snapshot) -> None:
    manifest = state.manifest
    panel = manifest["equities"]
    days = manifest["sessions"]
    count = len(days)
    _require(
        panel["rows"] == len(state.equities)
        and manifest["benchmark"]["rows"] == len(state.benchmark)
        and manifest["query_start"] <= days[0] <= days[-1] <= manifest["query_end"],
        "Snapshot coverage mismatch",
    )
    summary = db.execute(
        """SELECT first_session, last_session, sessions, symbols, row_count, zero_volume_rows
           FROM panel_versions WHERE version_id=?""",
        (panel["version_id"],),
    ).fetchone()
    expected = (
        days[0],
        days[-1],
        count,
        len(manifest["symbols"]),
        panel["rows"],
        int((state.equities["volume"] == 0).sum()),
    )
    _require(summary == expected, "Equity summary mismatch")
    observed = {
        r[0]
        for r in db.execute(
            "SELECT observed_at_utc FROM panel_observations WHERE version_id=?",
            (panel["version_id"],),
        )
    }
    for stamp in state.observations_utc:
        parsed = datetime.fromisoformat(stamp)
        _require(
            stamp.endswith("+00:00")
            and stamp in observed
            and parsed.isoformat(timespec="microseconds") == stamp,
            "Receipt mismatch",
        )
    if manifest["parent_id"]:
        first = db.execute(
            "SELECT min(observed_at_utc) FROM snapshot_observations WHERE snapshot_id=?",
            (manifest["parent_id"],),
        ).fetchone()[0]
        _require(first <= state.observations_utc[0], "Invalid parent chronology")


def _audit_batch(root: Path, current: Snapshot, row: tuple) -> None:
    base_id, overlap, reconcile, raw = row
    report = json.loads(raw)
    days = current.benchmark.index
    cached = days[:0]
    stocks = market = pd.Index([])
    if base_id is not None:
        _require(base_id in (current.snapshot_id, current.manifest["parent_id"]), "Wrong sync base")
        base = current if base_id == current.snapshot_id else load_snapshot(root, base_id)
        cached = base.benchmark.index
        stocks = _changes(base.equities, current.equities).get_level_values("date")
        market = _changes(base.benchmark, current.benchmark)
    else:
        _require(current.manifest["parent_id"] is None, "Missing sync base")
    groups = plan_ranges(days, cached, overlap=overlap, reconcile=bool(reconcile))
    requests = report["requests"]
    _require(len(requests) == len(groups) > 0, "Request count mismatch")
    for request, dates in zip(requests, groups, strict=True):
        retries = request["retries"]
        _require(
            request["start"] == dates[0].date().isoformat()
            and request["end"] == dates[-1].date().isoformat()
            and request["sessions"] == len(dates)
            and (retries is None or (type(retries) is int and retries >= 0)),
            "Request bounds or retry metadata mismatch",
        )
    fetched = days[:0].append(list(groups))
    _require(
        stocks.isin(fetched).all() and market.isin(fetched).all(),
        "Revision outside the fetched sessions",
    )
    _require(
        report["snapshot_id"] == current.snapshot_id
        and report["added_sessions"] == len(days) - len(cached)
        and report["revised_equities"] == len(stocks)
        and report["revised_benchmark"] == len(market),
        "Sync change counts disagree with replay",
    )


def audit_archive(root: Path) -> AuditReport:
    """Replay every registered snapshot offline. Run on an idle, trusted local archive."""
    uri = (root / "catalog.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        version = db.execute("PRAGMA data_version").fetchone()
        _require(
            db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "SQLite integrity error"
        )
        _require(
            not db.execute("PRAGMA foreign_key_check").fetchall(), "Invalid catalog references"
        )
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        _require("snapshots" in tables, "No snapshot catalog")
        keys = [r[0] for r in db.execute("SELECT snapshot_id FROM snapshots")]
        _require(bool(keys), "No snapshots to replay")
        equities = set()
        benchmarks = set()
        observations = batches = 0
        for key in keys:
            state = load_snapshot(root, key)
            _audit_snapshot(db, state)
            observations += len(state.observations_utc)
            equities.add(state.manifest["equities"]["version_id"] + ".parquet")
            benchmarks.add("index-" + state.manifest["benchmark"]["version_id"] + ".parquet")
            if "sync_batches" in tables:
                for row in db.execute(
                    """SELECT base_id, overlap, reconcile, report_json
                       FROM sync_batches WHERE snapshot_id=?""",
                    (key,),
                ):
                    _audit_batch(root, state, row)
                    batches += 1
        extra = {p.name for p in root.glob("*.parquet")} - equities - benchmarks
        _require(
            version == db.execute("PRAGMA data_version").fetchone(), "Archive changed during audit"
        )
    return AuditReport(len(keys), observations, batches, len(equities), len(benchmarks), len(extra))
