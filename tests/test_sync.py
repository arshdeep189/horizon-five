"""Offline refresh, revision and archival checks with a mutable fictional feed."""

import json
import runpy
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from horizon_five.data.audit import AuditReport, audit_archive
from horizon_five.data.catalog import PanelSpec
from horizon_five.data.snapshots import SnapshotSpec, load_snapshot, save_snapshot
from horizon_five.data.storage import StorageError
from horizon_five.data.sync import Request, Window, plan_ranges, sync_snapshot
from horizon_five.data.validation import PanelError

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "check_sync.py"
# Independent test calendar with a year boundary, a weekend and a weekday closure.
DATES = pd.DatetimeIndex(
    [
        "2022-12-28",
        "2022-12-29",
        "2022-12-30",
        "2023-01-02",
        "2023-01-03",
        "2023-01-05",
        "2023-01-06",
        "2023-01-09",
    ],
    name="date",
)
NAMES = ("A", "B")
PANEL = PanelSpec("fixture", True, "irregular-v1", "test-v1", "none", "prices", "shares")
CLOCK = datetime(2023, 2, 1, 12, tzinfo=UTC)


def spec(days):
    return SnapshotSpec(
        PANEL, "IDX", "points", days[0].date(), days[-1].date(), "test", date(2023, 1, 1)
    )


class Feed:
    def __init__(self):
        prices = {"open": 100.0, "high": 110.0, "low": 90.0, "close": 100.0}
        self.index = pd.DataFrame(prices, index=DATES)
        self.index.attrs.update(source="fixture", is_synthetic=True, instrument_key="IDX")
        keys = pd.MultiIndex.from_product([DATES, NAMES], names=["date", "symbol"])
        self.stocks = pd.DataFrame({**prices, "volume": 12345}, index=keys)
        self.stocks.attrs.update(source="fixture", is_synthetic=True)
        self.calls = []
        self.retries = 0

    def fetch_range(self, *, symbols, start, end):
        self.calls.append((start, end))
        left, right = pd.Timestamp(start), pd.Timestamp(end)
        return Window(
            self.stocks.loc[left:right].copy(), self.index.loc[left:right].copy(), self.retries
        )


@pytest.fixture
def feed():
    return Feed()


def sync(root, feed, days=DATES, step=0, base=None, **kwargs):
    args = dict(
        spec=spec(days),
        sessions=days,
        symbols=NAMES,
        base_id=base,
        observed_at=CLOCK + timedelta(days=step),
    )
    return sync_snapshot(root, feed, **(args | kwargs))


def sql(root, statement, args=()):
    with closing(sqlite3.connect(root / "catalog.sqlite")) as db, db:
        return db.execute(statement, args).fetchall()


def test_year_boundary_prepend_append_and_session_overlap(tmp_path, feed):
    initial = sync(tmp_path, feed, DATES[2:6])
    assert initial.requests == (
        Request("2022-12-30", "2022-12-30", 1, 0),
        Request("2023-01-02", "2023-01-05", 3, 0),
    )
    feed.calls.clear()
    feed.retries = 1
    result = sync(tmp_path, feed, step=1, base=initial.snapshot_id, overlap=2)
    assert result.requests == (
        Request("2022-12-28", "2022-12-29", 2, 1),
        Request("2023-01-03", "2023-01-09", 4, 1),
    )
    assert feed.calls == [(DATES[i].date(), DATES[j].date()) for i, j in ((0, 1), (4, 7))]
    assert result.added_sessions == 4 and result.revised_equities == 0
    state = load_snapshot(tmp_path, result.snapshot_id)
    assert state.manifest["parent_id"] == initial.snapshot_id
    assert state.equities.to_dict() == feed.stocks.to_dict()
    assert state.benchmark.to_dict() == feed.index.to_dict()
    assert audit_archive(tmp_path) == AuditReport(2, 2, 2, 2, 2, 0)


def test_missing_sessions_and_empty_overlap():
    ranges = plan_ranges(DATES, DATES[[0, 2, 3, 6]], overlap=0)
    assert [list(d) for d in ranges] == [[DATES[1]], [DATES[4], DATES[5]], [DATES[7]]]
    assert not plan_ranges(DATES, DATES, overlap=0)


@pytest.mark.parametrize("bad", [-1, 1.2, True])
def test_invalid_overlap(feed, tmp_path, bad):
    with pytest.raises(ValueError, match="overlap"):
        sync(tmp_path, feed, overlap=bad)
    assert not feed.calls


def test_invalid_cache():
    for days in (DATES[::-1], DATES[[0, 0]], DATES + pd.Timedelta(days=20)):
        with pytest.raises(ValueError):
            plan_ranges(DATES, days)


def test_repeat_retry_and_cache_only_no_fictitious_read(tmp_path, feed):
    first = sync(tmp_path, feed)
    assert sync(tmp_path, feed) == first
    feed.calls.clear()
    cached = sync(tmp_path, feed, step=1, base=first.snapshot_id, overlap=0)
    assert not feed.calls and not cached.requests
    assert audit_archive(tmp_path) == AuditReport(1, 1, 1, 1, 1, 0)
    refresh = sync(tmp_path, feed, step=1, base=first.snapshot_id)
    assert refresh.snapshot_id == first.snapshot_id
    assert feed.calls == [(DATES[-3].date(), DATES[-1].date())]
    assert audit_archive(tmp_path) == AuditReport(1, 2, 2, 1, 1, 0)
    with pytest.raises(StorageError, match="Conflicting sync"):
        sync(tmp_path, feed, step=1, base=first.snapshot_id, overlap=2)
    assert audit_archive(tmp_path).batches == 2


def test_late_revisions_and_repeatable_replay(tmp_path, feed):
    initial = sync(tmp_path, feed)
    feed.stocks.iloc[-1, 4] = 2**53 + 1
    feed.stocks.iloc[-1, 3] = 100.25
    feed.stocks.iloc[-3, 1] = 111
    feed.index.iloc[0, 3] = 99.75
    update = sync(tmp_path, feed, step=1, base=initial.snapshot_id)
    assert (update.revised_equities, update.revised_benchmark) == (2, 0)
    partial = load_snapshot(tmp_path, update.snapshot_id)
    assert partial.benchmark.iloc[0, 3] == 100
    assert partial.equities.iloc[-1, 4] == 2**53 + 1
    full = sync(tmp_path, feed, step=2, base=update.snapshot_id, reconcile=True)
    assert (full.revised_equities, full.revised_benchmark) == (0, 1)
    assert sum(r.sessions for r in full.requests) == 8
    assert load_snapshot(tmp_path, full.snapshot_id).benchmark.iloc[0, 3] == 99.75
    assert load_snapshot(tmp_path, initial.snapshot_id).equities.iloc[-1, 4] == 12345
    assert audit_archive(tmp_path) == AuditReport(3, 3, 3, 2, 2, 0)


@pytest.mark.parametrize(
    "case", ["basis", "symbols", "terms", "narrow", "calendar", "time", "naive", "bounds"]
)
def test_incompatible_base_rejected_before_fetch(tmp_path, feed, case):
    base = sync(tmp_path, feed).snapshot_id
    feed.calls.clear()
    conf = spec(DATES)
    overrides = {
        "basis": dict(spec=replace(conf, panel=replace(PANEL, actions="new"))),
        "symbols": dict(symbols=("A", "C")),
        "terms": dict(spec=replace(conf, terms_ref="new")),
        "narrow": dict(days=DATES[1:]),
        "calendar": dict(days=DATES.delete(2)),
        "time": dict(observed_at=CLOCK - timedelta(days=1)),
        "naive": dict(observed_at=CLOCK.replace(tzinfo=None)),
        "bounds": dict(spec=spec(DATES[1:])),
    }
    with pytest.raises(ValueError):
        sync(tmp_path, feed, base=base, **overrides[case])
    assert not feed.calls


@pytest.mark.parametrize(
    "bad",
    ["stock", "index", "duplicate", "provider", "identity", "retries", "unsafe_price", "volume"],
)
def test_fail_closed_on_bad_range(tmp_path, feed, bad):
    base = sync(tmp_path, feed).snapshot_id
    if bad == "stock":
        feed.stocks = feed.stocks.iloc[:-1]
    elif bad == "index":
        feed.index = feed.index.iloc[:-1]
    elif bad == "duplicate":
        feed.stocks = pd.concat([feed.stocks, feed.stocks.tail(1)])
    elif bad == "provider":
        feed.stocks.attrs["source"] = "another"
    elif bad == "identity":
        feed.index.attrs.pop("instrument_key")
    elif bad == "retries":
        feed.retries = -1
    elif bad == "unsafe_price":
        feed.stocks["high"] = 2**53 + 1
    else:
        feed.stocks["volume"] = 2**63 + 1
    with pytest.raises((ValueError, PanelError)):
        sync(tmp_path, feed, step=1, base=base)
    assert audit_archive(tmp_path) == AuditReport(1, 1, 1, 1, 1, 0)


def test_provider_error_omits_raw_message_and_commits_nothing(tmp_path, feed):
    valid = feed.fetch_range(symbols=NAMES, start=DATES[0].date(), end=DATES[2].date())
    feed.fetch_range = Mock(side_effect=[valid, RuntimeError("private-provider-marker")])
    with pytest.raises(StorageError, match="Range request") as err:
        sync(tmp_path, feed)
    assert "private-provider-marker" not in str(err.value)
    assert not list(tmp_path.iterdir())


def test_ledger_failure_rolls_back_snapshot_and_retry_reuses_orphan(tmp_path, feed):
    base = sync(tmp_path, feed).snapshot_id
    sql(
        tmp_path,
        """CREATE TRIGGER fail BEFORE INSERT ON sync_batches
                  BEGIN SELECT RAISE(ABORT,'forced failure'); END""",
    )
    feed.stocks.iloc[-1, 3] = 101
    with pytest.raises(sqlite3.IntegrityError, match="forced failure"):
        sync(tmp_path, feed, step=1, base=base)
    assert audit_archive(tmp_path) == AuditReport(1, 1, 1, 1, 1, 1)
    sql(tmp_path, "DROP TRIGGER fail")
    sync(tmp_path, feed, step=1, base=base)
    assert audit_archive(tmp_path) == AuditReport(2, 2, 2, 2, 1, 0)


def test_audit_legacy_snapshots_and_unreferenced_object(tmp_path, feed):
    save_snapshot(
        tmp_path,
        feed.stocks,
        feed.index,
        spec=spec(DATES),
        sessions=DATES,
        symbols=NAMES,
        observed_at=CLOCK,
    )
    other = tmp_path / "other.parquet"
    other.write_bytes(b"leave this alone")
    assert audit_archive(tmp_path) == AuditReport(1, 1, 0, 1, 1, 1)
    assert other.read_bytes() == b"leave this alone"


@pytest.mark.parametrize(
    "field,value",
    [
        ("requests", []),
        ("added_sessions", 0),
        ("revised_equities", 3),
        ("snapshot_id", "incorrect"),
        ("start", "2022-01-01"),
        ("retries", -1),
    ],
)
def test_audit_recomputes_report(tmp_path, feed, field, value):
    sync(tmp_path, feed)
    report = json.loads(sql(tmp_path, "SELECT report_json FROM sync_batches")[0][0])
    if field in ("start", "retries"):
        report["requests"][0][field] = value
    else:
        report[field] = value
    sql(tmp_path, "UPDATE sync_batches SET report_json=?", (json.dumps(report),))
    with pytest.raises(StorageError):
        audit_archive(tmp_path)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE panel_versions SET zero_volume_rows=1",
        "DELETE FROM panel_observations",
        "UPDATE sync_batches SET base_id='no-such-key'",
        "DELETE FROM panel_files",
    ],
)
def test_audit_detects_catalog_damage(tmp_path, feed, statement):
    sync(tmp_path, feed)
    sql(tmp_path, statement)
    with pytest.raises(StorageError):
        audit_archive(tmp_path)


def test_audit_includes_ancestors_and_rejects_damaged_base_before_network(tmp_path, feed):
    first = sync(tmp_path, feed)
    before = load_snapshot(tmp_path, first.snapshot_id)
    feed.stocks.iloc[-1, 4] += 1
    newer = sync(tmp_path, feed, step=1, base=first.snapshot_id)
    path = tmp_path / (before.manifest["equities"]["version_id"] + ".parquet")
    path.write_bytes(b"bad")
    assert load_snapshot(tmp_path, newer.snapshot_id).equities.iloc[-1, 4] == 12346
    with pytest.raises(StorageError, match="checksum"):
        audit_archive(tmp_path)
    feed.calls.clear()
    with pytest.raises(StorageError, match="checksum"):
        sync(tmp_path, feed, step=2, base=first.snapshot_id)
    assert not feed.calls


def test_offline_demo(capsys):
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    out = capsys.readouterr().out
    assert "8 fetched | 5 new" in out
    assert "3 snapshots | 5 Parquet files | 0 unreferenced" in out
    assert "Temporary archive removed" in out
