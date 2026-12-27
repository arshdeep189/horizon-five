"""Offline snapshot lineage, reconstruction and failure drills with fictional data."""

import json
import runpy
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horizon_five.data import benchmark
from horizon_five.data.catalog import PanelSpec
from horizon_five.data.providers import SyntheticProvider
from horizon_five.data.snapshots import SnapshotSpec, load_snapshot, save_snapshot
from horizon_five.data.storage import StorageError, save_panel
from horizon_five.data.synthetic import synthetic_sessions
from horizon_five.data.validation import PanelError

DAYS = synthetic_sessions(6)
NAMES = ("AUTO_A", "BANK_B")
PANEL = PanelSpec(
    "horizon-five.synthetic", True, "weekdays-v1", "example-v1", "none", "prices", "shares"
)
SPEC = SnapshotSpec(
    PANEL, "TEST_INDEX", "prices", DAYS[0].date(), DAYS[-1].date(), "synthetic-v1", date(2023, 1, 1)
)
NOW = datetime(2023, 2, 1, 12, tzinfo=UTC)
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def stocks():
    return SyntheticProvider().fetch(symbols=NAMES, start=DAYS[0].date(), end=DAYS[-1].date())


@pytest.fixture
def index():
    return pd.DataFrame({"open": 100, "high": 105, "low": 95, "close": 100.0}, index=DAYS)


def save(root, stocks, index, **options):
    args = dict(spec=SPEC, sessions=DAYS, symbols=NAMES, observed_at=NOW)
    return save_snapshot(root, stocks, index, **(args | options))


def execute(root, statement, args=()):
    with closing(sqlite3.connect(root / "catalog.sqlite")) as db, db:
        return db.execute(statement, args).fetchall()


def test_exact_replay_after_move_and_component_revisions(tmp_path, stocks, index):
    a = save(tmp_path, stocks, index)
    changed = stocks.copy()
    changed.loc[changed.index[0], "volume"] += 1
    b = save(tmp_path, changed, index, parent_id=a, observed_at=NOW + timedelta(days=1))
    later = index.copy()
    later.loc[DAYS[-1], "close"] = 100.25
    c = save(tmp_path, changed, later, parent_id=b, observed_at=NOW + timedelta(days=2))
    assert len({a, b, c}) == 3
    assert len(list(tmp_path.glob("*.parquet"))) == 4
    assert execute(tmp_path, "PRAGMA foreign_key_check") == []
    moved = tmp_path / "portable archive"
    moved.mkdir()
    for obj in list(tmp_path.iterdir()):
        if obj.is_file():
            shutil.move(obj, moved / obj.name)
    replays = [load_snapshot(moved, k) for k in (a, b, c)]
    x, y, z = [r.manifest for r in replays]
    assert x["equities"] != y["equities"] == z["equities"]
    assert x["benchmark"] == y["benchmark"] != z["benchmark"]
    assert [m["parent_id"] for m in (x, y, z)] == [None, a, b]
    assert x["terms_reviewed_on"] == "2023-01-01" and x["terms_ref"] == "synthetic-v1"
    assert x["sessions"] == [d.date().isoformat() for d in DAYS]
    assert x["symbols"] == list(NAMES)
    assert x["equities"]["rows"] == 12 and x["benchmark"]["rows"] == 6
    for replay, expected, market in zip(
        replays, (stocks, changed, changed), (index, index, later), strict=True
    ):
        assert replay.equities.to_dict() == expected.to_dict()
        assert replay.benchmark.to_dict() == market.to_dict()
        assert tuple(replay.benchmark.columns) == ("open", "high", "low", "close")
        assert replay.benchmark.attrs["instrument_key"] == "TEST_INDEX"
        assert replay.equities.attrs["is_synthetic"] is True
        assert "volume" not in repr(replay)
        (raw,) = execute(
            moved, "SELECT manifest_json FROM snapshots WHERE snapshot_id=?", (replay.snapshot_id,)
        )[0]
        assert sha256(raw.encode()).hexdigest() == replay.snapshot_id
        assert json.loads(raw) == replay.manifest


def test_metadata_only_retries_and_child_refresh(tmp_path, stocks, index):
    stocks.attrs["debug"] = "private-unused-marker"
    index.attrs["http"] = "private-unused-marker"
    a = save(tmp_path, stocks, index)
    ist = timezone(timedelta(hours=5, minutes=30))
    assert save(tmp_path, stocks, index, observed_at=NOW.astimezone(ist), symbols=NAMES[::-1]) == a
    index.iloc[1, 3] = 101
    b = save(tmp_path, stocks, index, parent_id=a)
    later = NOW + timedelta(hours=1)
    assert save(tmp_path, stocks, index, parent_id=b, observed_at=later) == b
    assert save(tmp_path, stocks, index, parent_id=a, observed_at=later) == b
    replay = load_snapshot(tmp_path, b)
    assert replay.manifest["parent_id"] == a
    assert replay.observations_utc == (
        "2023-02-01T12:00:00.000000+00:00",
        "2023-02-01T13:00:00.000000+00:00",
    )
    assert execute(tmp_path, "SELECT COUNT(*) FROM snapshots") == [(2,)]
    for p in tmp_path.iterdir():
        assert b"private-unused-marker" not in p.read_bytes()


def test_terms_change_and_reversion(tmp_path, stocks, index):
    a = save(tmp_path, stocks, index)
    b = save(tmp_path, stocks, index, spec=replace(SPEC, terms_ref="synthetic-v2"), parent_id=a)
    c = save(tmp_path, stocks, index, parent_id=b)
    assert len({a, b, c}) == 3
    assert len(list(tmp_path.glob("*.parquet"))) == 2
    assert load_snapshot(tmp_path, c).manifest["parent_id"] == b


@pytest.mark.parametrize(
    "changes",
    [
        {"terms_ref": "   "},
        {"query_start": NOW},
        {"query_end": date(2019, 1, 1)},
        {"benchmark_key": ""},
        {"benchmark_basis": None},
    ],
)
def test_invalid_spec(changes):
    with pytest.raises(ValueError):
        replace(SPEC, **changes)


def test_range_and_synthetic_flag(tmp_path, stocks, index):
    with pytest.raises(ValueError, match="range"):
        save(tmp_path, stocks, index, spec=replace(SPEC, query_start=DAYS[1].date()))
    index.attrs["is_synthetic"] = False
    with pytest.raises(ValueError, match="metadata"):
        save(tmp_path, stocks, index)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "case",
    ["missing", "shift", "duplicate", "order", "volume", "bool", "inf", "zero", "nan", "range"],
)
def test_benchmark_fails_closed(tmp_path, stocks, index, case):
    if case == "missing":
        index = index.iloc[1:]
    elif case == "shift":
        index.index = DAYS + pd.Timedelta(days=1)
    elif case == "duplicate":
        index.index = [DAYS[0], *DAYS[:-1]]
    elif case == "order":
        index = index.iloc[::-1]
    elif case == "volume":
        index["volume"] = 1
    elif case == "bool":
        index["high"] = True
    else:
        index.iloc[0, 3] = {"nan": float("nan"), "inf": float("inf"), "zero": 0.0, "range": 110.0}[
            case
        ]
    with pytest.raises(ValueError, match="benchmark|Benchmark"):
        save(tmp_path, stocks, index)
    assert not list(tmp_path.iterdir())


def test_missing_equity_cannot_shrink_schedule(tmp_path, stocks, index):
    with pytest.raises(PanelError, match="missing"):
        save(tmp_path, stocks.iloc[1:], index)
    assert not list(tmp_path.iterdir())


def test_existing_52_catalog(tmp_path, stocks, index):
    old = save_panel(tmp_path, stocks, spec=PANEL, sessions=DAYS, symbols=NAMES, observed_at=NOW)
    with pytest.raises(StorageError, match="no snapshots"):
        load_snapshot(tmp_path, old.version_id)
    result = load_snapshot(tmp_path, save(tmp_path, stocks, index))
    assert result.manifest["equities"]["version_id"] == old.version_id
    assert execute(tmp_path, "SELECT count(*) FROM panel_observations") == [(1,)]


def test_bad_parents_and_ids(tmp_path, stocks, index):
    a = save(tmp_path, stocks, index)
    with pytest.raises(ValueError, match="full lowercase"):
        load_snapshot(tmp_path, a[:12])
    with pytest.raises(StorageError, match="Unknown"):
        save(tmp_path, stocks, index, parent_id="0" * 64)
    with pytest.raises(ValueError, match="another"):
        save(tmp_path, stocks, index, parent_id=a, spec=replace(SPEC, benchmark_key="OTHER"))
    with pytest.raises(ValueError, match="predates"):
        save(tmp_path, stocks, index, parent_id=a, observed_at=NOW - timedelta(days=1))
    assert execute(tmp_path, "SELECT count(*) FROM panel_observations") == [(1,)]


@pytest.mark.parametrize(
    "sql,msg",
    [
        ("UPDATE snapshots SET manifest_json='{}'", "manifest checksum"),
        ("UPDATE snapshots SET parent_id=snapshot_id", "links"),
        ("DELETE FROM snapshot_observations", "history"),
        ("UPDATE panel_files SET file_sha256=lower(hex(zeroblob(32)))", "Equity checksum"),
        ("UPDATE benchmark_files SET file_sha256=lower(hex(zeroblob(32)))", "Benchmark checksum"),
    ],
)
def test_catalog_changes_cannot_redirect_replay(tmp_path, stocks, index, sql, msg):
    key = save(tmp_path, stocks, index)
    execute(tmp_path, sql)
    with pytest.raises(StorageError, match=msg):
        load_snapshot(tmp_path, key)


def test_missing_parent_record(tmp_path, stocks, index):
    a = save(tmp_path, stocks, index)
    index.iloc[0, 3] = 101
    b = save(tmp_path, stocks, index, parent_id=a)
    execute(tmp_path, "DELETE FROM snapshots WHERE snapshot_id=?", (a,))
    with pytest.raises(StorageError, match="Unknown"):
        load_snapshot(tmp_path, b)


@pytest.mark.parametrize("kind", ["equities", "benchmark"])
def test_file_damage_rejected(tmp_path, stocks, index, kind):
    key = save(tmp_path, stocks, index)
    record = load_snapshot(tmp_path, key).manifest[kind]
    (path,) = tmp_path.glob(f"*{record['version_id']}.parquet")
    path.write_bytes(b"damaged")
    with pytest.raises(StorageError, match="checksum"):
        load_snapshot(tmp_path, key)
    with pytest.raises(StorageError, match="checksum"):
        save(tmp_path, stocks, index, observed_at=NOW + timedelta(days=1))
    assert execute(tmp_path, "SELECT count(*) FROM panel_observations") == [(1,)]


@pytest.mark.parametrize("schema", [True, False])
def test_benchmark_roundtrip_guard(tmp_path, stocks, index, monkeypatch, schema):
    if schema:
        out = pa.BufferOutputStream()
        pq.write_table(pa.table({"wrong": [1]}), out)
        data = out.getvalue().to_pybytes()
    else:
        copy = index.copy()
        copy.iloc[0, 3] = 101
        data = benchmark._encode_table([copy.index, *(copy[c] for c in copy)], benchmark._SCHEMA)
    monkeypatch.setattr(benchmark, "_encode_table", Mock(return_value=data))
    with pytest.raises(StorageError, match="schema|version mismatch"):
        save(tmp_path, stocks, index)


def test_abort_after_both_files_and_retry(tmp_path, stocks, index):
    a = save(tmp_path, stocks, index)
    execute(
        tmp_path,
        """CREATE TRIGGER fail BEFORE INSERT ON snapshot_observations
                    BEGIN SELECT RAISE(ABORT,'forced rollback'); END""",
    )
    stocks.iloc[0, 4] += 1
    index.iloc[0, 3] = 101
    with pytest.raises(sqlite3.IntegrityError, match="forced rollback"):
        save(tmp_path, stocks, index, parent_id=a)
    for table in (
        "snapshots",
        "benchmark_files",
        "panel_versions",
        "panel_files",
        "panel_observations",
    ):
        assert execute(tmp_path, f"SELECT count(*) FROM {table}") == [(1,)]
    assert load_snapshot(tmp_path, a).benchmark.iloc[0, 3] == 100
    execute(tmp_path, "DROP TRIGGER fail")
    b = save(tmp_path, stocks, index, parent_id=a)
    assert load_snapshot(tmp_path, b).benchmark.iloc[0, 3] == 101
    assert len(list(tmp_path.glob("*.parquet"))) == 4


def test_concurrent_reads_same_version(tmp_path, stocks, index):
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(
                save, tmp_path, stocks.copy(), index.copy(), observed_at=NOW + timedelta(hours=i)
            )
            for i in range(3)
        ]
        keys = {f.result() for f in futures}
    (key,) = keys
    assert len(load_snapshot(tmp_path, key).observations_utc) == 3
    assert len(list(tmp_path.glob("*.parquet"))) == 2


def test_demo(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    runpy.run_path(str(EXAMPLES / "check_snapshots.py"), run_name="__main__")
    output = capsys.readouterr().out
    assert "4 reads | 3 snapshots | 4 Parquet files" in output
    assert "Relative -0.75 pp" in output and "Relative +0.75 pp" in output
    assert "Temporary archive removed" in output
