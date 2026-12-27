"""SQLite integration tests with synthetic inputs and disposable databases only."""

import json
import runpy
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horizon_five.data.catalog import PanelSpec, Receipt, register_panel
from horizon_five.data.providers import SyntheticProvider
from horizon_five.data.synthetic import synthetic_sessions
from horizon_five.data.validation import PanelError

SPEC = PanelSpec(
    source="horizon-five.synthetic",
    is_synthetic=True,
    calendar="days-v1",
    universe="pair-v1",
    actions="none",
    price_basis="test",
    volume_basis="shares",
)
NOW = datetime(2023, 1, 10, 12, 30, tzinfo=UTC)
SYMBOLS = ("A", "B")
DEMO = Path(__file__).resolve().parents[1] / "examples" / "check_catalog.py"


@pytest.fixture
def path(tmp_path):
    return tmp_path / "catalog.sqlite"


@pytest.fixture
def bars():
    keys = pd.MultiIndex.from_product([synthetic_sessions(1), SYMBOLS], names=["date", "symbol"])
    return pd.DataFrame(
        {"open": 100, "high": 102, "low": 98, "close": [100.25, 100.0], "volume": [4, 0]},
        index=keys,
    )


def record(path, bars, **overrides):
    args = dict(spec=SPEC, sessions=synthetic_sessions(1), symbols=SYMBOLS, observed_at=NOW)
    return register_panel(path, bars, **(args | overrides))


def counts(path):
    with closing(sqlite3.connect(path)) as db:
        return (
            db.execute("SELECT count(*) FROM panel_versions").fetchone()[0],
            db.execute("SELECT count(*) FROM panel_observations").fetchone()[0],
        )


def test_canonical_reference_and_summary(path, bars):
    original = bars.copy()
    result = record(path, bars)
    # Reference constructed independently from the v1 header and two exact-ratio rows.
    assert result == Receipt(
        "ce45b4a2fe78cfeef8ffd2ad60f36a13dcb85eb27b44772d5273a0a4a08941c6", True, True
    )
    with closing(sqlite3.connect(path)) as db:
        version = db.execute("SELECT * FROM panel_versions").fetchone()
        assert version[0] == result.version_id
        assert json.loads(version[1])["format"] == "horizon-five/equity-ohlcv/v1"
        assert version[2:] == ("2020-01-01", "2020-01-01", 1, 2, 2, 1)
        assert db.execute("SELECT * FROM panel_observations").fetchall() == [
            (result.version_id, "2023-01-10T12:30:00.000000+00:00")
        ]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    pd.testing.assert_frame_equal(original, bars)


def test_retry_same_instant_and_later_observation(path, bars):
    first = record(path, bars)
    india = timezone(timedelta(hours=5, minutes=30))
    retry = record(path, bars.copy(), observed_at=NOW.astimezone(india))
    assert retry == Receipt(first.version_id, False, False)
    assert counts(path) == (1, 1)
    again = record(path, bars, observed_at=NOW + timedelta(microseconds=1))
    assert again == Receipt(first.version_id, False, True)
    assert counts(path) == (1, 2)


@pytest.mark.parametrize(
    "column,value",
    [
        ("open", 101),
        ("high", 103),
        ("low", 97),
        ("close", np.nextafter(100.25, 101)),
        ("volume", 5),
    ],
)
def test_any_correction_preserves_old_version(path, bars, column, value):
    first = record(path, bars)
    revised = bars.copy()
    revised.loc[revised.index[0], column] = value
    later = record(path, revised, observed_at=NOW + timedelta(days=1))
    assert later.new_version and later.version_id != first.version_id
    assert counts(path) == (2, 2)
    assert record(path, bars) == Receipt(first.version_id, False, False)


def test_large_integers_are_not_rounded_to_float(path, bars):
    bars["volume"] = [2**53, 1]
    previous = record(path, bars)
    bars["volume"] = [2**53 + 1, 1]
    assert record(path, bars).version_id != previous.version_id


def test_dtype_calendar_resolution_and_symbol_input_order(path, bars):
    a = record(path, bars)
    b = bars.astype({"volume": "Int64", "open": "float64", "high": "UInt64"})
    b.index = pd.MultiIndex.from_product(
        [synthetic_sessions(1).as_unit("ns"), SYMBOLS], names=["date", "symbol"]
    )
    assert record(path, b, symbols=SYMBOLS[::-1]).version_id == a.version_id


@pytest.mark.parametrize(
    "key",
    ["source", "is_synthetic", "calendar", "universe", "price_basis", "volume_basis", "actions"],
)
def test_changed_meaning_creates_a_distinct_id(path, bars, key):
    value = False if key == "is_synthetic" else "changed-v2"
    a = record(path, bars)
    b = record(path, bars, spec=replace(SPEC, **{key: value}))
    assert a.version_id != b.version_id


def test_date_and_symbol_are_in_the_id(path, bars):
    first = record(path, bars)
    tomorrow = synthetic_sessions(2)[1:]
    bars.index = pd.MultiIndex.from_product([tomorrow, SYMBOLS], names=["date", "symbol"])
    shifted = record(path, bars, sessions=tomorrow)
    renamed = bars.rename(index={"B": "C"}, level="symbol")
    third = record(path, renamed, sessions=tomorrow, symbols=("A", "C"))
    assert len({first.version_id, shifted.version_id, third.version_id}) == 3


def test_existing_provider_and_unrelated_metadata(path):
    days = synthetic_sessions(10)
    names = ("AUTO_A", "BANK_B")
    frame = SyntheticProvider().fetch(symbols=names, start=days[0].date(), end=days[-1].date())
    first = record(path, frame, sessions=days, symbols=names)
    frame.attrs.update(fetch_seconds=2.0, debug="unrelated-private-marker")
    assert record(path, frame, sessions=days, symbols=names).version_id == first.version_id
    with closing(sqlite3.connect(path)) as db:
        assert "unrelated-private-marker" not in "".join(db.iterdump())


@pytest.mark.parametrize(
    "key,value",
    [
        ("source", "another-feed"),
        ("is_synthetic", False),
        ("price_basis", "unknown"),
        ("volume_basis", "unknown"),
    ],
)
def test_contradictions_do_not_create_catalog(path, bars, key, value):
    bars.attrs[key] = value
    with pytest.raises(ValueError, match=key):
        record(path, bars)
    assert not path.exists()


@pytest.mark.parametrize(
    "key,value", [("source", ""), ("actions", " extra"), ("calendar", None), ("is_synthetic", 1)]
)
def test_reject_bad_spec(key, value):
    with pytest.raises(ValueError):
        replace(SPEC, **{key: value})


def test_reject_naive_time(path, bars):
    with pytest.raises(ValueError, match="timezone-aware"):
        record(path, bars, observed_at=NOW.replace(tzinfo=None))
    assert not path.exists()


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "unsorted", "price"])
def test_quality_gate_before_io(path, bars, corruption):
    if corruption == "missing":
        bars = bars.iloc[:1]
    elif corruption == "duplicate":
        bars = pd.concat([bars, bars])
    elif corruption == "unsorted":
        bars = bars.iloc[::-1]
    else:
        bars["low"] = 0
    with pytest.raises(PanelError):
        record(path, bars)
    assert not path.exists()


@pytest.mark.parametrize(
    "statement",
    ["CREATE TABLE unrelated (name TEXT)", "PRAGMA user_version=2", "PRAGMA application_id=1"],
)
def test_do_not_adopt_other_databases(path, bars, statement):
    with closing(sqlite3.connect(path)) as db:
        db.execute(statement)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="empty database"):
        record(path, bars)
    assert path.read_bytes() == before


def test_observation_failure_rolls_back_version(path, bars):
    record(path, bars)
    with closing(sqlite3.connect(path)) as db:
        db.execute("""
            CREATE TRIGGER injected_failure BEFORE INSERT ON panel_observations
            BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END
        """)
    bars["high"] = 103
    with pytest.raises(sqlite3.IntegrityError, match="simulated write failure"):
        record(path, bars, observed_at=NOW + timedelta(days=1))
    assert counts(path) == (1, 1)


def test_demo_reopens_and_removes_database(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for _ in range(2):
        runpy.run_path(str(DEMO), run_name="__main__")
        printed = capsys.readouterr().out
        assert "Read 2 | REUSED" in printed
        assert "3 observations | 2 versions" in printed
        assert "Temporary catalog removed" in printed
    assert not list(tmp_path.iterdir())
