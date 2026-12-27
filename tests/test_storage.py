"""Private storage behavior using invented observations and fresh local directories."""

import runpy
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horizon_five.data import storage
from horizon_five.data.catalog import PanelSpec, register_panel
from horizon_five.data.providers import SyntheticProvider
from horizon_five.data.storage import StorageError, load_panel, save_panel
from horizon_five.data.synthetic import synthetic_sessions
from horizon_five.data.validation import PanelError

SPEC = PanelSpec("horizon-five.synthetic", True, "days-v1", "pair-v1", "none", "test", "shares")
DAYS = synthetic_sessions(6)
SYMBOLS = ("AUTO_A", "BANK_B")
NOW = datetime(2023, 2, 1, tzinfo=UTC)
KEY = (DAYS[-1], SYMBOLS[0])
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def bars():
    frame = SyntheticProvider().fetch(symbols=SYMBOLS, start=DAYS[0].date(), end=DAYS[-1].date())
    frame.loc[KEY, ["open", "high", "low", "close"]] = [100.0, 101.0, 99.0, 99.75]
    return frame


def save(root, bars, day=0, spec=SPEC):
    return save_panel(
        root, bars, spec=spec, sessions=DAYS, symbols=SYMBOLS, observed_at=NOW + timedelta(days=day)
    )


def read(root, key):
    return load_panel(root, key, sessions=DAYS, symbols=SYMBOLS)


def counts(root):
    with closing(sqlite3.connect(root / "catalog.sqlite")) as db:
        return tuple(
            db.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
            for name in ("panel_versions", "panel_observations", "panel_files")
        )


def test_reuse_revise_and_reopen(tmp_path, bars, monkeypatch):
    orig = save(tmp_path, bars)
    path = tmp_path / f"{orig.version_id}.parquet"
    first = path.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(storage, "_encode", Mock(side_effect=AssertionError))
        assert not save(tmp_path, bars).new_observation
        repeat = save(tmp_path, bars, 1)
        assert not repeat.new_version and repeat.new_observation
    changed = bars.copy()
    changed.loc[KEY, "close"] = 100.25
    newer = save(tmp_path, changed, 2)
    assert orig.version_id != newer.version_id and newer.new_version
    assert path.read_bytes() == first
    assert counts(tmp_path) == (2, 3, 2)
    assert len(list(tmp_path.glob("*.parquet"))) == 2
    for version, source in ((newer, changed), (orig, bars)):
        restored = read(tmp_path, version.version_id)
        assert list(restored.index) == list(source.index)
        assert restored.to_dict() == source.to_dict()
        assert restored.attrs["is_synthetic"] is True
    assert not list(tmp_path.glob("*.tmp"))


def test_no_arbitrary_attrs_and_exact_integer_volume(tmp_path, bars):
    bars.attrs["debug"] = "unused-private-marker"
    bars.loc[KEY, "volume"] = 2**53 + 1
    rec = save(tmp_path, bars)
    path = tmp_path / f"{rec.version_id}.parquet"
    stored = pq.ParquetFile(path)
    assert stored.schema_arrow.metadata is None
    assert stored.schema_arrow.names == ["date", "symbol", "open", "high", "low", "close", "volume"]
    assert stored.schema_arrow.field("volume").type == pa.int64()
    assert stored.metadata.row_group(0).column(0).compression == "ZSTD"
    result = read(tmp_path, rec.version_id)
    assert result.loc[KEY, "volume"] == 2**53 + 1
    assert "debug" not in result.attrs and "debug" in bars.attrs
    with closing(sqlite3.connect(tmp_path / "catalog.sqlite")) as db:
        assert (
            db.execute("SELECT file_sha256 FROM panel_files").fetchone()[0]
            == sha256(path.read_bytes()).hexdigest()
        )
        assert "unused-private-marker" not in "".join(db.iterdump())


def test_attach_to_existing_catalog(tmp_path, bars):
    reg = register_panel(
        tmp_path / "catalog.sqlite",
        bars,
        spec=SPEC,
        sessions=DAYS,
        symbols=SYMBOLS,
        observed_at=NOW,
    )
    with pytest.raises(StorageError, match="no file records"):
        read(tmp_path, reg.version_id)
    result = save(tmp_path, bars)
    assert result.version_id == reg.version_id and not result.new_version
    assert counts(tmp_path) == (1, 1, 1)
    assert read(tmp_path, result.version_id).loc[KEY, "close"] == 99.75


def test_new_meaning_new_id(tmp_path, bars):
    a = save(tmp_path, bars)
    b = save(tmp_path, bars, spec=replace(SPEC, actions="reconciled"))
    assert a.version_id != b.version_id
    assert read(tmp_path, a.version_id).attrs["actions"] == "none"
    assert read(tmp_path, b.version_id).attrs["actions"] == "reconciled"


@pytest.mark.parametrize("key", ["../secret", "", "0" * 12, "f" * 65, "F" * 64, "h" * 64])
def test_reject_bad_key_before_io(tmp_path, key):
    with pytest.raises(ValueError, match="full"):
        read(tmp_path, key)
    assert not list(tmp_path.iterdir())


def test_absent_and_unknown_version(tmp_path, bars):
    with pytest.raises(sqlite3.OperationalError):
        read(tmp_path, "0" * 64)
    assert not list(tmp_path.iterdir())
    save(tmp_path, bars)
    with pytest.raises(StorageError, match="No file registered"):
        read(tmp_path, "0" * 64)


@pytest.mark.parametrize("kind", ["missing", "edited", "truncated"])
def test_no_overwrite_on_damage(tmp_path, bars, kind):
    key = save(tmp_path, bars).version_id
    p = tmp_path / f"{key}.parquet"
    if kind == "missing":
        p.unlink()
    else:
        data = p.read_bytes()
        bad = data[:-1] if kind == "truncated" else data[:20] + bytes([data[20] ^ 1]) + data[21:]
        p.write_bytes(bad)
    for action in (lambda: read(tmp_path, key), lambda: save(tmp_path, bars, 1)):
        with pytest.raises(StorageError, match="checksum|regular"):
            action()
    assert counts(tmp_path) == (1, 1, 1)
    assert not p.exists() if kind == "missing" else p.read_bytes() == bad


@pytest.mark.parametrize("kind", ["values", "schema"])
def test_byte_checksum_alone_is_insufficient(tmp_path, bars, kind):
    key = save(tmp_path, bars).version_id
    path = tmp_path / f"{key}.parquet"
    bars.loc[KEY, "close"] = 100.25
    if kind == "values":
        path.write_bytes(storage._encode(bars))
    else:
        pq.write_table(pa.table({"other": [1]}), path)
    with closing(sqlite3.connect(tmp_path / "catalog.sqlite")) as db, db:
        db.execute("UPDATE panel_files SET file_sha256=?", (sha256(path.read_bytes()).hexdigest(),))
    with pytest.raises(StorageError, match="Logical|schema"):
        read(tmp_path, key)


def test_changed_catalog_spec(tmp_path, bars):
    key = save(tmp_path, bars).version_id
    with closing(sqlite3.connect(tmp_path / "catalog.sqlite")) as db, db:
        db.execute("UPDATE panel_versions SET spec_json='{}'")
    with pytest.raises(StorageError, match="Logical"):
        read(tmp_path, key)
    with pytest.raises(StorageError, match="specification"):
        save(tmp_path, bars, 1)
    assert counts(tmp_path) == (1, 1, 1)


def test_quality_gate_write_and_read(tmp_path, bars):
    with pytest.raises(PanelError):
        save(tmp_path, bars.iloc[1:])
    assert not list(tmp_path.iterdir())
    key = save(tmp_path, bars).version_id
    with pytest.raises(PanelError):
        load_panel(tmp_path, key, sessions=DAYS[:-1], symbols=SYMBOLS)


def test_failed_publication_rolls_back_all_tables(tmp_path, bars, monkeypatch):
    key = save(tmp_path, bars).version_id
    bars.loc[KEY, "close"] = 100.25
    monkeypatch.setattr(storage.os, "link", Mock(side_effect=OSError("unsupported")))
    with pytest.raises(OSError, match="unsupported"):
        save(tmp_path, bars, 1)
    assert counts(tmp_path) == (1, 1, 1)
    assert not list(tmp_path.glob("*.tmp"))
    assert len(list(tmp_path.glob("*.parquet"))) == 1
    assert read(tmp_path, key).loc[KEY, "close"] == 99.75


@pytest.mark.parametrize("matching", [True, False])
def test_interrupted_commit_never_replaces_orphan(tmp_path, bars, matching, monkeypatch):
    publish = storage._publish

    def interrupted(*args):
        publish(*args)
        raise OSError("interrupted")

    with monkeypatch.context() as m:
        m.setattr(storage, "_publish", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            save(tmp_path, bars)
    (path,) = tmp_path.glob("*.parquet")
    if matching:
        assert save(tmp_path, bars).new_version
        assert counts(tmp_path) == (1, 1, 1)
    else:
        path.write_bytes(b"unknown")
        with pytest.raises(StorageError, match="checksum"):
            save(tmp_path, bars)
        assert path.read_bytes() == b"unknown"


def test_concurrent_same_version(tmp_path, bars):
    frames = [bars.copy() for _ in range(3)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda i: save(tmp_path, frames[i], i), range(3)))
    assert sum(r.new_version for r in results) == 1
    assert counts(tmp_path) == (1, 3, 1)
    assert len(list(tmp_path.glob("*.parquet"))) == 1


def test_demo(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    runpy.run_path(str(EXAMPLES / "check_storage.py"), run_name="__main__")
    output = capsys.readouterr().out
    assert "8c4c6d2f54c4 | ALPHA final close 99.75" in output
    assert "c7085147bded | ALPHA final close 100.25" in output
    assert "Damaged file rejected" in output
