"""Read-only integration exercises against a local archive of fictional values."""

import runpy
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from horizon_five.data.history import january_sessions
from horizon_five.data.readiness import assess_pilot
from horizon_five.data.snapshots import save_snapshot
from horizon_five.data.storage import StorageError
from horizon_five.data.universe import CANDIDATES
from horizon_five.data.upstox import PILOT_SYMBOLS
from horizon_five.data.validation import OHLCV

CLI = Path(__file__).resolve().parents[1] / "examples" / "check_readiness.py"


@pytest.fixture
def cli(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(CLI.parent))
    monkeypatch.setattr(sys, "argv", [str(CLI), "--private"])
    env = runpy.run_path(str(CLI))["main"].__globals__
    env.update(ROOT=tmp_path, check_paths=lambda: 0)
    return env


def archive(cli, *, days=None, zero=False, price=12345, spec=None):
    # Deliberately simulate the private manifest with fake constant bars and no network.
    days = january_sessions() if days is None else days
    keys = pd.MultiIndex.from_product([days, sorted(PILOT_SYMBOLS)], names=["date", "symbol"])
    raw = pd.DataFrame(
        [(price, price, price, price, 888888)] * len(keys), index=keys, columns=OHLCV
    )
    if zero:
        raw.iloc[0, 4] = 0
    benchmark = pd.DataFrame(9876, index=days, columns=OHLCV[:-1])
    return save_snapshot(
        cli["ROOT"],
        raw,
        benchmark,
        spec=spec or cli["SPEC"],
        sessions=days,
        symbols=PILOT_SYMBOLS,
        observed_at=datetime(2026, 12, 27, tzinfo=UTC),
    )


def test_archive_and_safe_output(cli, tmp_path, capsys):
    key = archive(cli)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    result = assess_pilot(tmp_path, cli["SPEC"])
    assert [r.symbol for r in result] == list(CANDIDATES)
    assert all(r.status == "HOLD" and r.median_inr is None for r in result)
    for row in result:
        if row.symbol in PILOT_SYMBOLS:
            assert set(row.reasons) == {
                "SHORT_HISTORY",
                "IDENTITY_HISTORY",
                "POINT_IN_TIME",
                "ACTIONS",
                "PRICE_BASIS",
                "VOLUME_BASIS",
                "INDEX_BASIS",
            }
        else:
            assert row.reasons == ("NOT_ACQUIRED",)
    assert cli["main"]() == 0
    output = capsys.readouterr().out
    assert output.count("NOT_ACQUIRED") == 9 and "Liquidity unscored" in output
    assert all(s not in output for s in ("12345", "888888", "9876", key, str(tmp_path)))
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_zero_volume_is_separate(cli, tmp_path):
    archive(cli, zero=True)
    rows = assess_pilot(tmp_path, cli["SPEC"])
    assert sum("ZERO_VOLUME" in row.reasons for row in rows) == 1


def test_independent_session_check(cli, tmp_path):
    archive(cli, days=january_sessions()[:-1])
    with pytest.raises(ValueError, match="calendar"):
        assess_pilot(tmp_path, cli["SPEC"])


def test_unexpected_provenance(cli, tmp_path):
    archive(cli, spec=replace(cli["SPEC"], terms_ref="unknown"))
    with pytest.raises(ValueError, match="scope"):
        assess_pilot(tmp_path, cli["SPEC"])


def test_multiple_heads(cli, tmp_path):
    archive(cli)
    archive(cli, price=999)
    with pytest.raises(ValueError, match="unique"):
        assess_pilot(tmp_path, cli["SPEC"])


def test_orphan_and_corruption(cli, tmp_path):
    archive(cli)
    extra = tmp_path / "orphan.parquet"
    extra.write_bytes(b"fake")
    with pytest.raises(ValueError, match="unreferenced"):
        assess_pilot(tmp_path, cli["SPEC"])
    extra.unlink()
    next(tmp_path.glob("*.parquet")).write_bytes(b"fake")
    with pytest.raises(StorageError):
        assess_pilot(tmp_path, cli["SPEC"])


def test_junction_guard(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "is_junction", lambda path: path == tmp_path)
    with pytest.raises(ValueError, match="path"):
        assess_pilot(tmp_path, cli["SPEC"])


def test_default_offline_and_private_failures(cli, monkeypatch, capsys, tmp_path):
    assert cli["main"]() == 1
    assert str(tmp_path) not in capsys.readouterr().out
    cli["check_paths"] = lambda: 1
    assert cli["main"]() == 1
    monkeypatch.setattr(sys, "argv", [str(CLI), "secret"])
    assert cli["main"]() == 2 and "secret" not in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [str(CLI)])
    assert cli["main"]() == 0
    assert "LOW_LIQUIDITY" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())
