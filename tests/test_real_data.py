"""Fictional prices only. The private command must be testable without account access."""

import getpass
import runpy
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from quantlens.data import upstox as client
from quantlens.data.nse import Stock

from horizon_five.data import basis
from horizon_five.data import development as dev
from horizon_five.data.history import _EQUITY_KEYS, january_sessions
from horizon_five.data.snapshots import save_snapshot
from horizon_five.data.upstox import PILOT_SYMBOLS, Pilot, PilotError

DAYS = dev.sessions(dev.START, dev.END)
PILOT = Pilot(tuple(Stock(s, "Example", k) for s, k in _EQUITY_KEYS.items()), client.NIFTY_INDEX)
CLI = Path(__file__).resolve().parents[1] / "examples" / "check_real_data.py"
TOKEN = "fictional-private-input"


def bars(days):
    return pd.DataFrame(
        dict(open=100.0, high=105.0, low=95.0, close=100.0, volume=12346), index=days
    )


@pytest.fixture
def feed(monkeypatch):
    def supply(key, start, end, *, access_token):
        assert access_token == TOKEN
        return bars(dev.sessions(start, end))

    fetch = Mock(side_effect=supply)
    monkeypatch.setattr(dev, "fetch_daily_candles", fetch)
    return fetch


def test_h1_uses_quantlens_parser_and_can_replay_without_http(tmp_path, monkeypatch):
    candles = [
        [f"{t.date()}T00:00:00+05:30", 100.0, 105.0, 95.0, 100.0, 12346, 0] for t in reversed(DAYS)
    ]
    response = Mock(status_code=200, headers={})
    response.json.return_value = {"status": "success", "data": {"candles": candles}}
    request = Mock(return_value=response)
    monkeypatch.setattr(client, "_request", request)
    state = dev.acquire(tmp_path, PILOT, token=TOKEN)
    assert len(DAYS) == 122 and len(state.equities) == 366
    assert DAYS[59].date() == date(2023, 3, 28) and DAYS[64].date() == date(2023, 4, 6)
    assert "2023-06-28" in DAYS and "2023-06-29" not in DAYS
    assert state.benchmark.index.equals(DAYS) and "volume" not in state.benchmark
    assert state.equities.attrs["is_synthetic"] is False
    for key in ("actions", "price_basis", "volume_basis"):
        assert state.equities.attrs[key] == "unverified"
    assert dev.replay(tmp_path).manifest == state.manifest
    with pytest.raises(PilotError, match="new"):
        dev.acquire(tmp_path, PILOT, token=TOKEN)
    assert request.call_count == 4
    assert all(TOKEN.encode() not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())


def test_reject_wrong_scope_or_archived_zero_volume(tmp_path, monkeypatch, feed):
    state = dev.acquire(tmp_path, PILOT, token=TOKEN)
    monkeypatch.setattr(dev, "audited_head", lambda _: state)
    state.equities.iloc[0, 4] = 0
    with pytest.raises(PilotError, match="Zero volume"):
        dev.replay(tmp_path)
    state.manifest["query_end"] = "2023-07-01"
    with pytest.raises(PilotError, match="scope"):
        dev.replay(tmp_path)


def test_no_fetch_for_bad_token_or_identity(tmp_path, feed):
    for pilot, token in [(PILOT, "bad input"), (Pilot((), client.NIFTY_INDEX), TOKEN)]:
        with pytest.raises(PilotError):
            dev.acquire(tmp_path, pilot, token=token)
    feed.assert_not_called()


@pytest.mark.parametrize("error", [client.UpstoxBlocked, client.UpstoxError, ValueError])
def test_provider_failure_hides_input(tmp_path, feed, error):
    feed.side_effect = error(TOKEN)
    with pytest.raises(PilotError) as exc:
        dev.acquire(tmp_path, PILOT, token=TOKEN)
    assert TOKEN not in str(exc.value)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "bad,reason",
    [
        (bars(DAYS[1:]), "missing"),
        (bars(DAYS.insert(0, DAYS[0])), "duplicate"),
        (bars(DAYS.union(pd.DatetimeIndex(["2023-06-29"], name="date"))), "unexpected"),
        (bars(DAYS).assign(volume=0), "Zero share"),
        (bars(DAYS).assign(open=129.0), "range"),
    ],
)
def test_bad_equity_cannot_publish(tmp_path, feed, bad, reason):
    feed.side_effect = [bars(DAYS), bad]
    with pytest.raises(PilotError, match=reason):
        dev.acquire(tmp_path, PILOT, token=TOKEN)
    assert not list(tmp_path.iterdir())


def test_missing_last_benchmark_bar_cannot_publish(tmp_path, feed):
    feed.side_effect = [bars(DAYS)] * 3 + [bars(DAYS[:-1])]
    with pytest.raises(PilotError, match="calendar"):
        dev.acquire(tmp_path, PILOT, token=TOKEN)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("symbol,factor", [("PFC", 1.25), ("HAL", 2)])
def test_price_and_volume_are_independent(symbol, factor):
    raw = bars(basis.CONTROLS[symbol].days())
    raw.iloc[0, :4] *= factor
    assert basis.inspect_pair(symbol, raw, raw) == basis.Evidence(
        "RAW_LIKE", "RAW_MATCH", "RAW_MATCH"
    )
    provider = raw.copy()
    provider.iloc[0, :4] /= factor
    assert basis.inspect_pair(symbol, provider) == basis.Evidence(
        "CONTINUOUS", "NO_REFERENCE", "NO_REFERENCE"
    )
    assert basis.inspect_pair(symbol, provider, raw) == basis.Evidence(
        "CONTINUOUS", "RESTATED_MATCH", "RAW_MATCH"
    )
    provider.iloc[0, 4] = round(12346 * factor)
    assert basis.inspect_pair(symbol, provider, raw).volume == "RESTATED_MATCH"
    provider.iloc[0, 4] = 111
    provider.iloc[0, :4] *= 3
    assert basis.inspect_pair(symbol, provider, raw) == basis.Evidence(
        "INCONCLUSIVE", "MISMATCH", "MISMATCH"
    )
    provider.iloc[1, 4] = 111
    provider.iloc[1, 1] += 1
    assert basis.inspect_pair(symbol, provider, raw) == basis.Evidence(
        "INCONCLUSIVE", "ANCHOR_MISMATCH", "ANCHOR_MISMATCH"
    )


def test_tcs_cash_does_not_imply_a_share_factor():
    raw = bars(basis.CONTROLS["TCS"].days())
    assert basis.inspect_pair("TCS", raw, raw) == basis.Evidence(
        "CASH_EVENT", "RAW_MATCH", "RAW_MATCH"
    )
    with pytest.raises(ValueError, match="zero volume"):
        basis.inspect_pair("TCS", raw.assign(volume=0))
    assert basis._match(True, True) == "AMBIGUOUS"


def test_hal_does_not_join_two_instruments(feed):
    basis.fetch_control("HAL", token=TOKEN)
    feed.assert_called_once_with(
        "NSE_EQ|INE066F01020", date(2023, 9, 27), date(2023, 9, 28), access_token=TOKEN
    )
    with pytest.raises(PilotError, match="Unknown"):
        basis.fetch_control("OTHER", token=TOKEN)


HEADER = "date,symbol,isin,open,high,low,close,volume,source_id\n"
FIRST = "2023-09-27,HAL,INE066F01012,200,210,190,200,12346,independent\n"
SECOND = "2023-09-28,HAL,INE066F01020,100,105,95,100,12346,independent\n"
PAIR = HEADER + FIRST + SECOND


@pytest.mark.parametrize(
    "body",
    [
        "",
        HEADER,
        PAIR * 5,
        "a" * 16385,
        HEADER + FIRST,
        HEADER + FIRST * 2,
        PAIR.replace("2023-09-28", "2023-09-29"),
        PAIR.replace("01012", "01020"),
        PAIR.replace("HAL", "OTHER"),
        PAIR.replace("independent", "Upstox"),
        PAIR.replace("independent", ""),
        PAIR.replace("independent", "id,other"),
        PAIR.replace("12346", "1.23"),
        PAIR.replace("210", "NaN"),
    ],
)
def test_bad_raw_reference_rejected(tmp_path, body):
    path = tmp_path / "raw-reference.csv"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        basis.read_references(path)


@pytest.fixture
def cli(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(CLI.parent))
    monkeypatch.setattr(sys, "argv", [str(CLI)])
    env = runpy.run_path(str(CLI))["main"].__globals__
    env.update(
        PRIVATE=tmp_path,
        check_paths=lambda: 0,
        fetch_pilot=Mock(return_value=PILOT),
        _prompt=Mock(return_value=TOKEN),
    )
    return env


def run(cli, *args):
    sys.argv[1:] = args
    return cli["main"]()


def january(cli, revised):
    days = january_sessions()
    keys = pd.MultiIndex.from_product([days, sorted(PILOT_SYMBOLS)], names=["date", "symbol"])
    equity = bars(keys)
    index = bars(days).drop(columns="volume")
    if revised:
        equity.iloc[0, 0:2] += 1
        index.iloc[:2, 3] += 1
    root = cli["PRIVATE"] / "january-pilot"
    root.mkdir()
    save_snapshot(
        root,
        equity,
        index,
        spec=cli["JANUARY_SPEC"],
        sessions=days,
        symbols=PILOT_SYMBOLS,
        observed_at=datetime(2026, 12, 27, tzinfo=UTC),
    )
    return root


@pytest.mark.parametrize("revised", [True, False])
def test_existing_january_is_read_only(cli, feed, revised, capsys):
    jan = january(cli, revised)
    before = {p.name: p.read_bytes() for p in jan.iterdir()}
    assert run(cli, "--private", "--events") == 0
    assert run(cli, "--private") == run(cli, "--audit") == 0
    assert {p.name: p.read_bytes() for p in jan.iterdir()} == before
    assert feed.call_count == 6
    cli["_prompt"].assert_called_once()
    out = capsys.readouterr().out
    assert "58 possible" in out and "No training" in out and out.count("NO_REFERENCE") == 6
    assert ("Equity rows 1 | Index rows 2" if revised else "Equity rows 0 | Index rows 0") in out
    assert TOKEN not in out and "12346" not in out


def test_reference_opt_in_and_event_failure_leave_archive_intact(cli, tmp_path, feed, capsys):
    assert run(cli, "--private", "--events", "--reference") == 1
    feed.assert_not_called()
    assert run(cli, "--private") == 0
    (tmp_path / "raw-reference.csv").write_text(PAIR, encoding="utf-8")
    assert run(cli, "--private", "--events", "--reference") == 0
    feed.side_effect = [bars(basis.CONTROLS["PFC"].days()), client.UpstoxError(TOKEN)]
    assert run(cli, "--private", "--events") == 1
    assert run(cli, "--audit") == 0
    out = capsys.readouterr().out
    assert "OHLC RESTATED_MATCH | Volume RAW_MATCH" in out and "HAL probe incomplete" in out
    assert TOKEN not in out and "12346" not in out and "independent" not in out


def test_offline_and_fail_closed_paths(cli, feed, capsys):
    assert run(cli) == 0
    assert run(cli, "--audit") == 1
    assert run(cli, "--reference") == 2
    cli["check_paths"] = lambda: 1
    assert run(cli, "--private") == 1
    cli["_prompt"].assert_not_called()
    cli["check_paths"] = lambda: 0
    cli["_prompt"].side_effect = getpass.GetPassWarning(TOKEN)
    assert run(cli, "--private") == 1
    feed.assert_not_called()
    assert TOKEN not in capsys.readouterr().out


def test_cache_corruption_does_not_trigger_a_refresh(cli, tmp_path, feed):
    assert run(cli, "--private") == 0
    file = next((tmp_path / "h1-2023").glob("*.parquet"))
    file.write_bytes(b"fictional corruption")
    assert run(cli, "--audit") == 1
    assert run(cli, "--private") == 1
    assert feed.call_count == 4
    cli["_prompt"].assert_called_once()
    assert file.read_bytes() == b"fictional corruption"
