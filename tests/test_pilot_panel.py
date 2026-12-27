"""Offline batch audit through the actual QuantLens V3 request builder and parser."""

import getpass
import runpy
import sys
from datetime import date
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import unquote

import pandas as pd
import pytest
import requests
from quantlens.data import upstox as client
from quantlens.data.nse import Stock

from horizon_five.data import history, upstox
from horizon_five.data.upstox import Pilot, PilotError

CLI = Path(__file__).resolve().parents[1] / "examples" / "check_upstox.py"
DAYS = (2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 23, 24, 25, 27, 30, 31)
EQUITIES = (
    Stock("TCS", "Test A", "NSE_EQ|INE467B01029"),
    Stock("ICICIBANK", "Test B", "NSE_EQ|INE090A01021"),
    Stock("RELIANCE", "Test C", "NSE_EQ|INE002A01018"),
)
INDEX = "NSE_INDEX|Nifty 50"
PILOT = Pilot(EQUITIES[::-1], INDEX)
KEYS = (*(s.instrument_key for s in EQUITIES), INDEX)
SECRET = "offline-secret-marker"


def response(key, start=1, end=31, *, status=200):
    level = 8510 + 100 * KEYS.index(key)
    volume = 0 if key == INDEX else 654321
    candles = [
        [f"2023-01-{d:02}T00:00:00+05:30", level, level + 50, level - 1, level + d, volume, 0]
        for d in reversed(DAYS)
        if start <= d <= end
    ]
    result = Mock(status_code=status, headers={}, text=SECRET)
    result.json.return_value = {"status": "success", "data": {"candles": candles}}
    return result


def replies():
    return [*(response(key) for key in KEYS), response(KEYS[0], 1, 16), response(KEYS[0], 17, 31)]


@pytest.fixture(autouse=True)
def http(monkeypatch):
    get = Mock(side_effect=replies())
    monkeypatch.setattr(client.requests, "get", get)
    monkeypatch.setattr(client, "_pace", Mock())
    monkeypatch.setattr(client, "sleep", Mock())
    return get


def run():
    return history.fetch_pilot_history(PILOT, read_token=lambda: SECRET)


def test_batch_contract_and_request_order(http):
    read = Mock(return_value=SECRET)
    result = history.fetch_pilot_history(PILOT, read_token=read)
    read.assert_called_once_with()
    bars, index = result.equities, result.benchmark
    dates = pd.DatetimeIndex([pd.Timestamp(2023, 1, d) for d in DAYS], name="date")
    expected = pd.MultiIndex.from_product(
        [dates, ["ICICIBANK", "RELIANCE", "TCS"]], names=["date", "symbol"]
    )
    assert bars.index.equals(expected) and bars.shape == (63, 5)
    assert index.index.equals(dates) and list(index.columns) == ["open", "high", "low", "close"]
    assert index["close"].tolist() == [8810 + d for d in DAYS]
    assert index.attrs["kind"] == "price_index" and index.attrs["instrument_key"] == INDEX
    assert bars.attrs["is_synthetic"] is False and bars.attrs["price_basis"] == "unverified"
    for i, stock in enumerate(EQUITIES):
        assert bars.xs(stock.symbol, level="symbol")["close"].tolist() == [
            8510 + 100 * i + d for d in DAYS
        ]
        meta = bars.attrs["instruments"][stock.symbol]
        assert meta["instrument_key"] == stock.instrument_key
        assert meta["fetched_at_utc"].endswith("+00:00")
    assert [p["expected_sessions"] for p in bars.attrs["partition_check"]] == [11, 10]
    assert SECRET not in repr(bars.attrs) + repr(index.attrs) + repr(result)
    assert "654321" not in repr(result)
    expected_calls = [(key, 1, 31) for key in KEYS] + [(KEYS[0], 1, 16), (KEYS[0], 17, 31)]
    for call, (key, start, end) in zip(http.call_args_list, expected_calls, strict=True):
        url = call.args[0]
        assert unquote(url) == (
            f"https://api.upstox.com/v3/historical-candle/{key}/days/1/"
            f"2023-01-{end:02}/2023-01-{start:02}"
        )
        assert "%7C" in url and " " not in url
        assert call.kwargs["headers"]["Authorization"] == f"Bearer {SECRET}"
        assert call.kwargs["allow_redirects"] is False
    assert client._pace.call_count == 6
    client.sleep.assert_not_called()


@pytest.mark.parametrize(
    "bad",
    [
        Pilot(EQUITIES[:-1], INDEX),
        Pilot((*EQUITIES, EQUITIES[0]), INDEX),
        Pilot((EQUITIES[0], Stock("ICICIBANK", "B", KEYS[2]), EQUITIES[2]), INDEX),
        Pilot(EQUITIES, "NSE_INDEX|Nifty Bank"),
    ],
)
def test_fail_before_input_or_network(bad, http):
    prompt = Mock()
    with pytest.raises(PilotError):
        history.fetch_pilot_history(bad, read_token=prompt)
    prompt.assert_not_called()
    http.assert_not_called()


def test_sealed_period_unreachable(http):
    with pytest.raises(PilotError, match="scope"):
        history._fetch_window("TCS", SECRET, date(2023, 1, 1), date(2024, 1, 1))
    http.assert_not_called()


@pytest.mark.parametrize("leg", range(6))
def test_missing_session_stops_entire_batch(leg, http):
    batch = replies()
    batch[leg].json.return_value["data"]["candles"].pop()
    http.side_effect = batch
    with pytest.raises(PilotError, match="missing 1"):
        run()
    assert http.call_count == leg + 1


@pytest.mark.parametrize("leg", [0, 1, 2])
def test_equity_zero_volume_stops_batch(leg, http):
    batch = replies()
    batch[leg].json.return_value["data"]["candles"][0][5] = 0
    http.side_effect = batch
    with pytest.raises(PilotError, match="zero equity volume"):
        run()
    assert http.call_count == leg + 1


@pytest.mark.parametrize("leg,column,delta", [(4, 4, 0.00001), (5, 5, 1), (5, 2, 1)])
def test_partition_revisions_are_detected(leg, column, delta, http):
    batch = replies()
    batch[leg].json.return_value["data"]["candles"][0][column] += delta
    http.side_effect = batch
    with pytest.raises(PilotError, match="Partition mismatch"):
        run()


@pytest.mark.parametrize("leg", [2, 3])
def test_recheck_final_objects_before_return(monkeypatch, leg, http):
    original = history._read_leg

    def changed(symbol, token, *args):
        bars = original(symbol, token, *args)
        return bars.iloc[1:] if http.call_count == leg + 1 else bars

    monkeypatch.setattr(history, "_read_leg", changed)
    with pytest.raises(PilotError, match="Combined equity|Benchmark dates"):
        run()
    assert http.call_count == 4


@pytest.mark.parametrize("reason", [requests.Timeout(SECRET), response(KEYS[1], status=503)])
def test_transient_retry_same_leg_once(reason, http):
    batch = replies()
    batch.insert(1, reason)
    http.side_effect = batch
    assert len(run().equities) == 63
    assert http.call_count == 7 and http.call_args_list[1] == http.call_args_list[2]
    client.sleep.assert_called_once_with(client.RETRY_DELAY)


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_stop_without_retry_after_denial_or_pause(http, status):
    stop = response(KEYS[2], status=status)
    if status == 503:
        stop.headers["Retry-After"] = "60"
    http.side_effect = [*replies()[:2], stop]
    with pytest.raises(PilotError, match="RELIANCE") as exc:
        run()
    assert SECRET not in str(exc.value)
    assert http.call_count == 3
    client.sleep.assert_not_called()


@pytest.mark.parametrize("mode", ["success", "blocked", "extra", "malformed"])
def test_cli_private_and_atomic(http, monkeypatch, capsys, mode):
    prompt = Mock(return_value=SECRET)
    directory = Mock(return_value=PILOT)
    monkeypatch.setattr(getpass, "getpass", prompt)
    monkeypatch.setattr(upstox, "fetch_pilot", directory)
    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: True))
    argv = [str(CLI), "--panel"]
    if mode == "extra":
        argv.append(SECRET)
    if mode == "blocked":
        http.side_effect = [replies()[0], response(KEYS[1], status=403)]
    if mode == "malformed":
        http.side_effect = RuntimeError(SECRET)
    monkeypatch.setattr(sys, "argv", argv)
    code = runpy.run_path(str(CLI))["main"]()
    out, err = capsys.readouterr()
    assert all(s not in out + err for s in (SECRET, "654321", "8510", *KEYS))
    if mode == "extra":
        assert code == 2
        directory.assert_not_called()
        prompt.assert_not_called()
        http.assert_not_called()
    elif mode == "success":
        assert code == 0 and "63 rows" in out and "21 aligned sessions" in out
        assert "partitions match" in out and "HOLD" in out
        prompt.assert_called_once()
    else:
        assert code == 1 and "FAIL" in out and "63 rows" not in out and "HOLD" not in out


def test_boundary_overlap_cannot_be_deduplicated(http):
    batch = replies()
    batch[5] = response(KEYS[0], 16, 31)
    http.side_effect = batch
    with pytest.raises(PilotError, match="TCS .*2023-01-17.*candle validation"):
        run()


def test_wrong_index_calendar_despite_correct_length(http):
    batch = replies()
    batch[3].json.return_value["data"]["candles"][0][0] = "2023-01-26T00:00:00+05:30"
    http.side_effect = batch
    with pytest.raises(PilotError, match="Nifty 50 .*missing 1 .* unexpected 1"):
        run()
    assert http.call_count == 4


def test_range_provider_limits_and_prompt(http):
    prompt = Mock(return_value=SECRET)
    provider = history.PilotRangeProvider(PILOT, prompt)
    for symbols, end in ((("TCS",), history.END), (upstox.PILOT_SYMBOLS, date(2024, 1, 1))):
        with pytest.raises(PilotError, match="scope"):
            provider.fetch_range(symbols=symbols, start=history.START, end=end)
    prompt.assert_not_called()
    http.assert_not_called()
    result = provider.fetch_range(
        symbols=upstox.PILOT_SYMBOLS, start=history.START, end=history.END
    )
    prompt.assert_called_once()
    assert result.equities.shape == (63, 5)
    assert result.benchmark.shape == (21, 4)
    assert result.retries is None and SECRET not in repr(provider) + repr(result)


@pytest.fixture
def pilot_cli(tmp_path, monkeypatch):
    # Use exactly the same synthetic HTTP responses as the Phase 4 pilot checks.
    monkeypatch.syspath_prepend(str(CLI.parent))
    env = runpy.run_path(str(CLI.with_name("sync_pilot.py")))["main"].__globals__
    env.update(
        ROOT=tmp_path / "private" / "pilot",
        check_paths=Mock(return_value=0),
        fetch_pilot=Mock(return_value=PILOT),
        _prompt=Mock(return_value=SECRET),
    )
    return env


def test_private_cli_persist_refresh_and_replay(pilot_cli, monkeypatch, capsys, http):
    ns = pilot_cli
    http.side_effect = [*replies()[:4], *(response(k, 27, 31) for k in KEYS), *replies()[:4]]
    for mode in (["--private"], ["--private"], ["--private", "--full"], ["--audit"]):
        monkeypatch.setattr(sys, "argv", ["sync_pilot.py", *mode])
        assert ns["main"]() == 0
    assert ns["_prompt"].call_count == 3 and ns["fetch_pilot"].call_count == 3
    assert http.call_count == 12
    assert all(c.args[0].endswith("2023-01-31/2023-01-27") for c in http.call_args_list[4:8])
    report = ns["audit_archive"](ns["ROOT"])
    assert report.snapshots == 1 and report.batches == 3
    assert len(list(ns["ROOT"].glob("*.parquet"))) == 2
    assert all(SECRET.encode() not in path.read_bytes() for path in ns["ROOT"].iterdir())
    out = capsys.readouterr().out
    assert out.count("HOLD") == 4
    assert all(s not in out for s in (SECRET, "654321", "8510", *KEYS))


@pytest.mark.parametrize("failure", ["extra", "boundary", "orphan", "denied", "cancel"])
def test_private_cli_redacts_and_stops(pilot_cli, monkeypatch, capsys, http, failure):
    ns = pilot_cli
    args = ["sync_pilot.py", "--private"]
    if failure == "extra":
        args.append(SECRET)
    elif failure == "boundary":
        ns["check_paths"].return_value = 1
    elif failure == "orphan":
        ns["ROOT"].mkdir(parents=True)
        (ns["ROOT"] / "test.parquet").write_bytes(b"invented")
    elif failure == "denied":
        http.side_effect = [response(KEYS[0], status=403)]
    else:
        ns["_prompt"].side_effect = KeyboardInterrupt
    monkeypatch.setattr(sys, "argv", args)
    assert ns["main"]() == (2 if failure == "extra" else 1)
    assert http.call_count == (1 if failure == "denied" else 0)
    assert SECRET not in capsys.readouterr().out
    assert not (ns["ROOT"] / "catalog.sqlite").exists()
