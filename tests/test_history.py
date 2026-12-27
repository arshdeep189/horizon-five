"""Exercise the real QuantLens parser and provider with invented candles only."""

import getpass
import runpy
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
import requests
from quantlens.data import upstox as client
from quantlens.data.nse import Stock

from horizon_five.data import history, upstox
from horizon_five.data.providers import DailyBarProvider
from horizon_five.data.upstox import Pilot, PilotError
from horizon_five.data.validation import OHLCV

CLI = Path(__file__).resolve().parents[1] / "examples" / "check_upstox.py"
DAYS = (2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 23, 24, 25, 27, 30, 31)
KEY = "NSE_EQ|INE467B01029"
MARKER = "dummy-private-input"
RANGE = dict(symbols=("TCS",), start=date(2023, 1, 1), end=date(2023, 1, 31))
PILOT = Pilot((Stock("OTHER", "Other", "OTHER"), Stock("TCS", "Example", KEY)), client.NIFTY_INDEX)


@pytest.fixture
def rows():
    return [
        [f"2023-01-{day:02}T00:00:00+05:30", 919.25, 950, 900, 920 + day / 10, 123456, 0]
        for day in reversed(DAYS)
    ]


@pytest.fixture(autouse=True)
def http(monkeypatch, rows):
    reply = Mock(status_code=200, headers={})
    reply.json.return_value = {"status": "success", "data": {"candles": rows}}
    get = Mock(return_value=reply)
    monkeypatch.setattr(client.requests, "get", get)
    monkeypatch.setattr(client, "sleep", lambda _: None)
    monkeypatch.setattr(client, "_pace", lambda: None)
    return get


def fetch():
    provider: DailyBarProvider = history.TcsPilotProvider(PILOT, lambda: MARKER)
    return provider.fetch(**RANGE)


def test_v3_request_and_local_session_index(http, rows):
    rows[-1][0] = "2023-01-01T18:30:00Z"  # 2 January in India
    before = datetime.now(UTC)
    bars = fetch()
    http.assert_called_once_with(
        "https://api.upstox.com/v3/historical-candle/NSE_EQ%7CINE467B01029/days/1/2023-01-31/2023-01-01",
        headers={"Accept": "application/json", "Authorization": f"Bearer {MARKER}"},
        timeout=(5, 20),
        allow_redirects=False,
    )
    assert list(bars.index.names) == ["date", "symbol"]
    assert list(bars.index) == [(pd.Timestamp(2023, 1, d), "TCS") for d in DAYS]
    assert tuple(bars.columns) == OHLCV
    assert bars["close"].tolist() == [920 + d / 10 for d in DAYS]
    assert bars["volume"].tolist() == [123456] * 21
    meta = bars.attrs
    assert not meta["is_synthetic"] and meta["source"] == "upstox.v3.historical-candle"
    assert meta["instrument_key"] == KEY and MARKER not in repr(meta)
    assert (meta["requested_start"], meta["requested_end"]) == ("2023-01-01", "2023-01-31")
    assert before <= datetime.fromisoformat(meta["fetched_at_utc"]) <= datetime.now(UTC)
    assert meta["price_basis"] == meta["volume_basis"] == "unverified"
    assert meta["expected_sessions"] == 21 and meta["zero_volume_rows"] == 0


@pytest.mark.parametrize(
    "change",
    [{"start": date(2022, 12, 31)}, {"end": date(2024, 1, 1)}, {"symbols": ("TCS", "RELIANCE")}],
)
def test_reject_scope_before_prompt(change, http):
    read = Mock()
    with pytest.raises(PilotError, match="January 2023"):
        history.TcsPilotProvider(PILOT, read).fetch(**(RANGE | change))
    read.assert_not_called()
    http.assert_not_called()


@pytest.mark.parametrize("stocks", [(), (Stock("TCS", "Other", "BAD"),), PILOT.equities * 2])
def test_historical_key_before_prompt(stocks, http):
    read = Mock()
    with pytest.raises(PilotError, match="ISIN"):
        history.TcsPilotProvider(Pilot(stocks, client.NIFTY_INDEX), read).fetch(**RANGE)
    read.assert_not_called()
    http.assert_not_called()


def test_invalid_header(http):
    with pytest.raises(PilotError, match="raw Analytics"):
        history.TcsPilotProvider(PILOT, lambda: "Bearer " + MARKER).fetch(**RANGE)
    http.assert_not_called()


def test_missing(rows):
    rows.pop()
    with pytest.raises(PilotError, match="missing 1 .* unexpected 0"):
        fetch()


def test_correct_count_wrong_calendar(rows):
    rows[0][0] = "2023-01-26T00:00:00+05:30"
    assert len(rows) == 21
    with pytest.raises(PilotError, match="missing 1 .* unexpected 1"):
        fetch()


@pytest.mark.parametrize(
    "index,value",
    [
        (0, "2023-01-30T00:00:00+05:30"),
        (0, "2023-01-31"),
        (0, "2023-02-01T00:00:00+05:30"),
        (1, True),
        (2, 905),
        (3, 0),
        (4, float("inf")),
        (5, -1),
        (5, 1.5),
    ],
)
def test_candle_rejection(rows, index, value):
    rows[0][index] = value
    with pytest.raises(PilotError, match="candle validation"):
        fetch()


def test_invalid_panel_schema(monkeypatch):
    monkeypatch.setattr(history, "fetch_daily_candles", Mock(return_value=pd.DataFrame()))
    with pytest.raises(PilotError, match="schema"):
        fetch()


@pytest.mark.parametrize(
    "status,attempts,reason",
    [
        (401, 1, "access denied"),
        (403, 1, "access denied"),
        (429, 1, "rate limited"),
        (503, 2, "temporarily unavailable"),
        (302, 1, "HTTP"),
    ],
)
def test_bounded_attempts_and_no_provider_body(http, status, attempts, reason):
    http.return_value.status_code = status
    http.return_value.text = MARKER
    with pytest.raises(PilotError, match=reason) as err:
        fetch()
    assert MARKER not in str(err.value)
    assert http.call_count == attempts
    http.return_value.json.assert_not_called()


@pytest.mark.parametrize(
    "error,reason",
    [(requests.exceptions.SSLError(MARKER), "TLS"), (client.UpstoxBlocked(MARKER), "blocked")],
)
def test_redact_errors(http, error, reason):
    http.side_effect = error
    with pytest.raises(PilotError, match=reason) as err:
        fetch()
    assert MARKER not in str(err.value)
    http.assert_called_once()


@pytest.mark.parametrize(
    "mode,code,expected", [("ok", 0, "HOLD"), ("zero", 1, "REVIEW"), ("invalid", 1, "FAIL")]
)
def test_local_history_command(monkeypatch, rows, mode, code, expected, capsys, http):
    if mode == "zero":
        rows[0][5] = 0
    if mode == "invalid":
        rows[0][0] = MARKER
    prompt = Mock(return_value=MARKER)
    quote = Mock()
    monkeypatch.setattr(upstox, "fetch_pilot", lambda: PILOT)
    monkeypatch.setattr(upstox, "check_quote_access", quote)
    monkeypatch.setattr(sys, "argv", [str(CLI), "--history"])
    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: True))
    monkeypatch.setattr(getpass, "getpass", prompt)
    assert runpy.run_path(str(CLI))["main"]() == code
    output = capsys.readouterr()
    assert expected in output.out
    if mode == "ok":
        assert "21/21 sessions" in output.out
    assert all(s not in output.out + output.err for s in (MARKER, KEY, "919.25", "123456"))
    prompt.assert_called_once()
    http.assert_called_once()
    quote.assert_not_called()
