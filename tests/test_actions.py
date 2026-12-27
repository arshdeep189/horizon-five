"""Offline corporate action checks, including simulated private runs."""

import json
import runpy
import sys
from datetime import UTC, date, datetime
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from quantlens.data.nse import Stock
from quantlens.data.upstox import NIFTY_INDEX

from horizon_five.data import action_feed as feed
from horizon_five.data.actions import bonus_factor, check_tcs, split_factor
from horizon_five.data.upstox import Pilot, PilotError

CLI = Path(__file__).resolve().parents[1] / "examples" / "check_actions.py"
PILOT = Pilot(
    (
        Stock("TCS", "Test A", "NSE_EQ|INE467B01029"),
        Stock("ICICIBANK", "Test B", "NSE_EQ|INE090A01021"),
        Stock("RELIANCE", "Test C", "NSE_EQ|INE002A01018"),
    ),
    NIFTY_INDEX,
)
TOKEN = "not-a-real-token"


def test_counts_are_different_conventions():
    split = split_factor(new_shares=2, old_shares=1)
    reverse = split_factor(new_shares=1, old_shares=5)
    bonus = bonus_factor(extra_shares=1, held_shares=2)
    assert (split, reverse, bonus) == (2, Fraction(1, 5), Fraction(3, 2))
    assert split * bonus == 3
    assert 1000 / split * (75 * split) == 1000 * 75
    assert 100 * bonus / 150 - 1 == 0
    assert 510 * split / 1000 == Fraction(510, 500)


@pytest.mark.parametrize("bad", [0, -1, True, 1.0, None, "2"])
def test_reject_bad_counts(bad):
    with pytest.raises(ValueError):
        split_factor(new_shares=bad, old_shares=1)
    with pytest.raises(ValueError):
        bonus_factor(extra_shares=1, held_shares=bad)


def detail(name, value):
    return {"name": name, "value": value}


def dividend(amount=8, **changes):
    return {
        "name": "Dividend",
        "amount": amount,
        "expiry_date": "16 Jan 2023",
        "ratio": None,
        "event_details": [
            detail("Ex dividend date", "2023-01-16"),
            detail("Record date", "17 Jan 2023"),
            detail("Announcement date", "9 Jan 2023"),
            detail("Amount", str(amount)),
            detail("Details", "discard-me"),
        ],
        **changes,
    }


def payload(*rows):
    return {"status": "success", "data": list(rows)}


def check(*rows):
    return check_tcs(feed.january_events(payload(*rows)))


@pytest.mark.parametrize(
    ("amounts", "result"),
    [
        ([67, 8.0], "components"),
        ([75], "total only"),
        ([], "review"),
        ([8], "review"),
        ([8, 8, 67], "review"),
        ([67, 8, 75], "review"),
        ([10, 65], "review"),
        ([75, 75], "review"),
    ],
)
def test_reference_requires_exact_multiplicity(amounts, result):
    assert check(*(dividend(a) for a in amounts)) == result


@pytest.mark.parametrize(
    "row",
    [
        dividend(75, expiry_date="17 Jan 2023", event_details=[]),
        dividend(75, event_details=[detail("Record date", "16 Jan 2023")]),
        dividend(75, event_details=[detail("Announcement date", "10 Jan 2023")]),
        dividend(75, ratio="1:1"),
        dividend(name="Rights", event_details=[]),
        dividend(name="Split", ratio="2:1", event_details=[]),
        dividend(name="Bonus", ratio="1:2", event_details=[]),
        dividend(name="Demerger", event_details=[]),
    ],
)
def test_unverified_or_conflicting_events(row):
    assert check(row) == "review"


def test_dates_filter_before_amount_or_other_fields():
    result = feed.january_events(
        payload(
            {"expiry_date": "31 Dec 2022"},
            dividend(5.55),
            {"expiry_date": "01 Feb 2023"},
            {"expiry_date": "15 May 2025"},
        )
    )
    assert len(result) == 1
    assert result[0].effective == date(2023, 1, 16)
    assert result[0].explicit_ex and result[0].cash == Decimal("5.55")
    assert "5.55" not in repr(result)
    assert not feed.january_events(payload(dividend(event_details=[])))[0].explicit_ex


@pytest.mark.parametrize(
    "response",
    [
        None,
        {"status": "error", "data": []},
        {"status": "success", "data": {}},
        payload(None),
        payload({}),
        payload({"expiry_date": "2023-02-30"}),
        payload({"expiry_date": "13 XYZ 2023"}),
        payload({"expiry_date": None}),
        payload(dividend(expiry_date="26 Jan 2023")),
        payload(dividend(expiry_date="7 Jan 2023")),
        payload(dividend(event_details={})),
        payload(dividend(event_details=[None])),
        payload(dividend(event_details=[detail("Amount", "67")])),
        payload(dividend(event_details=[detail("Ex-date", "17 Jan 2023")])),
        payload(dividend(event_details=[detail("Record date", "17 Jan 2023")] * 2)),
        payload(dividend(ratio="private-text")),
        payload(dividend(0)),
        payload(dividend(-1)),
        payload(dividend(True)),
        payload(dividend("NaN")),
        payload(dividend(None)),
    ],
)
def test_reject_invalid_responses(response):
    with pytest.raises(PilotError):
        feed.january_events(response)


def reply(data, code=200):
    response = requests.Response()
    response.status_code = code
    response._content = data if isinstance(data, bytes) else json.dumps(data).encode()
    response._content_consumed = True
    return response


@pytest.fixture
def transport(monkeypatch):
    mock = Mock()
    monkeypatch.setattr(requests.Session, "get", mock)
    return mock


def test_evidence_is_separate_and_order_invariant(transport, tmp_path):
    root = tmp_path / "private" / "actions"

    def batch(a, b):
        transport.side_effect = [
            reply(payload(dividend(a), dividend(b), dividend(999, expiry_date="10 Jan 2025"))),
            reply(payload()),
            reply(payload()),
        ]
        return feed.collect(PILOT, TOKEN, root=root)

    assert batch(8, 67) == ("components", False)
    assert [call.args[0] for call in transport.call_args_list] == [
        f"https://api.upstox.com/v2/fundamentals/{isin}/corporate-actions"
        for isin in ("INE467B01029", "INE090A01021", "INE002A01018")
    ]
    for call in transport.call_args_list:
        assert call.kwargs["allow_redirects"] is False
        assert call.kwargs["headers"]["Authorization"] == f"Bearer {TOKEN}"
        assert call.kwargs["timeout"] and call.kwargs["stream"]
    (path,) = root.iterdir()
    raw = path.read_bytes()
    assert path.stem == sha256(raw).hexdigest()
    assert all(word not in raw for word in (TOKEN.encode(), b"discard-me", b"2025-01-10"))
    data = json.loads(raw)
    assert datetime.fromisoformat(data["observed_at"]).tzinfo == UTC
    content = data["content"]
    assert data["content_sha256"] == sha256(feed._encode(content)).hexdigest()
    assert content["securities"]["ICICIBANK"]["events"] == []
    assert len(content["securities"]["TCS"]["events"]) == 2
    assert batch(67, 8) == ("components", False)
    assert batch(67, 9) == ("review", False)
    assert len({json.loads(p.read_bytes())["content_sha256"] for p in root.iterdir()}) == 2
    assert path.read_bytes() == raw


@pytest.mark.parametrize(
    "error",
    [
        reply(b"private", 403),
        reply(b"", 302),
        reply(b"", 429),
        reply(b"", 500),
        reply(b"private"),
        reply(b"x" * (2 * 1024 * 1024 + 1)),
        requests.Timeout(TOKEN),
        reply({"status": "error", "detail": TOKEN}),
    ],
)
def test_failed_batch_never_saved(transport, tmp_path, error):
    transport.side_effect = [reply(payload()), error]
    with pytest.raises(PilotError, match="ICICIBANK") as exc:
        feed.collect(PILOT, TOKEN, root=tmp_path / "actions")
    assert TOKEN not in str(exc.value) and "private" not in str(exc.value)
    assert transport.call_count == 2
    assert not list(tmp_path.iterdir())


def test_reject_wrong_identity_credentials_or_path(transport, tmp_path, monkeypatch):
    root = tmp_path / "actions"
    with pytest.raises(PilotError):
        feed.collect(Pilot((), NIFTY_INDEX), TOKEN, root=root)
    with pytest.raises(PilotError):
        feed.collect(PILOT, "bad token", root=root)
    monkeypatch.setattr(Path, "is_junction", lambda path: path == root)
    with pytest.raises(PilotError):
        feed.collect(PILOT, TOKEN, root=root)
    transport.assert_not_called()


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(CLI.parent))
    monkeypatch.setattr(sys, "argv", [str(CLI), "--private"])
    main = runpy.run_path(str(CLI))["main"]
    main.__globals__.update(
        ROOT=tmp_path / "actions",
        check_paths=lambda: 0,
        fetch_pilot=lambda: PILOT,
        _prompt=Mock(return_value=TOKEN),
    )
    return main


def test_offline_and_rejected_modes(cli, monkeypatch, transport, capsys):
    monkeypatch.setattr(sys, "argv", [str(CLI)])
    assert cli() == 0
    assert capsys.readouterr().out.count("PASS |") == 3
    monkeypatch.setattr(sys, "argv", [str(CLI), TOKEN])
    assert cli() == 2
    assert TOKEN not in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [str(CLI), "--private"])
    cli.__globals__["check_paths"] = lambda: 1
    assert cli() == 1
    cli.__globals__["_prompt"].assert_not_called()
    transport.assert_not_called()


@pytest.mark.parametrize(
    ("cash", "other", "expect", "message"),
    [
        ([67, 8], False, 0, "both cash"),
        ([75], False, 1, "combined"),
        ([], False, 1, "missing"),
        ([67, 8], True, 1, "Additional"),
    ],
)
def test_private_mode(cli, transport, capsys, cash, other, expect, message):
    transport.side_effect = [
        reply(payload(*(dividend(x) for x in cash))),
        reply(payload(dividend()) if other else payload()),
        reply(payload()),
    ]
    assert cli() == expect
    out = capsys.readouterr().out
    assert message in out and "HOLD" in out and TOKEN not in out


@pytest.mark.parametrize("err", [requests.Timeout(TOKEN), OSError(TOKEN)])
def test_no_raw_diagnostics(cli, transport, capsys, err):
    transport.side_effect = err
    assert cli() == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and TOKEN not in out


@pytest.mark.parametrize(
    ("exc", "category"),
    [
        (requests.ConnectTimeout(TOKEN), "Connect timeout"),
        (requests.ReadTimeout(TOKEN), "Read timeout"),
        (requests.exceptions.ProxyError(TOKEN), "Proxy error"),
        (requests.exceptions.SSLError(TOKEN), "TLS error"),
        (requests.ConnectionError(TOKEN), "Connection error"),
        (requests.exceptions.ChunkedEncodingError(TOKEN), "Interrupted download"),
        (requests.exceptions.ContentDecodingError(TOKEN), "Response decoding error"),
        (OSError(TOKEN), "configuration error"),
    ],
)
def test_safe_transport_category(cli, transport, capsys, exc, category):
    transport.side_effect = exc
    assert cli() == 1
    out = capsys.readouterr().out
    assert "FAIL | TCS" in out and category in out and TOKEN not in out
    assert transport.call_count == 1


def test_quote_transport_parity_and_wrapped_timeout(cli, monkeypatch, capsys):
    def simulate(session, url, **kwargs):
        assert session.trust_env and session.verify is True
        assert kwargs["timeout"] == (8, 30) and kwargs["allow_redirects"] is False
        request = requests.Request("GET", url, headers=kwargs["headers"]).prepare()
        assert kwargs["auth"](request).headers["Authorization"] == f"Bearer {TOKEN}"
        raise requests.ConnectionError(TOKEN) from requests.ReadTimeout(TOKEN)

    monkeypatch.setattr(requests.Session, "get", simulate)
    assert cli() == 1
    out = capsys.readouterr().out
    assert "Read timeout" in out and TOKEN not in out


def test_exception_chain_is_bounded(cli, transport, capsys):
    exc = requests.ConnectionError(TOKEN)
    exc.__context__ = exc
    transport.side_effect = exc
    assert cli() == 1
    out = capsys.readouterr().out
    assert "Connection error" in out and TOKEN not in out
