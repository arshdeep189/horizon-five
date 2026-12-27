"""Offline checks for instrument identity, credential isolation and a safe CLI."""

import getpass
import gzip
import io
import json
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest
from quantlens.data.nse import NSE_URL
from quantlens.data.upstox import NIFTY_INDEX

from horizon_five.data import upstox as api

CLI = Path(__file__).resolve().parents[1] / "examples" / "check_upstox.py"
MARKER = "FAKE_PRIVATE_VALUE"


@pytest.fixture
def directory() -> list[dict]:
    rows = []
    for i, symbol in enumerate(api.PILOT_SYMBOLS):
        isin = f"INE0000000{i}0"
        rows.append(
            dict(
                exchange="NSE",
                segment="NSE_EQ",
                instrument_type="EQ",
                trading_symbol=symbol,
                name=f"Fictional {i}",
                isin=isin,
                instrument_key=f"NSE_EQ|{isin}",
            )
        )
    rows.append(
        dict(
            exchange="NSE", segment="NSE_INDEX", instrument_type="INDEX", instrument_key=NIFTY_INDEX
        )
    )
    return rows


class Reply(io.BytesIO):
    status = 200


def quotes(pilot: api.Pilot) -> dict:
    return {
        "status": "success",
        "data": {
            str(i): {"instrument_token": key, "last_price": 9876.54}
            for i, key in enumerate(reversed(pilot.keys))
        },
    }


@pytest.fixture
def opener(monkeypatch) -> Mock:
    # A missing mock must never turn a unit test into a real network request.
    client = Mock()
    monkeypatch.setattr(api, "build_opener", Mock(return_value=client))
    monkeypatch.setattr(api.requests.Session, "send", client.send)
    return client


def quote_response(body: bytes, status: int = 200):
    response = api.requests.Response()
    response.status_code = status
    response.raw = io.BytesIO(body)
    return response


def test_strict_equity_selection_and_benchmark(directory) -> None:
    noise = [
        None,
        dict(directory[0], exchange="BSE"),
        dict(directory[0], instrument_type="BE"),
        dict(directory[0], trading_symbol="TCS-OTHER"),
        dict(directory[-1], instrument_key="NSE_INDEX|Other"),
    ]
    pilot = api.resolve_pilot(noise + directory[::-1])
    assert tuple(stock.symbol for stock in pilot.equities) == api.PILOT_SYMBOLS
    assert pilot.benchmark == NIFTY_INDEX and len(set(pilot.keys)) == 4


@pytest.mark.parametrize("field", ["isin", "instrument_key", "trading_symbol", "instrument_type"])
def test_incomplete_or_inconsistent_identity(directory, field) -> None:
    directory[1][field] = None
    with pytest.raises(api.PilotError):
        api.resolve_pilot(directory)


def test_ambiguity_and_wrong_format_fail(directory) -> None:
    shared = dict(directory[0], trading_symbol=api.PILOT_SYMBOLS[1])
    for bad in (
        {},
        directory[:-1],
        directory + [directory[-1]],
        directory + [directory[0]],
        directory + [shared],
        [directory[0], shared, *directory[2:]],
    ):
        with pytest.raises(api.PilotError):
            api.resolve_pilot(bad)


@pytest.mark.parametrize("compressed", [True, False])
def test_auth_header_only_on_quote_get(opener, directory, compressed) -> None:
    pilot = api.resolve_pilot(directory)
    data = json.dumps(directory).encode()
    opener.open.return_value = Reply(gzip.compress(data) if compressed else data)
    opener.send.return_value = quote_response(json.dumps(quotes(pilot)).encode())
    assert api.check_quote_access(api.fetch_pilot(), token=MARKER) is None
    public = opener.open.call_args.args[0]
    private = opener.send.call_args.args[0]
    assert public.full_url == NSE_URL
    assert public.get_header("Authorization") is None
    assert private.headers["Authorization"] == f"Bearer {MARKER}"
    assert opener.send.call_args.kwargs["allow_redirects"] is False
    assert opener.send.call_args.kwargs["timeout"] == (8, 30)
    assert public.get_method() == private.method == "GET"
    assert MARKER not in private.url
    url = urlsplit(private.url)
    assert (url.scheme, url.netloc, url.path) == ("https", "api.upstox.com", "/v3/market-quote/ltp")
    assert parse_qs(url.query) == {"instrument_key": [",".join(pilot.keys)]}
    assert all(call.kwargs["timeout"] > 0 for call in opener.open.call_args_list)
    handler = api.build_opener.call_args.args[0]
    assert handler.redirect_request(private, None, 302, "", {}, "https://example.org") is None


@pytest.mark.parametrize("raw", [b"not JSON", b"\x1f\x8b\x00"])
def test_malformed_directory(opener, raw) -> None:
    opener.open.return_value = Reply(raw)
    with pytest.raises(api.PilotError, match="directory"):
        api.fetch_pilot()


def test_size_bound_includes_decompressed_bytes(opener, monkeypatch) -> None:
    monkeypatch.setattr(api, "_DIRECTORY_LIMIT", 100)
    for payload in (b"x" * 101, gzip.compress(b"x" * 1000)):
        opener.open.return_value = Reply(payload)
        with pytest.raises(api.PilotError, match="size"):
            api.fetch_pilot()


@pytest.mark.parametrize("bad", ["", "Bearer test", "abc\n123", "é", None])
def test_invalid_token_never_sent(opener, directory, bad) -> None:
    with pytest.raises(api.PilotError, match="Analytics"):
        api.check_quote_access(api.resolve_pilot(directory), token=bad)
    opener.open.assert_not_called()
    opener.send.assert_not_called()


@pytest.mark.parametrize("code", [301, 401, 403, 429, 500])
def test_http_error_safe_and_no_retry(opener, directory, code) -> None:
    opener.open.side_effect = HTTPError(MARKER, code, MARKER, {}, io.BytesIO(MARKER.encode()))
    with pytest.raises(api.PilotError):
        api.fetch_pilot()
    opener.send.return_value = quote_response(MARKER.encode(), code)
    with pytest.raises(api.PilotError) as caught:
        api.check_quote_access(api.resolve_pilot(directory), token=MARKER)
    assert MARKER not in str(caught.value)
    assert opener.open.call_count == opener.send.call_count == 1


def test_network_failure_and_unexpected_status(opener) -> None:
    partial = Reply()
    partial.status = 206
    opener.open.side_effect = [TimeoutError(MARKER), partial]
    for expected in ("Network", "Unexpected"):
        with pytest.raises(api.PilotError, match=expected):
            api.fetch_pilot()


def test_malformed_and_incomplete_quotes(opener, directory) -> None:
    pilot = api.resolve_pilot(directory)
    for payload in (b"?", b"[]", b'{"status":"error"}', b'{"status":"success","data":{}}'):
        opener.send.return_value = quote_response(payload)
        with pytest.raises(api.PilotError):
            api.check_quote_access(pilot, token=MARKER)


@pytest.mark.parametrize("bad", [False, 0, -10, None, "100", float("inf"), float("nan")])
def test_quote_identity_and_price_checks(opener, directory, bad) -> None:
    pilot = api.resolve_pilot(directory)
    payload = quotes(pilot)
    for item in (None, {}, payload["data"]["1"], dict(payload["data"]["0"], last_price=bad)):
        payload["data"]["0"] = item
        opener.send.return_value = quote_response(json.dumps(payload).encode())
        with pytest.raises(api.PilotError):
            api.check_quote_access(pilot, token=MARKER)


def cli(monkeypatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", [str(CLI), *args])
    return runpy.run_path(str(CLI))["main"]()


def test_directory_only_and_extra_args_never_prompt(monkeypatch, opener, directory, capsys) -> None:
    prompt = Mock()
    monkeypatch.setattr(getpass, "getpass", prompt)
    opener.open.return_value = Reply(json.dumps(directory).encode())
    assert cli(monkeypatch, "--live", MARKER) == 2
    assert cli(monkeypatch, "--directory") == 0
    prompt.assert_not_called()
    assert opener.open.call_count == 1
    assert MARKER not in capsys.readouterr().out


def test_live_cli_hides_secrets_and_prices(monkeypatch, opener, directory, capsys) -> None:
    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: True))
    monkeypatch.setattr(getpass, "getpass", lambda _: MARKER)
    opener.open.return_value = Reply(json.dumps(directory).encode())
    opener.send.return_value = quote_response(
        json.dumps(quotes(api.resolve_pilot(directory))).encode()
    )
    assert cli(monkeypatch, "--live") == 0
    output = capsys.readouterr()
    assert "4/4" in output.out
    assert all(s not in output.out + output.err for s in (MARKER, "9876.54", "INE000"))


@pytest.mark.parametrize("error", [getpass.GetPassWarning, KeyboardInterrupt, RuntimeError])
def test_cli_cancellation_and_errors(monkeypatch, opener, directory, capsys, error) -> None:
    monkeypatch.setattr(getpass, "getpass", Mock(side_effect=error(MARKER)))
    opener.open.side_effect = [Reply(json.dumps(directory).encode()) for _ in range(2)]
    for tty in (True, False):
        monkeypatch.setattr(sys, "stdin", Mock(isatty=Mock(return_value=tty)))
        assert cli(monkeypatch, "--live") == 1
    assert opener.open.call_count == 2
    output = capsys.readouterr()
    assert MARKER not in output.out + output.err


@pytest.mark.parametrize(
    "status,field,code,expected",
    [
        (401, "errorCode", "UDAPI100050", "UDAPI100050"),
        (403, "error_code", "UDAPI100067", "UDAPI100067"),
        (403, "errorCode", "UDAPI100050" + MARKER, "No recognized provider code"),
    ],
)
def test_access_diagnostic_redacts_free_text(opener, directory, status, field, code, expected):
    body = json.dumps({"errors": [{field: code, "message": MARKER}]}).encode()
    opener.send.return_value = quote_response(body, status)
    with pytest.raises(api.PilotError) as caught:
        api.check_quote_access(api.resolve_pilot(directory), token=MARKER)
    assert str(caught.value) == f"Access denied (HTTP {status}) | {expected}"


def test_quote_size_and_timeout(opener, directory):
    pilot = api.resolve_pilot(directory)
    opener.send.side_effect = [quote_response(b"a" * 65537), api.requests.Timeout(MARKER)]
    for reason in ("size", "Network"):
        with pytest.raises(api.PilotError, match=reason):
            api.check_quote_access(pilot, token=MARKER)
