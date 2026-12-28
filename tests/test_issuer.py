"""No network, credentials or actual monthly price and volume observations."""

import getpass
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from horizon_five.data import action_review, development
from horizon_five.data.action_review import fetch_review, review_h1
from horizon_five.data.history import january_sessions
from horizon_five.data.issuer import (
    Comparison,
    compare_month,
    fetch_january_probe,
    parse_line,
)
from horizon_five.data.upstox import PILOT_SYMBOLS, PilotError

PILOT = "2023-01 | TCS 105 95 2100 | RELIANCE 110 90 2100 | ICICIBANK 105 95 2100"
ALL = PILOT + " | PFC 137.50 112.50 125 | HAL 220 180"
REFS = parse_line(ALL)
CLI = Path(__file__).resolve().parents[1] / "examples" / "check_issuer.py"
MARKER = "fake-test-token"


def prices(symbol, **overrides):
    days = january_sessions()
    idx = pd.MultiIndex.from_product([days, [symbol]], names=["date", "symbol"])
    data = pd.DataFrame(dict(open=100.0, high=110.0, low=90.0, close=100.0, volume=100), index=idx)
    data.iloc[0, 3], data.iloc[1, 3] = 105.0, 95.0
    return data.assign(**overrides)


@pytest.mark.parametrize(
    "line",
    [
        "",
        "a" * 513,
        ALL.replace("2023-01", "2023-02"),
        PILOT + "|",
        PILOT + "|TCS 1 1 1",
        PILOT + "|FAKE 1 1 1",
        PILOT.replace("105 95", "95 105"),
        PILOT.replace("105", "NaN"),
        PILOT.replace("105", "1.235"),
        PILOT.replace("95", "0"),
        PILOT.replace("2100", "100.5"),
        PILOT.replace("2100", "2,100"),
        PILOT.replace("2100", "0"),
        PILOT.replace("2100", ""),
        PILOT + "|HAL 10 9",
        ALL.replace("125 |", "170 |"),
        ALL + " 100",
        PILOT.replace("2100", "1e6"),
    ],
)
def test_reject_malformed_or_incomplete_line(line):
    with pytest.raises(ValueError):
        parse_line(line)


def test_reference_suppresses_values_and_cannot_change_month():
    assert "2100" not in repr(REFS["TCS"])
    assert set(parse_line(PILOT)) == set(PILOT_SYMBOLS)
    with pytest.raises(ValueError, match="symbol"):
        compare_month(prices("OTHER"), replace(REFS["TCS"], symbol="OTHER"))
    with pytest.raises(ValueError, match="share count"):
        compare_month(prices("TCS"), replace(REFS["TCS"], shares=None))


@pytest.mark.parametrize("symbol", PILOT_SYMBOLS)
def test_close_vs_intraday_and_independent_volume(symbol):
    original = prices(symbol)
    copy = original.copy(deep=True)
    assert compare_month(original, REFS[symbol]) == Comparison(
        "REPORT_MATCH", "TOTAL_MATCH", "NOT_TESTED"
    )
    pd.testing.assert_frame_equal(original, copy)
    changed = original.assign(high=111.0, volume=99)
    price = "MIXED_DIFFERENCE" if symbol == "RELIANCE" else "REPORT_MATCH"
    assert compare_month(changed, REFS[symbol]) == Comparison(price, "TOTAL_BELOW", "NOT_TESTED")
    changed = original.assign(volume=101)
    assert compare_month(changed, REFS[symbol]).volume == "TOTAL_ABOVE"


@pytest.mark.parametrize("scale,result", [(2, "ALL_HIGHER"), (0.5, "ALL_LOWER")])
def test_both_extremes_direction(scale, result):
    frame = prices("TCS")
    frame.iloc[:, :4] *= scale
    assert compare_month(frame, REFS["TCS"]).price == result


@pytest.mark.parametrize("symbol", ["PFC", "HAL"])
def test_divisibility_is_never_positive_evidence(symbol):
    frame = prices(symbol)
    ref = REFS[symbol]
    assert compare_month(frame, ref) == Comparison("FACTOR_MATCH", "NO_REFERENCE", "NOT_RULED_OUT")
    frame.iloc[-1, 4] = 101
    assert compare_month(frame, ref) == Comparison("FACTOR_MATCH", "NO_REFERENCE", "RULED_OUT")


def test_pfc_checks_final_close_and_hal_checks_both_extremes():
    pfc = prices("PFC")
    pfc.iloc[-1, 3] = 101
    assert compare_month(pfc, REFS["PFC"]).price != "FACTOR_MATCH"
    line = ALL.replace("HAL 220 180", "HAL 220.01 179.99")
    assert compare_month(prices("HAL"), parse_line(line)["HAL"]).price == "FACTOR_MATCH"
    assert compare_month(prices("HAL", high=110.02), REFS["HAL"]).price != "FACTOR_MATCH"
    penny = parse_line(ALL.replace("HAL 220 180", "HAL 0.01 0.01"))["HAL"]
    tiny = prices("HAL", open=0.01, high=0.01, low=0.01, close=0.01)
    assert compare_month(tiny, penny).price == "AMBIGUOUS"


@pytest.mark.parametrize(
    "data",
    [
        prices("TCS").iloc[1:],
        prices("TCS", volume=0),
        prices("TCS", volume=0.5),
        prices("ICICIBANK"),
        prices("TCS").iloc[::-1],
        prices("TCS", open=0),
    ],
)
def test_no_silent_repair(data):
    with pytest.raises(ValueError):
        compare_month(data, REFS["TCS"])


def payload(*rows):
    return {"status": "success", "data": list(rows)}


def event(stamp="2023-01-16", amount=8, **kwargs):
    return dict(
        {
            "name": "Dividend",
            "expiry_date": stamp,
            "amount": amount,
            "event_details": [{"name": "Ex-dividend date", "value": stamp}],
        },
        **kwargs,
    )


def tcs(*rows):
    return review_h1("TCS", payload(*rows))


def test_h1_cash_events_match_with_extra_events_preserved():
    report = tcs(event(amount=67), event("2023-06-15", 24), event())
    assert report == "January COMPONENTS_MATCH | June CASH_MATCH"
    assert "ADDITIONAL_EVENTS" in tcs(event("2023-04-03", name="Merger"))
    assert tcs() == "January MISSING | June MISSING"
    assert tcs(event("2022-11-11"), event("2023-07-03")) == tcs()
    assert review_h1("RELIANCE", payload()) == "NO_ROWS_UNVERIFIED"
    assert review_h1("ICICIBANK", payload(event())) == "EVENTS_REQUIRE_REVIEW"


@pytest.mark.parametrize(
    "rows,outcome",
    [
        ([event(amount=75)], "January COMBINED_ONLY"),
        ([event(), event()], "January REVIEW"),
        ([event(), event(amount=67, event_details=[])], "January REVIEW"),
        ([event("2023-06-15", 24)] * 2, "June REVIEW"),
        ([event("2023-06-15", 24, event_details=[])], "June REVIEW"),
        ([event("2023-06-14", 24)], "June REVIEW"),
        ([event("2023-06-15", 25)], "June REVIEW"),
        ([event("2023-06-15", 24, name="Rights")], "June REVIEW"),
        ([event("2023-06-15", 24, ratio="2:1")], "June REVIEW"),
    ],
)
def test_cash_totals_alone_are_insufficient(rows, outcome):
    assert outcome in tcs(*rows)


@pytest.mark.parametrize(
    "bad",
    [
        event("2023-01-26"),
        event("2023-06-29"),
        {},
        event(amount=-1),
        event(event_details=None),
        event("2023-04-06", event_details=event()["event_details"]),
        event("2023-07-03", event_details=event()["event_details"]),
    ],
)
def test_missing_dates_holidays_or_filter_disagreement_rejected(bad):
    with pytest.raises(PilotError):
        tcs(bad)


def test_no_calls_outside_scope(monkeypatch):
    mock = Mock()
    monkeypatch.setattr(development, "fetch_daily_candles", mock)
    monkeypatch.setattr(action_review, "_request", mock)
    with pytest.raises(PilotError):
        fetch_january_probe("TCS", token=MARKER)
    with pytest.raises(PilotError):
        fetch_review(None, "OTHER", token=MARKER)
    with pytest.raises(PilotError):
        review_h1("OTHER", payload())
    with pytest.raises(PilotError):
        fetch_review(None, "TCS", token=" ")
    mock.assert_not_called()


@pytest.fixture
def cli(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(CLI.parent))
    monkeypatch.setattr(sys, "argv", [str(CLI)])
    ns = runpy.run_path(str(CLI))["main"].__globals__
    panel = pd.concat([prices(symbol) for symbol in PILOT_SYMBOLS]).sort_index()
    later = panel.copy()
    later.index = pd.MultiIndex.from_arrays(
        [
            later.index.get_level_values("date") + pd.Timedelta(days=60),
            later.index.get_level_values("symbol"),
        ],
        names=panel.index.names,
    )
    state = SimpleNamespace(equities=pd.concat([panel, later.assign(volume=88888)]))
    ns.update(
        check_paths=Mock(return_value=0),
        replay=Mock(return_value=state),
        ROOT=tmp_path,
        _prompt=Mock(return_value=MARKER),
        _read_line=Mock(return_value=ALL),
    )
    candles = Mock(return_value=prices("PFC").droplevel("symbol"))
    metadata = Mock(return_value=payload())
    monkeypatch.setattr(development, "fetch_daily_candles", candles)
    monkeypatch.setattr(action_review, "_request", metadata)
    ns.update(candles=candles, metadata=metadata)
    return ns


def run(cli, *args):
    sys.argv[1:] = args
    return cli["main"]()


def test_offline_archive_mode_never_requests_a_token_or_data(cli, capsys):
    assert run(cli) == 0
    assert run(cli, "--private") == 0
    out = capsys.readouterr().out
    assert out.count("TOTAL_MATCH") == 3 and "HOLD" in out
    cli["_prompt"].assert_not_called()
    cli["candles"].assert_not_called()
    cli["metadata"].assert_not_called()


def test_private_scope_and_no_raw_output(cli, capsys, tmp_path):
    assert run(cli, "--private", "--probes") == 0
    assert not list(tmp_path.iterdir())
    assert cli["candles"].call_count == 2 and cli["metadata"].call_count == 3
    days = january_sessions()
    for call, isin in zip(
        cli["candles"].call_args_list, ["INE134E01011", "INE066F01020"], strict=True
    ):
        assert call.args == ("NSE_EQ|" + isin, days[0].date(), days[-1].date())
    cli["_prompt"].assert_called_once()
    out = capsys.readouterr().out
    assert "HOLD" in out and out.count("NO_REFERENCE") == 2 and "January MISSING" in out
    assert not any(value in out for value in (MARKER, "2100", "137.50", "INE0", "88888"))


def test_partial_errors_cannot_silently_pass(cli, capsys):
    cli["candles"].side_effect = development.UpstoxError(MARKER)
    cli["metadata"].side_effect = [payload({}), payload(), payload()]
    assert run(cli, "--private", "--probes") == 1
    out = capsys.readouterr().out
    assert "Probe incomplete" in out and "Action check incomplete" in out
    assert MARKER not in out and "HOLD" in out


def test_bad_inputs_prevent_live_calls(cli, capsys):
    assert run(cli, "--probes", MARKER) == 2
    cli["check_paths"].return_value = 1
    assert run(cli, "--private") == 1
    cli["check_paths"].return_value = 0
    cli["_read_line"].return_value = PILOT
    assert run(cli, "--private", "--probes") == 1
    cli["_read_line"].return_value = MARKER
    assert run(cli, "--private", "--probes") == 1
    cli["_read_line"].side_effect = getpass.GetPassWarning(MARKER)
    assert run(cli, "--private") == 1
    cli["replay"].side_effect = RuntimeError(MARKER)
    assert run(cli, "--private") == 1
    cli["replay"].side_effect = PilotError("Archive rejected")
    assert run(cli, "--private") == 1
    assert MARKER not in capsys.readouterr().out
    cli["_prompt"].assert_not_called()
    cli["candles"].assert_not_called()
