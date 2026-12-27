"""Fictional date flags and isolated transport checks."""

import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from horizon_five.data.upstox import PilotError

CLI = Path(__file__).resolve().parents[1] / "examples" / "check_action_depth.py"


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(CLI.parent))
    monkeypatch.setattr(sys, "argv", [str(CLI), "--private"])
    ns = runpy.run_path(str(CLI))["main"].__globals__
    ns.update(_prompt=Mock(return_value="hidden"), _request=Mock())
    return ns


def row(day, ex):
    return {"expiry_date": day, "event_details": [{"name": "Ex dividend date", "value": ex}]}


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([], ["EMPTY_RESPONSE"]),
        ([row("31 Dec 2022", "31 Dec 2022")], ["BEFORE_JANUARY"]),
        ([row("01 Feb 2023", "01 Feb 2023")], ["AFTER_JANUARY"]),
        ([row("01 Feb 2023", "16 Jan 2023")], ["AFTER_JANUARY", "FILTER_CONFLICT", "JANUARY_EX"]),
        (
            [row("01 Jan 2023", "31 Jan 2023")],
            ["DATE_DISAGREEMENT", "JANUARY_EX", "JANUARY_EXPIRY"],
        ),
        ([row("31 Jan 2023", "31 Jan 2023")], ["JANUARY_EX", "JANUARY_EXPIRY"]),
        ([None, {}], ["EX_CHECK_INCOMPLETE", "UNKNOWN_EXPIRY"]),
        ([row("01 Mar 2023", "bad")], ["AFTER_JANUARY", "EX_CHECK_INCOMPLETE"]),
    ],
)
def test_date_flags(audit, rows, expected):
    assert audit["diagnose"]({"status": "success", "data": rows}) == expected


def test_scope(audit, capsys):
    audit["_request"].return_value = {
        "status": "success",
        "data": [row("15 May 2025", "15 May 2025")],
    }
    assert audit["main"]() == 0
    audit["_request"].assert_called_once()
    assert audit["_request"].call_args.args[1:] == ("INE467B01029", "hidden")
    out = capsys.readouterr().out
    assert "AFTER_JANUARY" in out and "2025" not in out and "hidden" not in out


def test_bad_mode(audit, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(CLI)])
    assert audit["main"]() == 2
    audit["_prompt"].assert_not_called()


@pytest.mark.parametrize("error", [OSError("hidden"), PilotError("Safe diagnostic")])
def test_failure(audit, capsys, error):
    audit["_request"].side_effect = error
    assert audit["main"]() == 1
    assert "hidden" not in capsys.readouterr().out
