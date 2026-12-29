"""Test post-run arithmetic on small fixtures. No completed run is required in CI."""

import runpy
from math import fsum, log
from pathlib import Path
from types import SimpleNamespace

import pytest

CHECK = Path(__file__).resolve().parents[1] / "examples" / "check_loss_attribution.py"
audit = runpy.run_path(str(CHECK))


@pytest.fixture
def data():
    # A mixed day has two observations. A second day has just one eligible stock.
    forecasts, outcomes = [], []
    for t, s, p, y in (
        ("a", "X", 0.1, 1),
        ("a", "Y", 0.5, 0),
        ("b", "X", 0.65, 1),
        ("b", "Y", None, None),
    ):
        key = {"date": t, "symbol": s}
        forecasts.append(
            key | {"eligibility": "READY" if p else "HOLD", "logistic": p, "frequency": 0.5}
        )
        outcomes.append(key | {"reason": "USED" if p else "HOLD", "target": y})
    daily = {"a": {"log_loss": log(5) / 2}, "b": {"log_loss": log(0.5 / 0.65)}}
    summary = {
        "scheduled": 4,
        "scores": {
            "dates": 2,
            "scored": 3,
            "paired": {"logistic": {"frequency": {"daily": daily}}},
        },
        "slices": {"confidence": {name: {"n": 1} for name in audit["BANDS"]}},
        "comparisons": {"frequency": {"log_loss": log(5) / 4 + log(0.5 / 0.65) / 2}},
    }
    return forecasts, outcomes, summary


def test_preserves_full_date_denominator_and_signs(data):
    f, o, s = data
    rows = audit["attribute"](f, o[::-1], s)
    assert [r[2] for r in rows] == pytest.approx([0, log(0.5 / 0.65) / 2, log(5) / 4])
    assert rows[1][3] < 0 < 1 < rows[2][3]
    assert fsum(r[3] for r in rows) == pytest.approx(1)


def test_inclusive_edges_and_clipping():
    assert [audit["band"](p) for p in (0.3, 0.4, 0.6, 0.7)] == ["HIGH", "MID", "MID", "HIGH"]
    assert 34 < audit["loss"](1, 0) < 35
    assert 34 < audit["loss"](0, 1) < 35


def test_zero_difference_has_no_share(data):
    f, o, s = data
    for row in f[:3]:
        row["frequency"] = row["logistic"]
    for day in s["scores"]["paired"]["logistic"]["frequency"]["daily"].values():
        day["log_loss"] = 0
    s["comparisons"]["frequency"]["log_loss"] = 0
    assert all(r[3] is None for r in audit["attribute"](f, o, s))


@pytest.mark.parametrize(
    "bad", ["duplicate", "missing", "reason", "target", "p", "coverage", "daily", "band", "total"]
)
def test_fails_on_misaligned_records(data, bad):
    f, o, s = data
    if bad == "duplicate":
        f.append(f[0])
    elif bad == "missing":
        o.pop()
    elif bad == "reason":
        o[0]["reason"] = "PENDING"
    elif bad == "target":
        o[0]["target"] = 2
    elif bad == "p":
        f[0]["logistic"] = float("nan")
    elif bad == "coverage":
        s["scores"]["dates"] = 3
    elif bad == "daily":
        s["scores"]["paired"]["logistic"]["frequency"]["daily"]["a"]["log_loss"] = 0
    elif bad == "band":
        s["slices"]["confidence"]["HIGH"]["n"] = 2
    else:
        s["comparisons"]["frequency"]["log_loss"] = 0
    with pytest.raises(ValueError):
        audit["attribute"](f, o, s)


def test_cli_checks_receipt_before_reporting(data, monkeypatch, capsys):
    f, o, s = data
    main = audit["main"]
    record = SimpleNamespace(
        receipt_id="a" * 64, forecasts={"rows": f}, outcomes={"rows": o}, summary=s
    )
    monkeypatch.setitem(main.__globals__, "report", lambda root: record)
    assert main(["--receipt", "a" * 64]) == 0
    assert "PASS | Daily" in capsys.readouterr().out
    assert main(["--receipt", "b" * 64]) == 1
    assert "STOP | Receipt ID differs" in capsys.readouterr().out
