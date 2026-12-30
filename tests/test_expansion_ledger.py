"""Regressions for full denominators, receipt deadlines and independent label attachment."""

import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horizon_five.data.market import generate_market
from horizon_five.expansion import ledger
from horizon_five.expansion.clock import SYMBOLS, UNIVERSE, Block, Clock, grid
from horizon_five.expansion.ledger import coverage, decisions, learning_rows, record_evaluation
from horizon_five.expansion.panel import prepare_panel

C = Clock(110)
EV = Block(1, "evaluation", 80, 100)
A, B = SYMBOLS[:2]


def market():
    return generate_market(C.size, seed=42, universe=UNIVERSE)


@pytest.fixture(scope="module")
def panel():
    return prepare_panel(C, market())


def probs(panel, block=EV):
    schedule = decisions(panel, block)
    return pd.Series(0.5, index=schedule.index[schedule.eligibility.eq("READY")], dtype=float)


def score(panel, block=EV, p=None):
    saved = []
    result = record_evaluation(
        panel,
        block,
        probs(panel, block) if p is None else p,
        model_id="reference",
        save=saved.append,
    )
    assert len(saved) == 1
    assert not {"outcome_status", "target", "reason", "mature_at"}.intersection(saved[0].columns)
    pd.testing.assert_frame_equal(saved[0], result[saved[0].columns])
    return result


def test_fixed_horizon_ties_and_boundary(panel):
    y = score(panel)
    assert y.index.equals(grid(80, 100))
    assert y.reason.value_counts().to_dict() == {"USED": 180, "OVERLAP": 60}
    assert y.loc[95:].target.isna().all()
    assert y.loc[95:].mature_at.isna().all()
    assert y.loc[95:].probability_up.notna().all()
    assert y.at[(95, A), "label_end"] == 100
    assert y.at[(94, A), "mature_at"] == C.closes[99] + pd.Timedelta(minutes=15)
    assert y.at[(94, A), "deadline"] == C.cutoffs[99]
    for (t, symbol), v in y.target.dropna().items():
        assert v == int(
            panel.bars.at[(t + 5, symbol), "close"] > panel.bars.at[(t, symbol), "close"]
        )
    path = market()
    path.bars.loc[(C.dates[85], A), :] = path.bars.loc[(C.dates[80], A), :].to_numpy()
    assert score(prepare_panel(C, path)).at[(80, A), "target"] == 0


@pytest.mark.parametrize("role", ["fit", "calibration"])
def test_only_mature_learning_rows(role):
    path = market()
    receipts = pd.Series(C.closes.repeat(12).as_unit("ns"), index=path.bars.index)
    # Two adjacent stocks share the same price endpoint but receive it at different times.
    receipts.at[(C.dates[99], A)] = C.cutoffs[99]
    receipts.at[(C.dates[99], B)] = C.cutoffs[99] + pd.Timedelta(nanoseconds=1)
    panel = prepare_panel(C, path, receipts=receipts)
    rows = learning_rows(panel, replace(EV, role=role))
    assert rows.at[(94, A), "reason"] == "USED"
    assert rows.at[(94, B), "reason"] == "LATE_ENDPOINT"
    assert pd.isna(rows.at[(94, B), "target"])
    assert rows.at[(99, B), "outcome_status"] == "OVERLAP"
    assert rows.target.count() == 179
    assert rows.loc[rows.target.notna(), "mature_at"].le(C.cutoffs[99]).all()
    assert rows.loc[rows.target.notna(), "label_end"].max() == 99
    assert panel.eligibility.at[(99, B)] == "HISTORY_UNAVAILABLE"
    assert panel.eligibility.at[(100, B)] == "READY"


def test_receipt_after_signal_cannot_retroactively_authorize_forecast():
    raw = market()
    receipts = pd.Series(C.closes.repeat(12).as_unit("ns"), index=raw.bars.index)
    receipts.at[(C.dates[80], A)] = C.cutoffs[81]
    panel = prepare_panel(C, raw, receipts=receipts)
    y = score(panel)
    assert y.at[(80, A), "eligibility"] == "HISTORY_UNAVAILABLE"
    assert y.at[(80, A), "outcome_status"] == "LATE_ANCHOR"
    assert y.at[(81, A), "eligibility"] == "READY"
    assert not y.at[(80, A), "forecast_available"]


def test_missing_fifth_close_never_uses_sixth_or_erases_forecast():
    path = market()
    path.bars = path.bars.drop((C.dates[85], A))
    with pytest.raises(ValueError):
        prepare_panel(C, path)
    panel = prepare_panel(C, path, allow_gaps=True)
    y = score(panel)
    assert y.at[(80, A), "probability_up"] == 0.5
    assert y.at[(80, A), "label_end"] == 85
    assert y.at[(80, A), "reason"] == "MISSING_ENDPOINT"
    assert pd.isna(y.at[(80, A), "target"])
    assert y.at[(81, A), "reason"] == "USED"  # Endpoint 86 is present.
    assert y.at[(85, A), "outcome_status"] == "MISSING_ANCHOR"
    assert y.at[(85, A), "reason"] == "HISTORY_UNAVAILABLE"
    assert y.at[(85, B), "model_status"] == "ISSUED"
    assert not coverage(y, EV)["complete"]


def test_zero_volume_at_endpoint_and_later_window():
    raw = market()
    raw.bars.at[(C.dates[85], A), "volume"] = 0
    y = score(prepare_panel(C, raw))
    assert y.at[(80, A), "reason"] == "ZERO_VOLUME"
    assert y.at[(80, A), "forecast_available"]
    assert y.at[(86, A), "eligibility"] == "ZERO_VOLUME"
    assert not y.at[(86, A), "forecast_available"]


def test_eligibility_failure_and_outcome_are_independent():
    holds = {(83, s): "MISSING_EVIDENCE" for s in SYMBOLS}
    holds[(80, A)] = "UNRESOLVED_ACTIONS"
    panel = prepare_panel(C, market(), holds=holds)
    p = probs(panel)
    p.at[(80, B)] = np.nan
    y = score(panel, p=p)
    assert y.at[(80, A), "reason"] == "UNRESOLVED_ACTIONS"
    assert y.at[(80, B), "reason"] == "MODEL_FAILED"
    assert y.at[(80, B), "outcome_status"] == "OBSERVED"
    assert y.at[(80, A), "model_status"] == "ABSTAINED"
    assert y.at[(80, B), "model_status"] == "FAILED"
    assert y.loc[83].target.isna().all()
    assert y.loc[83].probability_up.isna().all()
    assert coverage(y, EV) == dict(
        scheduled=240,
        ready=227,
        issued=226,
        failed=1,
        scored=166,
        dates=14,
        gaps=(83,),
        complete=False,
        reasons={
            "UNRESOLVED_ACTIONS": 1,
            "MISSING_EVIDENCE": 12,
            "MODEL_FAILED": 1,
            "OVERLAP": 60,
            "USED": 166,
        },
    )


def test_all_abstentions_stay_visible():
    holds = {key: "MISSING_EVIDENCE" for key in grid(80, 100)}
    p = prepare_panel(C, market(), holds=holds)
    rows = score(p)
    result = coverage(rows, EV)
    assert result["scheduled"] == 240 and result["issued"] == 0
    assert result["scored"] == result["dates"] == 0
    assert result["gaps"] == tuple(range(80, 95))


def test_model_failure_in_tail_only_still_incomplete(panel):
    p = probs(panel)
    p.iloc[-1] = np.nan
    report = coverage(score(panel, p=p), EV)
    assert report["scored"] == 180 and report["failed"] == 1
    assert not report["complete"] and not report["gaps"]


def test_forecasts_saved_before_access_to_outcomes(panel, monkeypatch):
    events = []
    actual = ledger._grade

    def grade(*args):
        events.append("labels")
        return actual(*args)

    def save(frame):
        events.append("saved")
        frame["probability_up"] = 0.0

    def interrupt(frame):
        raise OSError("disk unavailable")

    monkeypatch.setattr(ledger, "_grade", grade)
    with pytest.raises(OSError):
        record_evaluation(panel, EV, probs(panel), model_id="m", save=interrupt)
    assert not events
    result = record_evaluation(panel, EV, probs(panel), model_id="m", save=save)
    assert events == ["saved", "labels"]
    assert result.probability_up.eq(0.5).all()


def test_wrong_role_incomplete_history_and_empty_name(panel):
    with pytest.raises(ValueError, match="exceeds"):
        decisions(panel, replace(EV, stop=111))
    broken = replace(panel, eligibility=panel.eligibility.drop((80, A)))
    with pytest.raises(ValueError, match="Incomplete"):
        decisions(broken, EV)
    with pytest.raises(ValueError, match="before"):
        learning_rows(panel, EV)
    with pytest.raises(ValueError, match="role"):
        score(panel, replace(EV, role="fit"))
    with pytest.raises(ValueError, match="named"):
        record_evaluation(panel, EV, probs(panel), save=list().append, model_id=" ")


@pytest.mark.parametrize(
    "bad", ["high", "negative", "inf", "duplicate", "order", "drop", "int", "keys"]
)
def test_forecast_integrity(panel, bad):
    p = probs(panel)
    if bad == "duplicate":
        p = pd.concat([p, p.iloc[[-1]]])
    elif bad == "order":
        p = p.iloc[::-1]
    elif bad == "drop":
        p = p.iloc[:-1]
    elif bad == "int":
        p = p.astype(int)
    elif bad == "keys":
        p.index = p.index.set_names(["i", "name"])
    else:
        p.iloc[-1] = {"high": 1.001, "negative": -0.1, "inf": np.inf}[bad]
    with pytest.raises(ValueError, match="aligned"):
        score(panel, p=p)


def test_coverage_refuses_missing_and_fabricated_rows(panel):
    rows = score(panel)
    with pytest.raises(ValueError, match="grid"):
        coverage(rows.iloc[1:], EV)
    rows.at[(99, A), "reason"] = "USED"
    with pytest.raises(ValueError, match="mask"):
        coverage(rows, EV)
    rows.at[(99, A), "outcome_status"] = "OBSERVED"
    rows.at[(99, A), "mature_at"] = C.cutoffs[99]
    rows.at[(99, A), "target"] = 1
    with pytest.raises(ValueError, match="boundary"):
        coverage(rows, EV)


def test_expansion_offline_example(capsys):
    example = Path(__file__).resolve().parents[1] / "examples" / "check_expansion.py"
    runpy.run_path(str(example))["main"]()
    output = capsys.readouterr().out
    assert "Scheduled 12000 | Issued 12000 | Scored 11700 | Dates 975" in output
    assert "Held 12 | Scheduled 2400 | Issued 2388 | Scored 2328 | Gaps [1500]" in output
