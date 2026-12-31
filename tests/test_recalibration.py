"""Expanded calibration on synthetic engineering data. No registered study paths."""

import json
import runpy
import shutil
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from horizon_five.calibration import Sigmoid, fit_sigmoid
from horizon_five.data.controls import generate_control_market
from horizon_five.expansion import ledger, recalibration, recalibration_plan
from horizon_five.expansion.clock import SYMBOLS, UNIVERSE, grid
from horizon_five.expansion.matrix import build_matrix
from horizon_five.expansion.panel import prepare_panel
from horizon_five.expansion.protocol import CLOCK, SEEDS
from horizon_five.expansion.recalibration import _base, _learn, run_fold
from horizon_five.expansion.recalibration_plan import (
    CASES,
    FOLDS,
    PLAN_ID,
    RESAMPLE_SEED,
    STUDY_SEEDS,
    boundaries,
    plan_text,
    verify_plan,
)
from horizon_five.expansion.selection_plan import DEVELOPMENT_SEEDS

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "recalibration-protocol.json"
DEMO = runpy.run_path(str(ROOT / "examples" / "check_recalibration.py"))
TRAIN, CAL, TEST = FOLDS[0]


@pytest.fixture(scope="module")
def panel():
    market = generate_control_market(CLOCK.size, seed=42, effect=0.0015, universe=UNIVERSE)
    return prepare_panel(CLOCK, market)


def collect(panel, fold=1):
    files = {}
    mapping = run_fold(panel, fold, save=files.__setitem__)
    return files, mapping


@pytest.fixture(scope="module")
def sample(panel):
    return collect(panel)


def test_registered_fresh_design():
    assert verify_plan(PLAN) == PLAN_ID == sha256(plan_text().encode()).hexdigest()
    doc = json.loads(PLAN.read_text())
    assert tuple(doc["seeds_in_order"]) == STUDY_SEEDS == tuple(range(162001, 162021))
    assert not set(STUDY_SEEDS).intersection(
        (*SEEDS, *DEVELOPMENT_SEEDS, 42, 161963, RESAMPLE_SEED)
    )
    assert [c.name for c in CASES] == ["null", "weak", "strong"]
    assert len(FOLDS) * len(STUDY_SEEDS) * len(CASES) == 300
    assert doc["analysis"]["minimum_mean_gain_exclusive"] == 0.0001
    assert doc["analysis"]["interval"]["draws"] == 5000
    for i, (fit, cal, test) in enumerate(FOLDS, 1):
        assert boundaries(i) == (fit, cal, test)
        assert fit.scorable[-1] + 5 == cal.start - 1
        assert cal.scorable[-1] + 5 == test.start - 1
        assert len(cal.scorable) == len(test.scorable) == 195


def test_protocol_accepts_windows_and_blocks_changed_settings(tmp_path, monkeypatch):
    dest = tmp_path / PLAN.name
    shutil.copyfile(PLAN.with_name("paired-protocol.json"), tmp_path / "paired-protocol.json")
    dest.write_bytes(plan_text().replace("\n", "\r\n").encode())
    assert verify_plan(dest) == PLAN_ID
    dest.write_text("{}")
    with pytest.raises(ValueError, match="protocol"):
        verify_plan(dest)
    monkeypatch.setattr(recalibration_plan, "RESAMPLE_SEED", 1)
    with pytest.raises(ValueError, match="settings"):
        verify_plan(PLAN)


@pytest.mark.parametrize("number", [True, 0, 6, 1.0])
def test_fold_must_be_registered(number):
    with pytest.raises(ValueError, match="fold"):
        boundaries(number)


def test_original_calendar_guards_remain_intact(sample):
    data = sample[0]["calibration_forecasts"]
    with pytest.raises(ValueError, match="index"):
        fit_sigmoid(data.raw, data.raw.gt(0.5))
    with pytest.raises(ValueError, match="index"):
        Sigmoid("CONSTANT").transform(data.raw)


def test_complete_grids_coverage_and_mapping(sample, panel):
    files, mapping = sample
    assert list(files) == [
        "calibration_forecasts",
        "calibration_outcomes",
        "evaluation_forecasts",
        "evaluation_outcomes",
    ]
    for block in (CAL, TEST):
        pred = files[f"{block.role}_forecasts"]
        obs = files[f"{block.role}_outcomes"]
        assert pred.index.identical(grid(block.start, block.stop))
        assert pred.index.identical(obs.index) and len(pred) == 2400
        assert pred.last_fit_signal.eq(1294).all() and pred.training_cutoff.eq(1299).all()
        assert not set(recalibration.LABELS).intersection(pred)
        assert obs.target.count() == 2340
        assert obs.target.iloc[-60:].isna().all()
        assert obs.reason.iloc[-60:].eq("OVERLAP").all()
        assert obs.mature_at.max() <= pred.deadline.min()
        closes = panel.bars.close.to_numpy().reshape(-1, 12)[block.start : block.stop]
        np.testing.assert_array_equal(
            obs.target.iloc[:2340].to_numpy(dtype=int), (closes[5:] > closes[:-5]).ravel()
        )
    outer = files["evaluation_forecasts"]
    assert outer.last_calibration_signal.eq(1494).all() and outer.calibration_cutoff.eq(1499).all()
    assert mapping.status == "FITTED"
    assert outer.mapping.eq(mapping.status).all()
    odds = outer.raw / (1 - outer.raw)
    expected = 1 / (1 + np.exp(-mapping.intercept) * odds ** (-mapping.slope))
    np.testing.assert_allclose(outer.policy, expected, atol=1e-12, rtol=0)
    assert outer.policy.iloc[outer.raw.argsort()].is_monotonic_increasing


def test_independent_reference_and_rehearsal_seed_limit(panel):
    matrix = build_matrix(panel).values
    assert DEMO["check"](panel, matrix, 1) == "FITTED"
    with pytest.raises(ValueError, match="Rehearsal"):
        DEMO["check"](replace(panel, seed=43), matrix, 1)


def test_one_base_fit_and_strict_event_order(monkeypatch, panel):
    events = []
    base, fit, grade = Pipeline.fit, recalibration._fit_aligned, ledger._grade

    def observe(self, x, y, **kwargs):
        assert x.index.identical(grid(59, 1295)) and len(y) == 14832
        events.append("model")
        return base(self, x, y, **kwargs)

    def calibrate(p, y):
        assert p.index.identical(grid(1300, 1495)) and p.index.identical(y.index)
        events.append("map")
        return fit(p, y)

    def observe_labels(panel, block, decisions):
        events.append(f"grade_{block.role}")
        return grade(panel, block, decisions)

    monkeypatch.setattr(Pipeline, "fit", observe)
    monkeypatch.setattr(recalibration, "_fit_aligned", calibrate)
    monkeypatch.setattr(ledger, "_grade", observe_labels)
    run_fold(panel, 1, save=lambda name, data: events.append(name))
    assert events == [
        "grade_fit",
        "model",
        "calibration_forecasts",
        "grade_calibration",
        "map",
        "calibration_outcomes",
        "evaluation_forecasts",
        "grade_evaluation",
        "evaluation_outcomes",
    ]


@pytest.mark.parametrize("stage", ["calibration", "evaluation"])
def test_failed_save_blocks_label_access(panel, monkeypatch, stage):
    def fail(name, data):
        if name == f"{stage}_forecasts":
            raise OSError("write failed")

    grade = ledger._grade

    def guard(panel, block, rows):
        assert block.role != stage
        return grade(panel, block, rows)

    monkeypatch.setattr(ledger, "_grade", guard)
    with pytest.raises(OSError, match="write failed"):
        run_fold(panel, 1, save=fail)


def test_later_price_changes_cannot_move_past_forecasts(panel, sample):
    files, mapping = sample
    bars = panel.bars.copy()
    key = (1699, SYMBOLS[0])
    anchor = (1694, SYMBOLS[0])
    direction = files["evaluation_outcomes"].at[anchor, "target"]
    cols = ["open", "high", "low", "close"]
    bars.loc[key, cols] = bars.loc[key, cols].to_numpy() * (0.5 if direction else 2.0)
    later, revised = collect(replace(panel, bars=bars))
    assert mapping == revised
    assert later["evaluation_outcomes"].at[anchor, "target"] != direction
    for name in ("calibration_forecasts", "calibration_outcomes", "evaluation_forecasts"):
        pd.testing.assert_frame_equal(
            files[name].loc[:1698], later[name].loc[:1698], check_exact=True
        )


def test_changed_calibration_outcomes_cannot_refit_base(panel, sample, monkeypatch):
    def invert(history, block):
        result = ledger.learning_rows(history, block)
        result["target"] = 1 - result.target
        return result

    monkeypatch.setattr(recalibration, "learning_rows", invert)
    altered, mapping = collect(panel)
    assert mapping.status == "NONPOSITIVE_SLOPE"
    pred = altered["evaluation_forecasts"]
    old = sample[0]["evaluation_forecasts"]
    pd.testing.assert_series_equal(pred.raw, old.raw, check_exact=True)
    np.testing.assert_array_equal(pred.policy, pred.raw)
    assert pred.intercept.isna().all() and pred.slope.isna().all()


@pytest.mark.parametrize(
    "change",
    [
        "order",
        "key",
        "missing",
        "leak",
        "time",
        "deadline",
        "tail",
        "nan",
        "fold",
        "endpoint",
        "role",
        "negative",
    ],
)
def test_malformed_calibration_never_falls_back(panel, sample, change):
    raw = sample[0]["calibration_forecasts"].raw.copy()
    rows = ledger.learning_rows(panel, CAL)
    first, last = rows.index[0], rows.index[-1]
    if change == "order":
        raw = raw.iloc[::-1]
    elif change == "key":
        rows = rows.iloc[:-1]
    elif change == "missing":
        rows.at[first, "target"] = pd.NA
    elif change == "leak":
        rows.at[last, "target"] = 1
    elif change == "time":
        rows["mature_at"] = rows.mature_at.dt.as_unit("ns")
        rows.at[first, "mature_at"] = rows.at[first, "deadline"] + pd.Timedelta(nanoseconds=1)
    elif change == "deadline":
        rows.at[first, "deadline"] += pd.Timedelta(days=1)
    elif change == "tail":
        raw.iloc[-1] = 1.2
    elif change == "nan":
        raw.iloc[0] = np.nan
    elif change == "fold":
        rows.at[first, "fold"] = 2
    elif change == "endpoint":
        rows.at[first, "label_end"] += 1
    elif change == "role":
        rows.at[first, "role"] = "evaluation"
    else:
        rows.at[first, "target"] = -1
    with pytest.raises(ValueError):
        _learn(raw, rows, CAL)


def test_identity_fallback_cases(panel, sample, monkeypatch):
    p = sample[0]["calibration_forecasts"].raw
    rows = ledger.learning_rows(panel, CAL)
    single = rows.copy()
    single["target"] = single.target * 0
    assert _learn(p, single, CAL).status == "SINGLE_CLASS"
    assert _learn(p * 0 + 0.5, rows, CAL).status == "CONSTANT"

    def warn(*args, **kwargs):
        raise ConvergenceWarning("did not converge")

    monkeypatch.setattr(LogisticRegression, "fit", warn)
    assert _learn(p, rows, CAL).status == "NOT_CONVERGED"
    with pytest.raises(ConvergenceWarning):
        collect(panel)


def test_no_base_or_missing_inputs(panel):
    with pytest.raises(ValueError, match="both classes"):
        _base(pd.DataFrame(), pd.Series([1, 1]))
    with pytest.raises(ValueError, match="Unregistered"):
        collect(replace(panel, seed=43))
    audit = panel.eligibility.copy()
    audit.iloc[-1] = "MISSING_EVIDENCE"
    with pytest.raises(ValueError, match="features"):
        collect(replace(panel, eligibility=audit), 5)


def test_invalid_policy_or_evaluation_mask_blocks_report(panel, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(Sigmoid, "_apply", lambda self, p: p * np.nan)
        with pytest.raises(ValueError, match="policy"):
            collect(panel)
    monkeypatch.setattr(recalibration, "coverage", lambda *args: {"complete": False})
    with pytest.raises(ValueError, match="evaluation evidence"):
        collect(panel)
