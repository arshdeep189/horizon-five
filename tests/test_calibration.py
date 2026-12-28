"""Specification tests for the frozen sigmoid, diagnostic exchanges and temporal firewall."""

import json
import runpy
import sys
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from math import exp
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import brier_score_loss, log_loss

from horizon_five.calibration import Sigmoid, fit_sigmoid
from horizon_five.explain import (
    GROUPS,
    _linear,
    correlations,
    exchange_blocks,
    explain_family,
    worst_error,
)
from horizon_five.features import FEATURES
from horizon_five.review import _check_block, _paired, _review_fold, run_review
from horizon_five.trees import FAMILIES, RECIPES
from horizon_five.walk_forward import Block, prepare_fold

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def sample():
    index = pd.MultiIndex.from_product(
        [pd.date_range("2023-01-02", periods=4), ["A", "B"]], names=["date", "symbol"]
    )
    p = pd.Series([0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1], index=index)
    y = pd.Series([0, 0, 1, 0, 1, 0, 1, 1], index=index, dtype="Int8")
    return p, y


@pytest.fixture(scope="module")
def panel():
    return runpy.run_path(str(EXAMPLES / "check_walk_forward.py"))["experiment"]()


@pytest.fixture(scope="module")
def run(panel):
    return run_review(*panel)


def test_log_odds_and_monotonicity(sample):
    p, y = sample
    result = Sigmoid("FITTED", np.log(2), 1.0).transform(p)
    # Twice the odds, including the specified clipping for exact endpoints.
    clipped = p.clip(1e-6, 1 - 1e-6)
    np.testing.assert_allclose(result, 2 * clipped / (1 + clipped))
    fit = fit_sigmoid(p, y)
    assert fit.status == "FITTED" and fit.slope > 0
    assert fit.transform(p).is_monotonic_increasing


@pytest.mark.parametrize("reason", ["SINGLE_CLASS", "CONSTANT", "NONPOSITIVE_SLOPE"])
def test_explicit_fallback_is_exact_even_at_endpoints(sample, reason):
    p, y = sample
    cases = {
        "SINGLE_CLASS": (p, y * 0),
        "CONSTANT": (p * 0 + 0.4, y),
        "NONPOSITIVE_SLOPE": (p, 1 - y),
    }
    fit = fit_sigmoid(*cases[reason])
    assert fit.status == reason and fit.slope is None
    pd.testing.assert_series_equal(fit.transform(p), p, check_exact=True)


def test_invalid_calibration_and_failure_modes(sample):
    p, y = sample
    for bad in (p * 2, p * np.nan, p.iloc[:0], p * -1):
        with pytest.raises(ValueError, match="probabilities"):
            fit_sigmoid(bad, y)
    for bad in (y.iloc[::-1], y * 2, y.mask(y == 1)):
        with pytest.raises(ValueError, match="aligned"):
            fit_sigmoid(p, bad)
    for bad_mapping in (Sigmoid("FITTED", 0, -1), Sigmoid("FITTED", np.nan, 1), Sigmoid("UNKNOWN")):
        with pytest.raises(ValueError, match="Invalid"):
            bad_mapping.transform(p)
    with patch("horizon_five.calibration.LogisticRegression.fit", side_effect=ConvergenceWarning):
        assert fit_sigmoid(p, y).status == "NOT_CONVERGED"
    with patch("horizon_five.calibration.LogisticRegression") as est:
        est.return_value.coef_ = np.array([[np.nan]])
        est.return_value.intercept_ = np.array([0.0])
        with pytest.raises(ValueError, match="Nonfinite"):
            fit_sigmoid(p, y)


def test_partition_and_joint_block_exchange(panel):
    x, _, _ = panel
    assert tuple(col for group in GROUPS.values() for col in group) == FEATURES
    original = x.iloc[:20].copy()
    before = original.copy()
    for group, cols in GROUPS.items():
        after = exchange_blocks(original, group)
        assert after.index.equals(original.index)
        np.testing.assert_array_equal(after[list(cols)].iloc[:10], original[list(cols)].iloc[10:])
        pd.testing.assert_frame_equal(
            after.drop(columns=list(cols)), original.drop(columns=list(cols))
        )
        pd.testing.assert_frame_equal(exchange_blocks(after, group), original)
    pd.testing.assert_frame_equal(original, before)
    market = exchange_blocks(original, "market")
    assert market.groupby(level="date")[list(GROUPS["market"])].nunique().eq(1).all().all()
    for broken in (original.iloc[:-1], original.iloc[:-2], x.iloc[:22].drop(x.index[6:8])):
        with pytest.raises(ValueError, match="consecutive"):
            exchange_blocks(broken, "market")


def test_correlation_nulls_and_error_selection(sample):
    p, y = sample
    constant = pd.DataFrame({"a": p, "b": p * 0})
    assert correlations(Block(constant, y)) == [{"a": "a", "b": "b", "r": None}]
    assert worst_error(y, y.astype(float)) is None
    assert worst_error(y, p)["symbol"] == "A"
    # A false positive at 0.5 counts as an error.
    assert worst_error(y, y.astype(float).mask(y.eq(0), 0.5))["p"] == 0.5
    assert _paired(pd.DataFrame({"target": y.mask(y.notna())}), "forest") is None


def test_mapping_uses_only_mature_reserved_labels(run, panel):
    x, y, plans = panel
    assert len(run.evaluation) == 120 and run.evaluation.target.count() == 80
    assert len(run.calibration) == 80
    for record, plan in zip(run.manifest["folds"], plans, strict=True):
        fold = prepare_fold(x, y, plan)
        n = record["fold"]
        cal = run.calibration.loc[run.calibration.fold == n]
        ev = run.evaluation.loc[run.evaluation.fold == n]
        assert record["last_fit_endpoint"] < plan.calibration.isoformat()
        assert record["last_calibration_endpoint"] < plan.evaluation.isoformat()
        assert fold.calibration.x.index.equals(cal.index)
        assert len(record["fit_correlations"]) == 55
        assert record["fit_correlations"] == correlations(fold.fit)
        for family in FAMILIES:
            mapping = record["families"][family]["mapping"]
            result = Sigmoid(**mapping).transform(ev[family])
            np.testing.assert_allclose(result, ev[family + "_policy"])
            assert record["calibration_positives"] == int(cal.target.sum())
            if n == 2:
                assert mapping["status"] == "SINGLE_CLASS"
                assert record["families"][family]["change"]["log_loss"] == 0
            if mapping["status"] == "FITTED":
                # First-order condition for the unpenalized intercept.
                assert Sigmoid(**mapping).transform(cal[family]).mean() == pytest.approx(
                    float(cal.target.mean()), abs=2e-6
                )


def test_evaluation_labels_never_enter_calibration(panel, run):
    x, y, plans = panel
    plan = plans[0]
    changed = y.copy()
    mask = (y.index.get_level_values("date") >= pd.Timestamp(plan.evaluation)) & y.target.notna()
    changed.loc[mask, "target"] = 1 - y.loc[mask, "target"]
    changed.loc[mask, "forward_return"] = -y.loc[mask, "forward_return"]
    replay = run_review(x, changed, (plan,))
    initial = run.evaluation.loc[run.evaluation.fold == 1]
    assert not initial.target.equals(replay.evaluation.target)
    pd.testing.assert_frame_equal(
        initial.drop(columns="target"), replay.evaluation.drop(columns="target"), check_exact=True
    )
    for name in FAMILIES:
        left = run.manifest["folds"][0]["families"][name]
        right = replay.manifest["folds"][0]["families"][name]
        assert left["mapping"] == right["mapping"]
        assert left["effects"] != right["effects"]


def test_reference_metrics_and_effects(run):
    scored = run.evaluation.dropna(subset=["target"])
    y = scored.target.astype(int)
    for family in FAMILIES:
        summary = run.manifest["summary"][family]
        before = scored[family]
        after = scored[family + "_policy"]
        assert summary["change"]["log_loss"] == pytest.approx(
            log_loss(y, after) - log_loss(y, before)
        )
        assert summary["change"]["brier"] == pytest.approx(
            brier_score_loss(y, after) - brier_score_loss(y, before)
        )
        assert summary["change"]["dates"] == 40
        assert summary["fitted_only"]["dates"] == 10 * len(summary["applied_folds"])
        for group, effect in summary["effects"].items():
            for method in ("ablation", "exchange"):
                estimates = [
                    f["families"][family]["effects"][group][method] for f in run.manifest["folds"]
                ]
                assert effect[method] == pytest.approx(np.mean(estimates))
    assert run.manifest["summary"]["logistic"]["development_preference"] == "raw"


def test_reconstruct_bad_prediction_and_ablation(panel, run):
    x, y, plans = panel
    fold = prepare_fold(x, y, plans[0])
    details = run.manifest["folds"][0]["families"]["logistic"]
    linear = details["linear"]
    score = linear["intercept"] + sum(linear["error_contributions"].values())
    assert 1 / (1 + exp(-score)) == pytest.approx(details["worst_error"]["p"])
    assert tuple(linear["coefficients"]) == FEATURES
    model = RECIPES[1].build().fit(fold.fit.x, fold.fit.y.astype(int))
    assert "error_contributions" not in _linear(model, fold.evaluation.x, None)
    cols = list(GROUPS["risk"])
    reduced = RECIPES[1].build().fit(fold.fit.x.drop(columns=cols), fold.fit.y.astype(int))
    valid = fold.evaluation.y.dropna().astype(int)
    obs = fold.evaluation.x.loc[valid.index]
    change = log_loss(
        valid, reduced.predict_proba(obs.drop(columns=cols)), labels=[0, 1]
    ) - log_loss(valid, model.predict_proba(obs), labels=[0, 1])
    assert change == pytest.approx(details["effects"]["risk"]["ablation"])


def test_invalid_role_incomplete_forecast_and_failed_parity(panel, run):
    x, y, plans = panel
    fold = prepare_fold(x, y, plans[0])
    ev = run.evaluation.loc[run.evaluation.fold == 1]
    cal = run.calibration.loc[run.calibration.fold == 1]
    with pytest.raises(ValueError, match="roles"):
        _check_block(fold, ev, cal.iloc[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        _check_block(fold, ev.assign(logistic=np.nan), cal)
    with pytest.raises(ValueError, match="disagrees"):
        explain_family(RECIPES[1], fold, 1 - ev.logistic, cal.logistic)
    blank = deepcopy(run)
    blank.evaluation.loc[blank.evaluation.fold == 1, "target"] = pd.NA
    empty = replace(
        fold, evaluation=Block(fold.evaluation.x, blank.evaluation.target.loc[ev.index])
    )
    with pytest.raises(ValueError, match="No mature"):
        _review_fold(blank, run.manifest["folds"][0], empty, y)


def test_local_save_and_cli(run, tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    main = runpy.run_path(str(EXAMPLES / "check_calibration.py"))["main"]
    (tmp_path / "docs").mkdir()
    for name in ("tree", "calibration"):
        file = Path("docs") / f"{name}-protocol.md"
        (tmp_path / file).write_bytes((EXAMPLES.parent / file).read_bytes())
    copy = deepcopy(run)
    main.__globals__.update(ROOT=tmp_path, experiment=lambda: (), run_review=lambda: copy)
    monkeypatch.setattr(sys, "argv", ["check_calibration.py"])
    assert main() == 0 and not (tmp_path / "runs").exists()
    assert "SINGLE_CLASS" in capsys.readouterr().out
    sys.argv.append("--save")
    assert main() == 0 and main() == 0
    (saved,) = tuple((tmp_path / "runs").glob("calibration-*.json"))
    assert saved.stem == "calibration-" + sha256(saved.read_bytes()).hexdigest()
    assert json.loads(saved.read_bytes())["manifest"] == copy.manifest
    sys.argv[-1] = "--private"
    assert main() == 2
    sys.argv.pop()
    (tmp_path / file).write_text("modified")
    assert main() == 1
