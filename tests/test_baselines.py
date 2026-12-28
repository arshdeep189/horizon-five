"""Hand calculations, time isolation and replay checks for Phase 10."""

import json
import runpy
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import brier_score_loss, log_loss

from horizon_five.baselines import MODELS, fit_baselines
from horizon_five.experiments import date_scores, run_baselines
from horizon_five.features import FEATURES
from horizon_five.walk_forward import _META, Block, prepare_fold

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def block():
    dates = pd.date_range("2023-01-02", periods=5)
    index = pd.MultiIndex.from_product([dates, ["ALPHA"]], names=["date", "symbol"])
    x = pd.DataFrame(0.0, index=index, columns=FEATURES)
    x.attrs.update(_META)
    x["log_return_5"] = [0.001, 0.02, 0.03, 0.0, -0.01]
    return Block(x, pd.Series([1, 1, 0, 0, 1], index=index, dtype="Int8"))


@pytest.fixture(scope="module")
def panel():
    return runpy.run_path(str(EXAMPLES / "check_walk_forward.py"))["experiment"]()


@pytest.fixture(scope="module")
def run(panel):
    return run_baselines(*panel)


def test_laplace_and_raw_sign(block):
    fitted = fit_baselines(block)
    predictions = fitted.predict(block.x)
    assert fitted.pooled == 4 / 7
    assert predictions.frequency.eq(4 / 7).all()
    # The first return is positive but below the fit mean. Zero is nonpositive.
    assert predictions.momentum.tolist() == [3 / 5, 3 / 5, 3 / 5, 2 / 4, 2 / 4]
    assert predictions.stock_frequency.eq(4 / 7).all()


def test_fallback_rates_and_stock_diagnostic(block):
    x = block.x.copy()
    x["log_return_5"] = 0.01
    x.index = pd.MultiIndex.from_arrays(
        [x.index.get_level_values(0), ["ALPHA"] * 2 + ["BETA"] * 3], names=x.index.names
    )
    fitted = fit_baselines(Block(x, block.y.set_axis(x.index)))
    assert fitted.by_stock == {"ALPHA": 3 / 4, "BETA": 2 / 5}
    assert True in fitted.momentum and False not in fitted.momentum
    new = x.rename(index={"ALPHA": "ABCD"}, level="symbol")
    new["log_return_5"] = -0.02
    predictions = fitted.predict(new)
    assert predictions.stock_frequency.tolist() == [4 / 7] * 2 + [2 / 5] * 3
    assert predictions.momentum.eq(4 / 7).all()


def test_manual_sigmoid_and_constant_inputs(block):
    fitted = fit_baselines(block)
    scale, model = fitted.pipeline.named_steps["scale"], fitted.pipeline.named_steps["model"]
    z = (block.x.to_numpy() - scale.mean_) / scale.scale_
    score = z @ model.coef_[0] + model.intercept_[0]
    np.testing.assert_allclose(fitted.predict(block.x).logistic, 1 / (1 + np.exp(-score)))
    x = block.x * 0
    flat = fit_baselines(Block(x, block.y))
    np.testing.assert_allclose(flat.predict(x).logistic, 0.6, atol=1e-6)


@pytest.mark.parametrize("label", [0, 1])
def test_single_class_is_visible(block, label):
    fitted = fit_baselines(Block(block.x, block.y * 0 + label))
    assert fitted.logistic_status == "SINGLE_CLASS"
    assert fitted.predict(block.x).logistic.isna().all()
    assert fitted.pooled == (label * 5 + 1) / 7


def test_convergence_and_probability_guards(block):
    with patch("horizon_five.baselines.LogisticRegression.fit", side_effect=ConvergenceWarning):
        failed = fit_baselines(block)
    assert failed.logistic_status == "NOT_CONVERGED"
    assert failed.pipeline is None
    fitted = fit_baselines(block)
    with patch.object(fitted.pipeline, "predict_proba", return_value=np.full((5, 2), np.nan)):
        with pytest.raises(ValueError, match="Invalid logistic"):
            fitted.predict(block.x)


def test_invalid_training_or_inference_rejected(block):
    fitted = fit_baselines(block)
    for labels in (block.y.iloc[::-1], block.y * 2, block.y.mask(block.y.eq(1))):
        with pytest.raises(ValueError, match="aligned"):
            fit_baselines(Block(block.x, labels))
    with pytest.raises(ValueError, match="No forecast"):
        fitted.predict(block.x.iloc[:0])
    with pytest.raises(ValueError, match="features"):
        fitted.predict(block.x.assign(target=block.y))
    block.x.attrs["is_synthetic"] = False
    with pytest.raises(ValueError, match="features"):
        fit_baselines(block)


def test_unequal_cross_sections_and_boundary_probabilities():
    dates = pd.to_datetime(["2023-01-02", "2023-01-02", "2023-01-03"])
    index = pd.MultiIndex.from_arrays([dates, ["A", "B", "A"]], names=["date", "symbol"])
    y = pd.Series([1, 1, 0], index=index)
    p = pd.Series([0.8, 0.8, 0.6], index=index)
    scores = date_scores(y, p)
    assert scores["brier"] == pytest.approx((0.04 + 0.36) / 2)
    assert scores["log_loss"] == pytest.approx(-(np.log(0.8) + np.log(0.4)) / 2)
    assert date_scores(y, y)["brier"] == 0
    wrong = date_scores(y, 1 - y)
    assert wrong["brier"] == 1 and np.isfinite(wrong["log_loss"])
    for bad in (p.iloc[::-1], p * 0 - 1, p * 2, p * np.nan):
        with pytest.raises(ValueError):
            date_scores(y, bad)
    with pytest.raises(ValueError):
        date_scores(y * 2, p)
    with pytest.raises(ValueError):
        date_scores(pd.concat([y, y]), pd.concat([p, p]))


def test_walk_forward_and_reference_metrics(run):
    forecasts, manifest = run.evaluation, run.manifest
    assert forecasts.index.is_unique and manifest["predictions"] == len(forecasts) == 120
    assert manifest["scored"] == 80 and manifest["scored_dates"] == 40
    assert [f["fit_rows"] for f in manifest["folds"]] == [50, 80, 110, 140]
    assert len(run.calibration) == 80
    assert forecasts.loc[forecasts.target.isna(), "reason"].eq("OVERLAP").all()
    assert forecasts.loc[forecasts.target.notna(), "reason"].eq("USED").all()
    assert forecasts.label_end.notna().all()
    assert forecasts.groupby("fold").target.count().tolist() == [20] * 4
    assert all(f["logistic_status"] == "OK" for f in manifest["folds"])
    assert manifest["is_synthetic"] and not manifest["calibrated"]
    observed = forecasts.dropna(subset=["target"])
    for name in MODELS:
        assert forecasts[name].between(0, 1).all()
        metrics = manifest["metrics"][name]
        y = observed.target.astype(int)
        assert metrics["log_loss"] == pytest.approx(log_loss(y, observed[name]))
        assert metrics["brier"] == pytest.approx(brier_score_loss(y, observed[name]))


def test_flip_all_held_out_labels_changes_scores_only(panel, run):
    x, y, plans = panel
    changed = y.copy()
    first = plans[0]
    mask = (y.index.get_level_values("date") >= pd.Timestamp(first.calibration)) & y.target.notna()
    changed.loc[mask, "target"] = 1 - y.loc[mask, "target"]
    changed.loc[mask, "forward_return"] = -y.loc[mask, "forward_return"]
    alternative = run_baselines(x, changed, (first,))
    for attr in ("calibration", "evaluation"):
        before = getattr(run, attr).query("fold == 1")
        after = getattr(alternative, attr)
        assert not before.target.equals(after.target)
        pd.testing.assert_frame_equal(before.drop(columns="target"), after.drop(columns="target"))
    assert alternative.manifest["metrics"] != run.manifest["folds"][0]["metrics"]


def test_future_features_do_not_change_scaler_or_earlier_predictions(panel, run):
    x, y, plans = panel
    first = plans[0]
    fold = prepare_fold(x, y, first)
    pipe = fit_baselines(fold.fit).pipeline
    np.testing.assert_allclose(pipe.named_steps["scale"].mean_, fold.scaler.mean_)
    np.testing.assert_allclose(pipe.named_steps["scale"].scale_, fold.scaler.scale_)
    altered = x.copy()
    dates = x.index.get_level_values("date")
    cut = fold.evaluation.x.index.get_level_values("date")[12]
    altered.loc[dates >= cut, :] += 10
    after = run_baselines(altered, y, (first,)).evaluation
    before = run.evaluation.query("fold == 1")
    pd.testing.assert_frame_equal(before.iloc[:12], after.iloc[:12])
    assert not before.logistic.iloc[12:].equals(after.logistic.iloc[12:])


def test_plan_rejections_and_unsupported_fold(panel):
    x, y, plans = panel
    for invalid in ((), (plans[0], plans[0]), plans[::-1]):
        with pytest.raises(ValueError, match="expanding"):
            run_baselines(x, y, invalid)
    changed = y.copy()
    fit_only = (
        y.index.get_level_values("date") < pd.Timestamp(plans[0].calibration)
    ) & y.target.notna()
    changed.loc[fit_only, "target"] = 1
    changed.loc[fit_only, "forward_return"] = 0.01
    result = run_baselines(x, changed, plans[:2])
    assert [f["logistic_status"] for f in result.manifest["folds"]] == ["SINGLE_CLASS", "OK"]
    assert result.manifest["metrics"]["logistic"] is None
    assert result.manifest["metrics"]["frequency"] is not None


def test_json_replay_and_integrity(tmp_path, run, panel):
    path = run.save(tmp_path)
    assert path.stem == "baselines-" + sha256(path.read_bytes()).hexdigest()
    assert run_baselines(*panel).save(tmp_path) == path
    assert list(tmp_path.iterdir()) == [path]
    payload = json.loads(path.read_bytes())
    assert payload["manifest"] == run.manifest
    assert sum(r["target"] is None for r in payload["evaluation"]) == 40
    assert len(payload["calibration"]) == 80
    with patch.object(Path, "is_junction", return_value=True):
        with pytest.raises(ValueError, match="regular"):
            run.save(tmp_path)
    changed = run_baselines(*panel)
    changed.evaluation.iloc[0, 1] += 0.01
    with pytest.raises(ValueError, match="changed"):
        changed.save(tmp_path)


def test_cli(monkeypatch, tmp_path, panel, capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    main = runpy.run_path(str(EXAMPLES / "check_baselines.py"))["main"]
    main.__globals__.update(ROOT=tmp_path, experiment=lambda: panel)
    monkeypatch.setattr(sys, "argv", ["check_baselines.py"])
    assert main() == 0 and not list(tmp_path.iterdir())
    assert "80 scored" in capsys.readouterr().out
    sys.argv.append("--save")
    assert main() == 0 and len(list(tmp_path.iterdir())) == 1
    sys.argv[-1] = "--private"
    assert main() == 2
    sys.argv.pop()
    x, y, plans = panel
    changed = y.copy()
    changed.loc[y.target.notna(), "target"] = 0
    changed.loc[y.target.notna(), "forward_return"] = 0.0
    main.__globals__.update(experiment=lambda: (x, changed, plans))
    assert main() == 1
    assert "Unavailable" in capsys.readouterr().out
