"""Chronology, reproducibility and failure handling for the synthetic model comparison."""

import json
import runpy
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss

from horizon_five.baselines import fit_baselines
from horizon_five.experiments import run_baselines
from horizon_five.study import MODELS, PROTOCOL, _choice, nominate, run_search
from horizon_five.trees import DEFAULTS, FAMILIES, RECIPES, Recipe, _positive, trial
from horizon_five.walk_forward import Block, prepare_fold

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


@pytest.fixture(scope="module")
def panel():
    return runpy.run_path(str(EXAMPLES / "check_walk_forward.py"))["experiment"]()


@pytest.fixture(scope="module")
def study(panel):
    return run_search(*panel)


def test_documented_budget_and_settings():
    plan = (ROOT / "docs" / "tree-protocol.md").read_text(encoding="utf-8")
    assert sha256(plan.encode()).hexdigest() == PROTOCOL
    assert len({r.name for r in RECIPES}) == 9
    assert [[r.value for r in RECIPES if r.family == f] for f in FAMILIES] == [
        [0.1, 1, 10],
        [2, 4, 6],
        [1, 2, 3],
    ]
    assert DEFAULTS == ("lr_1", "rf_2", "xgb_1")
    for recipe in RECIPES:
        assert recipe.parameters()["random_state"] == 42
        if recipe.family == "forest":
            m = recipe.build()
            assert m.max_depth == recipe.value and m.min_samples_leaf == 5 and not m.oob_score
            assert m.n_estimators == 128 and m.n_jobs == 1
        if recipe.family == "boosting":
            m = recipe.build()
            assert m.max_depth == recipe.value and m.early_stopping_rounds is None
            assert m.n_estimators == 60 and m.device == "cpu" and m.n_jobs == 1
    with pytest.raises(ValueError, match="Unknown"):
        Recipe("invalid", "other", 1).build()


def test_ties_use_distance_to_minimum_and_predeclared_order():
    scores = {"xgb_3": 0.50, "rf_6": 0.50009, "lr_1": 0.50018, "lr_0.1": None}
    assert nominate(scores) == "rf_6"
    assert nominate(scores, "logistic") == "lr_1"
    assert nominate({"rf_2": 0.5001, "xgb_1": 0.5}) == "rf_2"
    assert nominate({"lr_1": 0.5, "lr_0.1": 0.50005}) == "lr_0.1"
    assert nominate({"rf_2": None}) is None


def test_reference_models_and_dates_match_phase_ten(panel, study):
    baseline = run_baselines(*panel)
    for role in ("evaluation", "calibration"):
        reference = getattr(baseline, role)
        result = getattr(study, role)
        pd.testing.assert_index_equal(result.index, reference.index)
        for name in ("target", "reason", "fold", "label_end", "frequency", "momentum"):
            pd.testing.assert_series_equal(result[name], reference[name])
        np.testing.assert_allclose(result.lr_1, reference.logistic, atol=1e-10, rtol=0)
    assert len(study.evaluation) == 120
    assert study.evaluation.target.count() == 80
    assert len(study.calibration) == 80


def test_eligible_windows_and_pure_sequential_scores(study):
    folds = study.manifest["folds"]
    assert [f["prior_folds"] for f in folds] == [[], [], [1], [1, 2]]
    assert study.manifest["budget"] == 36
    assert [f["fit_rows"] for f in folds] == [50, 80, 110, 140]
    for f in folds:
        assert f["last_fit_endpoint"] < f["boundaries"]["calibration"]
        previous = study.evaluation.loc[study.evaluation.fold.isin(f["prior_folds"])].dropna(
            subset=["target"]
        )
        if previous.empty:
            assert tuple(f["chosen"].values()) == DEFAULTS and not f["previous_losses"]
        else:
            for r in RECIPES:
                # Balanced two-stock panel allows a row-mean reference here.
                expected = log_loss(previous.target.astype(int), previous[r.name], labels=[0, 1])
                assert f["previous_losses"][r.name] == pytest.approx(expected)
            assert f["chosen"] == {k: nominate(f["previous_losses"], k) for k in FAMILIES}
        for frame in (study.evaluation, study.calibration):
            block = frame.loc[frame.fold == f["fold"]]
            for family, choice in f["chosen"].items():
                pd.testing.assert_series_equal(block[family], block[choice], check_names=False)
        assert len(f["trials"]) == 9
        for t in f["trials"].values():
            assert t["status"] == "OK" and min(t["fit_seconds"], t["predict_seconds"]) >= 0
            assert t["gap"] == pytest.approx(t["validation_log_loss"] - t["train_log_loss"])


def test_all_five_paired_and_fixed_scores(study):
    observed = study.evaluation.dropna(subset=["target"])
    total = study.manifest["sequential"]["overall"]
    assert set(total["models"]) == set(MODELS)
    assert total["scored"] == 80 and total["dates"] == 40
    for name in MODELS:
        m = total["models"][name]
        assert study.evaluation[name].between(0, 1).all()
        assert m["log_loss"] == pytest.approx(log_loss(observed.target.astype(int), observed[name]))
        for ref, record in total["paired"][name].items():
            assert len(record["daily"]) == 40
            assert record["log_loss"] == pytest.approx(
                m["log_loss"] - total["models"][ref]["log_loss"]
            )
    for name, loss in study.manifest["fixed_recipe_losses"].items():
        assert loss == pytest.approx(log_loss(observed.target.astype(int), observed[name]))


def test_changing_prior_overlapping_and_current_labels_cannot_reselect(panel, study):
    x, y, plans = panel
    changed = y.copy()
    # The last calibration block coincides with the third evaluation block.
    mask = (
        y.index.get_level_values("date") >= pd.Timestamp(plans[-1].calibration)
    ) & y.target.notna()
    changed.loc[mask, "target"] = 1 - y.loc[mask, "target"]
    changed.loc[mask, "forward_return"] = -y.loc[mask, "forward_return"]
    other = run_search(x, changed, plans)
    assert not study.evaluation.target.equals(other.evaluation.target)
    assert study.manifest["fixed_recipe_losses"] != other.manifest["fixed_recipe_losses"]
    for before, after in zip(study.manifest["folds"], other.manifest["folds"], strict=True):
        assert before["chosen"] == after["chosen"]
        assert before["previous_losses"] == after["previous_losses"]
    for role in ("calibration", "evaluation"):
        pd.testing.assert_frame_equal(
            getattr(study, role).drop(columns="target"),
            getattr(other, role).drop(columns="target"),
            check_exact=True,
        )


def test_future_inputs_do_not_change_earlier_forecasts(panel, study):
    x, y, plans = panel
    changed = x.copy()
    first = plans[0]
    day = study.evaluation.index.get_level_values("date")[12]
    changed.loc[x.index.get_level_values("date") >= day, :] += 50
    other = run_search(changed, y, (first,))
    pd.testing.assert_frame_equal(study.evaluation.iloc[:12], other.evaluation.iloc[:12])
    assert not study.evaluation.logistic.iloc[12:30].equals(other.evaluation.logistic.iloc[12:])


def test_single_class_and_invalid_runs(panel, tmp_path):
    x, y, plans = panel
    changed = y.copy()
    ready = y.target.notna()
    changed.loc[ready, "target"] = 1
    changed.loc[ready, "forward_return"] = 0.01
    run = run_search(x, changed, plans[:1])
    assert all(t["status"] == "SINGLE_CLASS" for t in run.manifest["folds"][0]["trials"].values())
    assert run.manifest["development_nomination"] is None
    report = run.manifest["sequential"]["overall"]
    assert report["models"]["frequency"]["status"] == "SINGLE_CLASS"
    assert report["paired"]["forest"]["frequency"] is None
    assert json.loads(run.save(tmp_path).read_bytes())["evaluation"][0]["forest"] is None
    with pytest.raises(ValueError, match="expanding"):
        run_search(x, y, plans[::-1])
    private = x.copy()
    private.attrs["is_synthetic"] = False
    with pytest.raises(ValueError, match="synthetic"):
        run_search(private, y, plans)


def test_historical_evidence_can_switch_every_default(study):
    earlier = study.evaluation.iloc[:2].copy()
    earlier["target"] = [0, 1]
    for recipe in RECIPES:
        earlier[recipe.name] = 0.5
    for name in ("lr_10", "rf_6", "xgb_3"):
        earlier[name] = [0.1, 0.9]
    assert tuple(_choice([earlier])["chosen"].values()) == ("lr_10", "rf_6", "xgb_3")
    earlier["rf_6"] = [0.1, np.nan]
    assert _choice([earlier])["chosen"]["forest"] == "rf_2"


def test_trial_rejects_unpaired_or_overlapping_rows(panel):
    x, y, plans = panel
    fold = prepare_fold(x, y, plans[0])
    with pytest.raises(ValueError, match="aligned"):
        trial(RECIPES[4], Block(fold.fit.x, fold.fit.y.iloc[::-1]), fold.evaluation.x)
    with pytest.raises(ValueError, match="overlap"):
        trial(RECIPES[4], fold.fit, fold.fit.x)
    invalid = fold.evaluation.x.copy()
    invalid.attrs["is_synthetic"] = False
    with pytest.raises(ValueError, match="synthetic"):
        trial(RECIPES[-1], fold.fit, invalid)


def test_model_failures_and_invalid_probabilities(panel):
    x, y, plans = panel
    fold = prepare_fold(x, y, plans[0])
    with patch.object(Recipe, "build", side_effect=ConvergenceWarning("failed")):
        predictions, meta = trial(RECIPES[0], fold.fit, fold.evaluation.x)
        assert np.isnan(predictions).all()
        assert meta["status"] == "FAILED" and meta["error"] == "ConvergenceWarning"
    fake = Mock(classes_=np.array([0, 1]))
    for values in ((-1, 2), (0.2, 0.4), (np.nan, 0.5), (0.25, 0.25, 0.50)):
        fake.predict_proba.return_value = [values]
        with pytest.raises(ValueError, match="probabilities"):
            _positive(fake, x.iloc[:1])
    assert fit_baselines(fold.fit, rates_only=True).pipeline is None


def test_saved_run_and_cli(study, tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    main = runpy.run_path(str(EXAMPLES / "check_trees.py"))["main"]
    copy = deepcopy(study)
    main.__globals__.update(ROOT=tmp_path, experiment=lambda: (), run_search=lambda: copy)
    monkeypatch.setattr(sys, "argv", ["check_trees.py"])
    assert main() == 0 and not (tmp_path / "runs").exists()
    assert "36 planned fits" in capsys.readouterr().out
    sys.argv.append("--save")
    assert main() == 0
    saved = next((tmp_path / "runs").glob("trees-*.json"))
    assert saved.stem == "trees-" + sha256(saved.read_bytes()).hexdigest()
    assert json.loads(saved.read_bytes())["manifest"] == copy.manifest
    sys.argv[-1] = "--private"
    assert main() == 2
    sys.argv.pop()
    copy.manifest["folds"][0]["trials"]["rf_2"]["status"] = "FAILED"
    assert main() == 1
    monkeypatch.setitem(main.__globals__, "PROTOCOL", "changed")
    assert main() == 1
