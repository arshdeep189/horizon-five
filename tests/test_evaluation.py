"""Independent examples, invalid ledgers and honest missing metrics."""

import json
import runpy
import sys
from math import log
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from horizon_five.evaluation import evaluate
from horizon_five.experiments import Run, _digest, date_scores

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def ledger(y=(0, 0, 1, 1), p=(0.1, 0.4, 0.35, 0.8)):
    days = pd.date_range("2023-01-02", periods=len(y), freq="B")
    index = pd.MultiIndex.from_product([days, ["ABC"]], names=["date", "symbol"])
    return pd.DataFrame(
        {
            "target": pd.array(y, dtype="Int8"),
            "reason": ["USED" if v is not None else "OVERLAP" for v in y],
            "fold": 1,
            "logistic": np.asarray(p, dtype=float),
            "frequency": 0.5,
            "momentum": 0.25,
        },
        index=index,
    )


def wrap(frame):
    # A poison pill in the other role would fail the evaluation if it were read.
    return Run(
        frame,
        pd.DataFrame({"target": ["DO NOT SCORE"]}),
        {"is_synthetic": True, "hashes": {"evaluation": _digest(frame)}},
    )


def scores(frame):
    return evaluate(wrap(frame))["overall"]["models"]["logistic"]


def test_four_point_ranking_and_threshold_by_hand():
    m = scores(ledger())
    assert m["confusion"] == [[2, 0], [1, 1]]
    assert m["accuracy"] == m["balanced_accuracy"] == 3 / 4
    assert m["precision"] == 1 and m["recall"] == 0.5 and m["f1"] == 2 / 3
    # Three winning positive-negative pairs out of four.
    assert m["roc_auc"] == 3 / 4
    assert m["average_precision"] == pytest.approx((1 + 2 / 3) / 2)
    assert m["pr_auc"] == pytest.approx(0.5 + 0.5 * (0.5 + 2 / 3) / 2)
    assert m["pr_curve"] == [[1.0, 0.5], [1.0, 2 / 3], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]]
    assert m["log_loss"] == pytest.approx(-sum(map(log, [0.9, 0.6, 0.35, 0.8])) / 4)
    assert m["brier"] == pytest.approx((0.1**2 + 0.4**2 + 0.65**2 + 0.2**2) / 4)


def test_ties_and_sklearn_reference():
    y = [0, 1, 0, 1, 1, 0]
    p = [0, 0.2, 0.4, 0.5, 0.6, 1]
    m = scores(ledger(y, p))
    predicted = np.array(p) >= 0.5
    assert m["confusion"] == confusion_matrix(y, predicted).tolist()
    for name, reference in [
        ("accuracy", accuracy_score),
        ("balanced_accuracy", balanced_accuracy_score),
        ("precision", precision_score),
        ("recall", recall_score),
        ("f1", f1_score),
    ]:
        assert m[name] == pytest.approx(reference(y, predicted))
    assert [b["n"] for b in m["reliability"]] == [1, 1, 2, 1, 1]
    assert m["reliability"][2]["positive_rate"] == 0.5
    assert m["reliability"][4]["mean_p"] == 1
    assert m["calibration_line"]["status"] == "ENDPOINT"
    assert np.isfinite(m["log_loss"])
    assert m["brier"] == pytest.approx(np.mean(np.square(np.subtract(y, p))))


@pytest.mark.parametrize("label", [0, 1])
def test_one_class_preserves_probabilistic_scores(label):
    m = scores(ledger([label] * 4))
    assert m["status"] == "SINGLE_CLASS"
    assert m["log_loss"] > 0 and m["brier"] > 0
    assert m["accuracy"] == (0.25 if label else 0.75)
    for name in (
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
        "average_precision",
    ):
        assert m[name] is None
    assert not m["pr_curve"]


def test_no_predicted_positives_and_constant_scores():
    m = scores(ledger(p=[0.2] * 4))
    assert m["precision"] is None and m["recall"] == m["f1"] == 0
    assert m["roc_auc"] == m["average_precision"] == 0.5
    assert m["calibration_line"]["status"] == "CONSTANT"
    assert m["reliability"][0]["positive_rate"] is None


def test_calibration_line_known_solution_and_non_estimable_cases():
    # Positive rates exactly 1/4 and 3/4, so logit(y-rate) = 0 + 1 * logit(p).
    line = scores(ledger([0, 0, 0, 1, 0, 1, 1, 1], [0.25] * 4 + [0.75] * 4))["calibration_line"]
    assert line["status"] == "OK"
    assert line["intercept"] == pytest.approx(0, abs=1e-6)
    assert line["slope"] == pytest.approx(1, abs=1e-6)
    for p in ([0.1, 0.2, 0.8, 0.9], [0.9, 0.8, 0.8, 0.1]):
        assert scores(ledger(p=p))["calibration_line"]["status"] == "SEPARATION"
    with patch("horizon_five.evaluation.LogisticRegression.fit", side_effect=ConvergenceWarning):
        assert scores(ledger())["calibration_line"]["status"] == "NOT_CONVERGED"


def test_pair_dates_then_average_and_count_missing_outcomes():
    f = ledger([1, 1, 0, None], [0.8, 0.8, 0.6, 0.3])
    f.index = pd.MultiIndex.from_tuples(
        [(f.index[0][0], "A"), (f.index[0][0], "B"), f.index[2], f.index[3]], names=f.index.names
    )
    result = evaluate(wrap(f))
    group = result["overall"]
    assert (group["forecasts"], group["scored"], group["dates"]) == (4, 3, 2)
    assert group["reasons"] == {"USED": 3, "OVERLAP": 1}
    paired = group["paired"]["logistic"]
    assert paired["frequency"]["brier"] == pytest.approx((0.04 + 0.36) / 2 - 0.25)
    assert paired["frequency"]["log_loss"] == pytest.approx(log(0.5) - 0.5 * (log(0.8) + log(0.4)))
    assert paired["momentum"]["brier"] == pytest.approx((0.04 + 0.36) / 2 - (0.75**2 + 0.25**2) / 2)
    assert list(paired["frequency"]["daily"]) == ["2023-01-02", "2023-01-04"]
    assert group["models"]["logistic"]["reliability"][4]["dates"] == 1
    json.dumps(result, allow_nan=False)


def test_empty_and_fully_censored():
    for f in (ledger().iloc[:0], ledger([None] * 4)):
        result = evaluate(wrap(f))
        group = result["overall"]
        assert group["models"]["logistic"]["status"] == "NO_OUTCOMES"
        assert group["paired"]["logistic"]["momentum"] is None
        assert group["dates"] == group["scored"] == 0
        json.dumps(result, allow_nan=False)


def test_incomplete_prediction_withholds_full_comparison():
    frame = ledger()
    frame["fold"] = [1, 1, 2, 2]
    frame.iloc[0, frame.columns.get_loc("logistic")] = np.nan
    report = evaluate(wrap(frame))
    group = report["overall"]
    assert group["models"]["logistic"] == {"available": 3, "status": "INCOMPLETE"}
    assert group["paired"]["logistic"]["frequency"] is None
    assert report["folds"]["2"]["models"]["logistic"]["status"] == "SINGLE_CLASS"
    assert group["models"]["momentum"]["status"] == "OK"


def test_guard_against_tampering_and_leaky_columns():
    run = wrap(ledger())
    before = run.evaluation.copy()
    evaluate(run)
    pd.testing.assert_frame_equal(run.evaluation, before)
    for names in (
        ("frequency",),
        ("frequency", "momentum", "target"),
        ("frequency", "momentum", "x"),
    ):
        with pytest.raises(ValueError, match="distinct"):
            evaluate(run, names)
    run.evaluation["target"] = 0
    with pytest.raises(ValueError, match="unchanged"):
        evaluate(run)
    run = wrap(ledger())
    run.manifest["is_synthetic"] = False
    with pytest.raises(ValueError, match="synthetic"):
        evaluate(run)


def test_date_consistency_and_invalid_inputs():
    split = ledger()
    split.index = pd.MultiIndex.from_tuples(
        [split.index[0], (split.index[0][0], "B"), *split.index[2:]], names=split.index.names
    )
    split["fold"] = [1, 2, 2, 2]
    for bad in (
        split,
        ledger().assign(fold=[1, 2, 1, 2]),
        ledger().assign(reason="OVERLAP"),
        ledger().assign(target=2),
        ledger().iloc[::-1],
        ledger().assign(fold=0),
    ):
        with pytest.raises(ValueError, match="Inconsistent"):
            evaluate(wrap(bad))
    for value in (-0.01, 1.01, np.inf):
        with pytest.raises(ValueError, match="Invalid probability"):
            evaluate(wrap(ledger([0, 1, 1, None], [0.1, 0.2, 0.4, value])))


def test_offline_cli_and_embedded_report(monkeypatch, tmp_path, capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    main = runpy.run_path(str(EXAMPLES / "check_evaluation.py"))["main"]
    sample = wrap(ledger([1, 1, 0, 0]))
    sample.evaluation["fold"] = [1, 1, 2, 2]
    sample = wrap(sample.evaluation)
    sample.manifest["metrics"] = {
        name: date_scores(sample.evaluation.target, sample.evaluation[name])
        for name in ("frequency", "momentum", "logistic")
    }
    main.__globals__.update(ROOT=tmp_path, experiment=lambda: (), run_baselines=lambda: sample)
    monkeypatch.setattr(sys, "argv", ["check_evaluation.py"])
    assert main() == 0 and not list(tmp_path.iterdir())
    sys.argv.append("--save")
    assert main() == 0
    assert "SINGLE_CLASS" in capsys.readouterr().out
    data = json.loads(next(tmp_path.glob("*.json")).read_bytes())
    html = next(tmp_path.glob("*.html")).read_text(encoding="utf-8")
    embedded = html.split('<script id="payload" type="application/json">')[1].split("</script>")[0]
    assert json.loads(embedded) == data == evaluate(sample)
    assert "http://" not in html and "https://" not in html and "__REPORT_JSON__" not in html
    assert main() == 0 and len(list(tmp_path.iterdir())) == 2
    with patch.object(Path, "is_junction", return_value=True):
        with pytest.raises(ValueError, match="regular"):
            main()
    sys.argv[-1] = "--private"
    assert main() == 2
    sys.argv.pop()
    sample.manifest["metrics"]["logistic"]["brier"] += 0.1
    assert main() == 1
