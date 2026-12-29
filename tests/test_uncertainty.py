"""Regression checks for paired date resampling, sparse slices and the development lock."""

import json
import runpy
import sys
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss

from horizon_five import evidence, lab, stress
from horizon_five.evidence import CLOCK, FILES, confidence, read_lock, regimes, run_evidence
from horizon_five.experiments import _digest
from horizon_five.review import run_review
from horizon_five.uncertainty import _indices, fold_sensitivity, offsets, stationary_intervals

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
EXAMPLES = ROOT / "examples"


@pytest.fixture(scope="module")
def replay():
    experiment = runpy.run_path(str(EXAMPLES / "check_walk_forward.py"))["experiment_with_market"]
    x, y, plans, market = experiment()
    return run_review(x, y, plans), market


@pytest.fixture(scope="module")
def result(replay):
    return run_evidence(*replay, DOCS)


def test_stationary_indices_reference_loop():
    n, length, size = 17, 4, 8
    rng = np.random.default_rng(77)
    restart = rng.random((size, n)) < 1 / length
    start = rng.integers(n, size=(size, n))
    expected = start.copy()
    for row in range(size):
        for j in range(1, n):
            if not restart[row, j]:
                expected[row, j] = (expected[row, j - 1] + 1) % n
    assert np.any((expected[:, :-1] == n - 1) & (expected[:, 1:] == 0))
    np.testing.assert_array_equal(_indices(np.random.default_rng(77), n, length, size), expected)


def test_shared_draws_constants_short_series_and_seed():
    x = np.arange(80, dtype=float)
    daily = pd.DataFrame({"a": x, "b": -2 * x, "constant": 0.25})
    one = stationary_intervals(daily, seed=123)
    assert one == stationary_intervals(daily, seed=123)
    assert one != stationary_intervals(daily, seed=124)
    for length in ("10", "20", "40"):
        assert one["constant"][length] == [0.25, 0.25]
        assert one["b"][length] == pytest.approx([-2 * z for z in reversed(one["a"][length])])
    short = stationary_intervals(daily.iloc[:39], seed=123)["a"]
    assert short["10"] and short["20"] is short["40"] is None


@pytest.mark.parametrize("bad", [[0, 2], [0, 0], [1, 0], [-1, 0], ["a", "b"], [], [1, 2]])
def test_never_compress_gaps(bad):
    with pytest.raises(ValueError):
        stationary_intervals(pd.DataFrame({"a": np.ones(len(bad))}, index=bad), seed=1)


def test_invalid_values_and_offsets():
    for x in (np.nan, np.inf, -np.inf):
        series = pd.Series([1.0, x])
        with pytest.raises(ValueError):
            stationary_intervals(series.to_frame(), seed=1)
        with pytest.raises(ValueError):
            offsets(series)
    with pytest.raises(ValueError):
        stationary_intervals(pd.DataFrame([[1, 2]], columns=["a", "a"]), seed=1)
    with pytest.raises(ValueError):
        stationary_intervals(pd.DataFrame({"a": [0]}), seed=True)
    with pytest.raises(ValueError):
        offsets(pd.Series([1, 2], index=[2, 2]))
    rows = offsets(pd.Series([1, 3, 6], index=[0, 5, 12]))
    assert [r["delta"] for r in rows] == [2, None, 6, None, None]


def test_whole_fold_enumeration_and_preserved_positions():
    values = [-1, 2, 3, 5]
    positions = [i for i in range(60) if i % 15 < 10]
    delta = pd.Series(np.repeat(values, 10), index=positions)
    result = fold_sensitivity(delta)
    assert result["fold_means"] == values
    assert result["leave_one_out"][0] == pytest.approx(10 / 3)
    assert [r["dates"] for r in result["offsets"]] == [8] * 5
    draws = [sum(group) / 4 for group in product(values, repeat=4)]
    assert result["resamples"] == len(draws) == 256
    assert result["central_95"] == pytest.approx(np.percentile(draws, [2.5, 97.5]))
    with pytest.raises(ValueError):
        fold_sensitivity(delta.reset_index(drop=True))


def test_regime_boundaries_and_future_perturbation():
    m = pd.Series(100.0, index=CLOCK[:100], name="MARKET")
    m.attrs["is_synthetic"] = True
    m.iloc[60:64] = [95, 105, 94.99, 105.01]
    before = regimes(m)
    assert before.iloc[:60].isna().all()
    assert before.iloc[60:64].tolist() == ["SIDEWAYS", "SIDEWAYS", "DOWN", "UP"]
    m.iloc[64:] *= 0.1
    pd.testing.assert_series_equal(before.iloc[:64], regimes(m).iloc[:64])
    for bad in (m.iloc[:60], m.drop(m.index[5]), m.rename("OTHER"), m * 0, m * np.inf):
        with pytest.raises(ValueError):
            regimes(bad)


def test_confidence_both_tails_and_threshold():
    p = pd.Series([0, 0.3, 0.301, 0.4, 0.401, 0.5, 0.599, 0.6, 0.699, 0.7, 1])
    assert confidence(p).tolist() == (
        ["HIGH"] * 2 + ["MID"] * 2 + ["LOW"] * 3 + ["MID"] * 2 + ["HIGH"] * 2
    )
    index = pd.MultiIndex.from_tuples(
        [(CLOCK[0], "A"), (CLOCK[0], "B"), (CLOCK[1], "A")], names=["date", "symbol"]
    )
    f = pd.DataFrame(
        {"target": [1, 0, 1], "model": [0.5, 0.5, 0.9], "frequency": 0.5, "momentum": 0.5},
        index=index,
    )
    row = evidence._group(f, "model")
    assert row["n"] == 3 and row["errors"] == 1 and row["accuracy"] == 2 / 3
    assert row["log_loss"] == pytest.approx((-np.log(0.5) - np.log(0.9)) / 2)
    assert row["paired"]["momentum"] == pytest.approx(row["log_loss"] - np.log(2))
    empty = evidence._group(f.iloc[:0], "model")
    assert empty["sparse"] and empty["dates"] == empty["errors"] == empty["n"] == 0
    assert empty["accuracy"] is empty["log_loss"] is empty["paired"]["frequency"] is None


@pytest.mark.parametrize("name", FILES)
def test_protocol_newline_and_tamper(tmp_path, name):
    for file in FILES:
        (tmp_path / file).write_bytes(
            (DOCS / file).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        )
    assert read_lock(tmp_path) == read_lock(DOCS)
    (tmp_path / name).write_bytes(b"edited")
    with pytest.raises(ValueError, match="Frozen file"):
        read_lock(tmp_path)


def test_config_drift_and_reserved_seed(monkeypatch):
    lock = read_lock(DOCS)
    assert not lock["real_market_training"] and not lock["p4_trading_use"]
    assert lock["reserved_simulation"]["seed"] not in (42, *stress.SEEDS)
    monkeypatch.setattr(evidence, "REPLICATES", 4999)
    with pytest.raises(ValueError, match="configuration"):
        read_lock(DOCS)


def test_replay_is_paired_without_mutating_source(replay, result):
    source, _ = replay
    assert result.evaluation.equals(source.evaluation)
    assert "evidence" not in source.manifest
    assert result.manifest["scores"] == source.manifest["scores"]
    report = result.manifest["evidence"]
    assert len(report["comparisons"]) == 6
    scored = source.evaluation.dropna(subset=["target"])
    assert len(scored) == 80
    for name, refs in report["comparisons"].items():
        assert set(refs) == {"frequency", "momentum"}
        for ref, stats in refs.items():
            actual = log_loss(scored.target, scored[name]) - log_loss(scored.target, scored[ref])
            assert stats["delta"] == pytest.approx(actual)
            assert stats["brier"] == pytest.approx(
                result.manifest["scores"]["overall"]["paired"][name][ref]["brier"]
            )
            assert stats["dates"] == 40 and stats["status"] == "DEVELOPMENT_SENSITIVITY_ONLY"
        for groups in report["groups"][name].values():
            assert sum(v["n"] for v in groups.values()) == 80
            assert (
                sum(v["errors"] for v in groups.values())
                == ((scored[name] >= 0.5) != scored.target).sum()
            )
    groups = report["groups"]["logistic"]
    assert groups["regime"]["DOWN"]["dates"] == 4
    assert groups["regime"]["DOWN"]["sparse"]
    assert not groups["regime"]["SIDEWAYS"]["sparse"]
    assert groups["confidence"]["HIGH"]["n"] == 29


@pytest.mark.parametrize(
    "fault", ["market", "decision", "config", "shift", "missing", "ledger", "policy"]
)
def test_reject_wrong_inputs_before_controls(fault, replay, monkeypatch):
    source, market = deepcopy(replay)
    meta, f = source.manifest, source.evaluation
    monkeypatch.setattr(evidence, "run_controls", lambda: pytest.fail("already invalid"))
    if fault == "market":
        market.iloc[2] += 1
    elif fault == "decision":
        meta["folds"][0]["chosen"]["logistic"] = "lr_10"
    elif fault == "config":
        meta["configurations"]["lr_1"]["parameters"]["C"] = 0.1
    elif fault == "shift":
        f["label_end"] = f.label_end.iloc[0]
    elif fault == "missing":
        f.loc[f.reason == "OVERLAP", "forest"] = np.nan
    elif fault == "ledger":
        f.loc[f.fold == 2, "momentum"] = 0.5
    else:
        f["logistic_policy"] = f.target.fillna(0).astype(float)
    if fault != "ledger":
        meta["hashes"]["evaluation"] = _digest(f)
    with pytest.raises(ValueError):
        run_evidence(source, market, DOCS)


def test_controls_match_independent_lab_scores(result):
    data = result.manifest["evidence"]["controls"]
    assert [r["seed"] for r in data["seeds"]] == list(stress.SEEDS)
    original = lab.run_trial(1401)
    for k, v in data["seeds"][0]["scenarios"].items():
        row = "planted -> reversed" if k == "transfer" else k
        assert v["delta"] == pytest.approx(original.loc[row, "delta"], abs=1e-12)
        assert all(i["dates"] == 200 for i in v["offsets"])
        assert set(v["intervals"]) == {"10", "20", "40"}
    assert data["direction_check"]
    assert (
        sum(data["summary"]["null"][k] for k in ("below_zero", "above_zero", "includes_zero")) == 5
    )


def test_control_guards(monkeypatch):
    with pytest.raises(ValueError, match="seeds"):
        stress.control_losses(123)
    with pytest.raises(ValueError, match="complete"):
        stress._daily(None, pd.DataFrame(), CLOCK[:2])
    index = pd.MultiIndex.from_product([CLOCK[:2], lab.SYMBOLS], names=["date", "symbol"])
    full = pd.DataFrame({"up": 0, "high_days": 0}, index=index)
    fit = lab.FrozenFit(CLOCK[0], 0.0, (0.5,) * 6, 0.5)
    with pytest.raises(ValueError, match="complete"):
        stress._daily(fit, full, CLOCK[:2])
    with pytest.raises(ValueError, match="complete"):
        stress._daily(
            replace(fit, last_label_end=CLOCK[0] - pd.Timedelta(days=1)),
            full.assign(high_days=6),
            CLOCK[:2],
        )
    monkeypatch.setattr(lab, "observations", lambda *args: None)
    counts = iter([0, 1, 2])
    monkeypatch.setattr(lab, "split", lambda *args: (None, full.assign(high_days=next(counts))))
    monkeypatch.setattr(lab, "fit", lambda x: fit)
    with pytest.raises(ValueError, match="predictors"):
        stress.control_losses(1401)


def test_cli_and_content_addressed_outputs(tmp_path, monkeypatch, result, capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    main = runpy.run_path(str(EXAMPLES / "check_uncertainty.py"))["main"]
    (tmp_path / "docs").mkdir()
    for file in FILES:
        (tmp_path / "docs" / file).write_bytes((DOCS / file).read_bytes())
    copy = deepcopy(result)
    main.__globals__.update(
        ROOT=tmp_path,
        experiment_with_market=lambda: (None,) * 4,
        run_review=lambda *a: None,
        run_evidence=lambda *a: copy,
    )
    monkeypatch.setattr(sys, "argv", ["check_uncertainty.py"])
    assert main() == 0 and not (tmp_path / "runs").exists()
    sys.argv.append("--save")
    assert main() == 0 and main() == 0
    saved = list((tmp_path / "runs").glob("uncertainty-*"))
    assert len(saved) == 2
    for path in saved:
        assert path.stem == "uncertainty-" + sha256(path.read_bytes()).hexdigest()
        if path.suffix == ".json":
            assert json.loads(path.read_bytes())["manifest"] == result.manifest
        else:
            page = path.read_text(encoding="utf-8")
            assert "Synthetic" in page and "0.069411" in page and "<script" not in page
            assert all(str(seed) in page for seed in stress.SEEDS)
    assert "Real training blocked" in capsys.readouterr().out
    sys.argv[-1] = "--private"
    assert main() == 2
    sys.argv.pop()
    copy.manifest["evidence"]["controls"]["direction_check"] = False
    assert main() == 1
    (tmp_path / "docs" / "synthetic-lock.json").unlink()
    assert main() == 1
