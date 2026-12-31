"""Rehearse one synthetic fold. Never fit on a selection-study seed in CI."""

import json
import runpy
import shutil
from concurrent.futures import Future
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss, log_loss

from horizon_five.data.controls import generate_control_market
from horizon_five.expansion import ledger, nested, selection, selection_audit
from horizon_five.expansion.clock import UNIVERSE
from horizon_five.expansion.matrix import build_matrix
from horizon_five.expansion.panel import prepare_panel
from horizon_five.expansion.protocol import CLOCK
from horizon_five.expansion.selection_audit import audit, primary
from horizon_five.expansion.selection_plan import CASES, DEVELOPMENT_SEEDS, NAMES

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "selection-protocol.json"
DEMO = runpy.run_path(str(ROOT / "examples" / "run_selection.py"))
KEY = "42/weak/1"


class LocalPool:
    """Keep the real worker in this process so tests can observe the exact order of writes."""

    def __init__(self, *, max_workers, mp_context):
        assert max_workers == 1 and mp_context.get_start_method() == "spawn"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def submit(self, fn, *args):
        future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    root = tmp_path_factory.mktemp("selection") / "run"
    folder = root / KEY
    calls, graded, completed = [], [], []
    fit, grade = selection._predict, ledger._grade

    def observe(candidate, stop, training, target, future):
        if stop == 1300:
            assert (folder / "choice.json").exists()
            assert not (folder / "outer.parquet").exists()
        assert training.index.equals(target.index)
        assert target.index.get_level_values("position").max() == stop - 6
        calls.append((stop, candidate.name))
        return fit(candidate, stop, training, target, future)

    def record(panel, block, data):
        if block.role == "evaluation":
            file = {900: "inner-1", 1100: "inner-2", 1500: "outer"}[block.start]
            saved = pd.read_parquet(folder / f"{file}.parquet")
            assert len(saved) == 2400 and not set(saved).intersection(nested.OUTCOMES)
            assert not (folder / "outcomes.parquet").exists()
            graded.append(file)
        return grade(panel, block, data)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nested, "ProcessPoolExecutor", LocalPool)
        patch.setattr(selection, "_predict", observe)
        patch.setattr(ledger, "_grade", record)
        code = nested.run_grid(root, PLAN, study=False, progress=completed.append)
    assert calls == [(stop, name) for stop in (900, 1100, 1300) for name in NAMES]
    assert graded == ["inner-1", "inner-2", "outer"]
    assert completed == [42]
    return root, code


def test_audit_is_read_only_and_losses_match_sklearn(rehearsal, monkeypatch):
    root, code = rehearsal
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*")}

    def refuse(*args):
        pytest.fail("Report must not fit")

    monkeypatch.setattr(selection, "_predict", refuse)
    result = audit(root, PLAN, code, study=False)
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*")}
    assert len(result) == 1
    row = result.iloc[0]
    assert row.seed == 42 and row.case == "weak"
    obs = pd.read_parquet(root / KEY / "outcomes.parquet")
    pred = pd.read_parquet(root / KEY / "outer.parquet")
    assert pred.selected.equals(pred[row.fold_1])
    assert obs.target.count() == 2340 and obs.reason.eq("OVERLAP").sum() == 60
    y = obs.target.dropna().to_numpy(dtype=int)
    for name in nested.METHODS:
        p = pred[name].iloc[:2340].to_numpy(dtype=float)
        assert row[f"loss_{name}"] == pytest.approx(log_loss(y, p), abs=1e-12)
        assert row[f"brier_{name}"] == pytest.approx(brier_score_loss(y, p), abs=1e-12)
        assert row[f"loss_{name}_vs_reference"] == pytest.approx(
            row[f"loss_{name}"] - row.loss_reference, abs=1e-12
        )
    assert row.loss_selected_vs_frequency == pytest.approx(
        row.loss_selected - row.loss_frequency, abs=1e-12
    )
    with pytest.raises(ValueError, match="full ordered"):
        primary(result)


def test_wrong_receipt_or_promotion_or_overwrite(rehearsal):
    root, code = rehearsal
    with pytest.raises(ValueError, match="receipt"):
        audit(root, PLAN, "0" * 64, study=False)
    with pytest.raises(ValueError, match="registration"):
        audit(root, PLAN, code, study=True)
    with pytest.raises(FileExistsError):
        nested.run_grid(root, PLAN, study=False)


@pytest.mark.parametrize("failure", ["extra", "missing", "hash", "filelist", "protocol"])
def test_corrupt_evidence_never_produces_partial_results(rehearsal, tmp_path, failure):
    source, code = rehearsal
    root = shutil.copytree(source, tmp_path / "bad")
    manifest = root / "manifest.json"
    desc = json.loads(manifest.read_bytes())
    outer = root / KEY / "outer.parquet"
    if failure == "extra":
        (root / "unplanned").touch()
    elif failure == "missing":
        outer.unlink()
    elif failure == "hash":
        outer.write_bytes(b"bad")
    else:
        if failure == "filelist":
            desc["files"][KEY].pop("outer.parquet")
        else:
            desc["protocol"] = "unknown"
        manifest.write_text(json.dumps(desc))
        code = sha256(manifest.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="archive|decision file|checksum"):
        audit(root, PLAN, code, study=False)


@pytest.mark.parametrize(
    "failure",
    [
        "schema",
        "reordered",
        "probability",
        "tail_nan",
        "frequency",
        "origin",
        "endpoint",
        "selected",
        "target",
        "mature",
        "reason",
        "overlap",
        "unknown",
        "cutoff",
        "inner_stop",
        "loss",
        "choice",
        "inner_forecast",
        "inner_frequency",
    ],
)
def test_semantic_checks_even_with_updated_checksums(rehearsal, tmp_path, failure):
    source, _ = rehearsal
    root = shutil.copytree(source, tmp_path / "altered")
    manifest = root / "manifest.json"
    desc = json.loads(manifest.read_bytes())
    if failure in {"cutoff", "inner_stop", "loss", "choice"}:
        file = root / KEY / "choice.json"
        d = json.loads(file.read_bytes())
        if failure == "cutoff":
            d["cutoff"] += 1
        elif failure == "inner_stop":
            d["windows"][0]["last_fit_endpoint"] += 1
        elif failure == "loss":
            d["losses"]["reference"] += 0.001
        else:
            d["selected"] = "bogus"
        file.write_text(json.dumps(d))
    else:
        outcomes = {"target", "mature", "reason", "overlap", "unknown"}
        stem = "outcomes" if failure in outcomes else "outer"
        if failure.startswith("inner_"):
            stem = "inner-1"
        file = root / KEY / f"{stem}.parquet"
        frame = pd.read_parquet(file)
        if failure == "schema":
            frame["target"] = 0
        elif failure == "reordered":
            frame = frame.iloc[::-1]
        elif failure == "probability":
            frame.loc[0, "boost_1"] = 1.1
        elif failure == "tail_nan":
            frame.loc[2399, "recent_500"] = np.nan
        elif failure in {"frequency", "inner_frequency"}:
            frame.loc[0, "frequency"] = 0.0
        elif failure == "origin":
            frame["as_of_at"] = frame.as_of_at.dt.as_unit("ns")
            frame.loc[0, "as_of_at"] += pd.Timedelta(nanoseconds=1)
        elif failure == "endpoint":
            frame.loc[0, "label_end"] += 1
        elif failure == "selected":
            frame.loc[0, "selected"] = 0.0
        elif failure == "target":
            frame.loc[0, "target"] = 1 - frame.loc[0, "target"]
        elif failure == "mature":
            frame["mature_at"] = frame.mature_at.dt.as_unit("ns")
            frame.loc[0, "mature_at"] += pd.Timedelta(nanoseconds=1)
        elif failure == "reason":
            frame.loc[0, "reason"] = "MISSING_ENDPOINT"
        elif failure == "overlap":
            frame.loc[2399, "target"] = 0
        elif failure == "unknown":
            frame.loc[0, "target"] = pd.NA
        else:
            frame.loc[0, "reference"] = 0.125
        frame.to_parquet(file, index=False)
    desc["files"][KEY][file.name] = sha256(file.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(desc))
    with pytest.raises(ValueError):
        audit(root, PLAN, sha256(manifest.read_bytes()).hexdigest(), study=False)


@pytest.mark.parametrize("workers", [0, True, 9, 1.0])
def test_worker_limit(tmp_path, workers):
    with pytest.raises(ValueError, match="workers"):
        nested.run_grid(tmp_path / "invalid", PLAN, study=False, workers=workers)


def test_failed_worker_keeps_seed_and_suppresses_receipt(monkeypatch, tmp_path):
    root = tmp_path / "failure"
    monkeypatch.setattr(nested, "ProcessPoolExecutor", LocalPool)

    def fail(*args):
        raise ValueError("failed candidate")

    monkeypatch.setattr(nested, "_decision", fail)
    with pytest.raises(ValueError, match="failed seeds"):
        nested.run_grid(root, PLAN, study=False)
    assert "failed candidate" in (root / "failure-42.json").read_text()
    assert not (root / "manifest.json").exists()


def test_invalid_seed_or_feature_matrix(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="outside"):
        nested._run_seed(tmp_path, 42, True)
    real = build_matrix

    def missing(panel):
        batch = real(panel)
        batch.audit.iloc[0] = "MISSING"
        return batch

    monkeypatch.setattr(nested, "build_matrix", missing)
    with pytest.raises(ValueError, match="outer features"):
        nested._run_seed(tmp_path, 42, False)


def test_incomplete_evaluation_preserves_evidence(tmp_path, monkeypatch, rehearsal):
    root, _ = rehearsal
    choice = json.loads((root / KEY / "choice.json").read_bytes())
    panel = prepare_panel(
        CLOCK,
        generate_control_market(CLOCK.size, seed=42, effect=CASES[1].initial, universe=UNIVERSE),
    )
    pred = pd.read_parquet(root / KEY / "outer.parquet").set_index(["position", "symbol"])
    monkeypatch.setattr(
        nested,
        "choose",
        lambda *a, **k: selection.Choice(1, 1300, (), choice["losses"], choice["selected"]),
    )
    monkeypatch.setattr(nested, "forecast_menu", lambda *a: pred[list(nested.METHODS[:-1])].copy())
    monkeypatch.setattr(nested, "coverage", lambda *a: {"complete": False})
    with pytest.raises(ValueError, match="Incomplete outer"):
        nested._decision(tmp_path, panel, pd.DataFrame(), nested.EVALUATIONS[0])
    assert (tmp_path / "outcomes.parquet").exists()


def test_primary_resamples_twenty_whole_weak_paths():
    fake = pd.DataFrame(
        [
            {
                "seed": s,
                "case": c.name,
                "loss_selected_vs_reference": i / 10 if c.name == "weak" else 123.0,
            }
            for i, s in enumerate(DEVELOPMENT_SEEDS)
            for c in CASES
        ]
    )
    rng = np.random.default_rng(161700)
    samples = rng.choice(np.arange(20) / 10, (5000, 20), replace=True)
    expected = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    np.testing.assert_allclose(primary(fake), [0.95, *expected], rtol=0, atol=1e-15)
    for broken in [fake.iloc[:-1], fake.iloc[::-1], fake.assign(loss_selected_vs_reference=np.nan)]:
        with pytest.raises(ValueError):
            primary(broken)


@pytest.mark.parametrize(
    ("lo", "hi", "result"),
    [
        (-1, -0.1, "LOWER_LOSS"),
        (-1, 0, "INCONCLUSIVE"),
        (0, 1, "INCONCLUSIVE"),
        (0.1, 1, "HIGHER_LOSS"),
    ],
)
def test_touching_zero_is_inconclusive(lo, hi, result):
    assert DEMO["verdict"](lo, hi) == result


def test_loss_clips_only_when_scoring():
    p = np.array([[0.0, 1.0]])
    loss = selection_audit._log_loss(np.array([[True, False]]), p)
    assert np.isfinite(loss).all() and (loss > 30).all()
    np.testing.assert_array_equal(p, [[0.0, 1.0]])


def test_published_tables_match_all_path_summaries():
    """No model fits or study archive required for this documentation check."""
    docs = ROOT / "docs"
    record = json.loads((docs / "selection-by-seed.json").read_bytes())
    assert record["protocol"] == nested.SELECTION_ID
    assert len(record["receipt"]) == 64
    paths = pd.DataFrame(record["paths"])
    assert len(paths) == 60
    assert paths.filter(regex="^fold_").shape == (60, 5)
    assert paths.filter(regex="^fold_").isin(NAMES).all().all()
    for metric in ("loss", "brier"):
        for method in nested.METHODS:
            np.testing.assert_allclose(
                paths[f"{metric}_{method}_vs_reference"],
                paths[f"{metric}_{method}"] - paths[f"{metric}_reference"],
                atol=1e-12,
                rtol=0,
            )
        np.testing.assert_allclose(
            paths[f"{metric}_selected_vs_frequency"],
            paths[f"{metric}_selected"] - paths[f"{metric}_frequency"],
            atol=1e-12,
            rtol=0,
        )
    tables = DEMO["render"](paths, record["receipt"])
    assert tables == (docs / "selection-results.md").read_text(encoding="utf-8")
