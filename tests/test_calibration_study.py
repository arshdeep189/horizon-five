"""Exercise write order, read-only replay, fallback handling and whole-path inference."""

import json
import runpy
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss, log_loss

from horizon_five.expansion import calibration_archive as archive
from horizon_five.expansion import calibration_audit as audit
from horizon_five.expansion.calibration_scores import (
    METHODS,
    PAIRS,
    decision,
    evaluate,
    primary,
    score_path,
)
from horizon_five.expansion.recalibration_plan import CASES, STUDY_SEEDS

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "recalibration-protocol.json"


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    dest = tmp_path_factory.mktemp("calibration") / "archive"
    progress = []
    receipt = archive.create(dest, PLAN, study=False, progress=progress.append)
    assert progress == [42]
    assert sha256((dest / "manifest.json").read_bytes()).hexdigest() == receipt
    assert len(list(dest.rglob("*.parquet"))) == 20
    return dest, receipt


@pytest.fixture(scope="module")
def sample(rehearsal):
    dest, receipt = rehearsal
    return next(audit.read_paths(dest, PLAN, receipt, study=False))


def test_read_only_coverage_and_sklearn_agreement(rehearsal, sample, monkeypatch):
    dest, receipt = rehearsal
    original = {p: p.stat().st_mtime_ns for p in dest.rglob("*")}

    def refuse(*args, **kwargs):
        pytest.fail("Replay must not rerun the forecasting engine")

    monkeypatch.setattr(archive, "run_fold", refuse)
    result = evaluate(dest, PLAN, receipt, study=False)
    assert result["primary"] is None
    assert original == {p: p.stat().st_mtime_ns for p in dest.rglob("*")}
    assert len(result["paths"]) == 1
    record = result["paths"][0]
    seed, case, frame, maps = sample
    assert seed == 42 and case == "weak" and len(frame) == 11700
    assert Counter(m.status for m in maps) == {"FITTED": 3, "NONPOSITIVE_SLOPE": 2}
    assert record["dates"] == 975
    y = frame.target.to_numpy(dtype=int)
    for name, metric in [("log_loss", log_loss), ("brier", brier_score_loss)]:
        scores = record[name]
        for method in METHODS:
            assert scores[method] == pytest.approx(metric(y, frame[method]), abs=1e-12)
        for a, b in PAIRS:
            assert scores[f"{a}_minus_{b}"] == pytest.approx(scores[a] - scores[b], abs=1e-12)
    for method in ["raw", "policy"]:
        review = record["diagnostics"][method]
        assert review["line"]["status"] == "OK"
        assert sum(b["n"] for b in review["bins"]) == len(frame)
        for b in review["bins"]:
            if not b["n"]:
                assert b["mean_p"] is b["positive_rate"] is None


def test_refuse_overwrite_bad_mode_or_receipt(rehearsal):
    root, code = rehearsal
    with pytest.raises(FileExistsError):
        archive.create(root, PLAN, study=False)
    with pytest.raises(ValueError, match="explicitly"):
        archive.schedule(1)
    with pytest.raises(ValueError, match="unregistered"):
        evaluate(root, PLAN, code, study=True)
    with pytest.raises(ValueError, match="receipt"):
        evaluate(root, PLAN, "0" * 64, study=False)
    with pytest.raises(ValueError, match="stage manifest"):
        audit._read(root, {})


@pytest.mark.parametrize("failure", ["order", "missing", "error"])
def test_write_failure_records_path_and_prevents_manifest(tmp_path, monkeypatch, failure):
    def failed(panel, fold, *, save):
        if failure == "order":
            save("evaluation_outcomes", pd.DataFrame())
        elif failure == "error":
            raise RuntimeError("base fit failed")

    root = tmp_path / "broken"
    monkeypatch.setattr(archive, "run_fold", failed)
    with pytest.raises(ValueError, match="42/weak/1"):
        archive.create(root, PLAN, study=False)
    info = json.loads((root / "failure.json").read_bytes())
    assert info["at"] == "42/weak/1" and info["error"]
    assert not (root / "manifest.json").exists()


@pytest.mark.parametrize("change", ["bytes", "missing", "extra", "changed_protocol"])
def test_archive_integrity(tmp_path, rehearsal, change):
    src, receipt = rehearsal
    root = shutil.copytree(src, tmp_path / "altered")
    first = root / "42/weak/1/calibration_forecasts.parquet"
    if change == "bytes":
        first.write_bytes(b"corrupt parquet")
    elif change == "missing":
        first.unlink()
    elif change == "extra":
        (root / "failure.json").touch()
    else:
        path = root / "manifest.json"
        record = json.loads(path.read_bytes())
        record["protocol"] = "wrong"
        path.write_text(json.dumps(record))
        receipt = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="checksum|unregistered"):
        evaluate(root, PLAN, receipt, study=False)


@pytest.mark.parametrize(
    "change",
    [
        "label_in_forecasts",
        "missing_key",
        "reorder",
        "last_train",
        "bad_raw",
        "freq",
        "raw_nan",
        "maturity",
        "endpoint",
        "label",
        "overlap",
        "reason",
        "cal_end",
        "cal_signal",
        "mixed_status",
        "mixed_slope",
        "negative_slope",
        "wrong_transform",
        "identity",
        "fallback_params",
        "fallback_type",
    ],
)
def test_reject_invalid_evidence_even_after_rehash(tmp_path, rehearsal, change):
    source, _ = rehearsal
    root = shutil.copytree(source, tmp_path / "altered")
    key = "42/weak/2" if change in {"identity", "fallback_params", "fallback_type"} else "42/weak/1"
    kind = "evaluation_forecasts"
    if change in {"label_in_forecasts", "last_train", "freq", "endpoint", "bad_raw"}:
        kind = "calibration_forecasts"
    elif change in {"maturity", "overlap"}:
        kind = "calibration_outcomes"
    elif change in {"reason", "label"}:
        kind = "evaluation_outcomes"
    path = root / key / f"{kind}.parquet"
    frame = pd.read_parquet(path)
    if change == "missing_key":
        frame = frame.iloc[1:]
    elif change == "reorder":
        frame = frame.iloc[::-1]
    elif change == "label_in_forecasts":
        frame["target"] = 0
    elif change == "maturity":
        frame["mature_at"] = frame.mature_at.dt.as_unit("ns")
        frame.at[0, "mature_at"] += pd.Timedelta(nanoseconds=1)
    elif change == "label":
        frame.at[0, "target"] = 1 - frame.at[0, "target"]
    elif change == "overlap":
        frame.at[2399, "target"] = 0
    elif change == "fallback_type":
        frame["mapping"] = "CONSTANT"
    elif change == "negative_slope":
        frame["slope"] = -1.0
    elif change == "fallback_params":
        frame["intercept"] = 0.0
    else:
        changes = {
            "last_train": ("training_cutoff", 1300),
            "bad_raw": ("raw", 1.2),
            "freq": ("frequency", 0.0),
            "raw_nan": ("raw", np.nan),
            "reason": ("reason", "MISSING_ENDPOINT"),
            "endpoint": ("label_end", 0),
            "cal_end": ("calibration_cutoff", 1500),
            "cal_signal": ("last_calibration_signal", 1495),
            "mixed_status": ("mapping", "SINGLE_CLASS"),
            "mixed_slope": ("slope", 999.0),
            "wrong_transform": ("policy", 0.0),
            "identity": ("policy", 0.0),
        }
        field, value = changes[change]
        frame.at[2399 if change == "identity" else 0, field] = value
    frame.to_parquet(path, index=False)
    manifest = root / "manifest.json"
    data = json.loads(manifest.read_bytes())
    data["files"][key][kind] = sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        evaluate(root, PLAN, sha256(manifest.read_bytes()).hexdigest(), study=False)


def test_incomplete_paths_and_unavailable_diagnostics(sample):
    seed, case, frame, maps = sample
    for bad in [frame.iloc[1:], frame.iloc[::-1], frame.assign(target=2), frame.assign(raw=np.nan)]:
        with pytest.raises(ValueError):
            score_path(seed, case, bad, maps)
    scores = score_path(seed, case, frame.assign(target=0), maps)
    assert scores["diagnostics"]["policy"]["line"] == {"status": "SINGLE_CLASS"}
    _expect_incomplete([scores])


def _expect_incomplete(paths):
    with pytest.raises(ValueError, match="Incomplete"):
        primary(paths)


def test_primary_resamples_entire_weak_paths(sample):
    record = score_path(*sample)
    paths = [
        dict(
            record,
            seed=s,
            case=case.name,
            log_loss={
                **record["log_loss"],
                "policy_minus_raw": i / 1000 if case.name == "weak" else 0.9,
            },
        )
        for i, s in enumerate(STUDY_SEEDS)
        for case in CASES
    ]
    result = primary(paths)
    draws = np.random.default_rng(162700).choice(np.arange(20) / 1000, (5000, 20), replace=True)
    lo, hi = np.percentile(draws.mean(axis=1), [2.5, 97.5])
    np.testing.assert_allclose(
        [result["mean"], result["low"], result["high"]], [0.0095, lo, hi], atol=1e-15, rtol=0
    )
    for bad in [
        paths[::-1],
        paths[:-1],
        [dict(paths[0], dates=974), *paths[1:]],
        [dict(paths[0], brier={"raw": np.nan}), *paths[1:]],
    ]:
        _expect_incomplete(bad)


@pytest.mark.parametrize(
    ("mean", "lo", "hi", "verdict", "prefer"),
    [
        (-0.001, -0.002, -0.00001, "LOWER_LOSS", "POLICY"),
        (-0.0001, -0.0002, -0.00001, "LOWER_LOSS", "RAW"),
        (-0.00009, -0.0002, -0.00001, "LOWER_LOSS", "RAW"),
        (-0.001, -0.002, 0, "INCONCLUSIVE", "RAW"),
        (0.001, 0, 0.002, "INCONCLUSIVE", "RAW"),
        (0.001, 0.0001, 0.002, "HIGHER_LOSS", "RAW"),
    ],
)
def test_thresholds(mean, lo, hi, verdict, prefer):
    result = decision(mean, lo, hi)
    assert result["preference"] == prefer and result["result"] == verdict


@pytest.mark.parametrize("values", [(0, 2, 1), (np.nan, -1, 1)])
def test_invalid_inference(values):
    with pytest.raises(ValueError, match="primary"):
        decision(*values)


def test_published_records_reproduce_tables_without_retraining():
    docs = ROOT / "docs"
    demo = runpy.run_path(str(ROOT / "examples" / "run_recalibration.py"))
    record = json.loads((docs / "recalibration-by-seed.json").read_bytes())
    assert record["protocol"] == archive.PLAN_ID
    assert record["registration"] == archive.REGISTRATION
    assert len(record["receipt"]) == 64
    assert len(record["paths"]) == 60
    for path in record["paths"]:
        assert [m["fold"] for m in path["mappings"]] == [1, 2, 3, 4, 5]
        for method in ("raw", "policy"):
            assert sum(b["n"] for b in path["diagnostics"][method]["bins"]) == 11700
        for metric in ("log_loss", "brier"):
            scores = path[metric]
            for a, b in PAIRS:
                assert scores[f"{a}_minus_{b}"] == pytest.approx(scores[a] - scores[b], abs=1e-12)
    assert (docs / "recalibration-results.md").read_text(encoding="utf-8") == demo["render"](record)
    record["primary"]["mean"] += 0.00001
    with pytest.raises(ValueError, match="Primary result"):
        demo["render"](record)


@pytest.mark.parametrize(
    "argv",
    [
        ["--report"],
        ["--study", "--report"],
        ["--study", "--tables"],
        ["--receipt", "abc", "--rehearse"],
    ],
)
def test_incompatible_modes_stop_before_any_run(monkeypatch, argv):
    demo = runpy.run_path(str(ROOT / "examples" / "run_recalibration.py"))

    def refuse(*a, **kwargs):
        pytest.fail("Invalid command reached the archive writer")

    monkeypatch.setitem(demo["main"].__globals__, "create", refuse)
    monkeypatch.setattr("sys.argv", ["run_recalibration.py", *argv])
    with pytest.raises(SystemExit) as error:
        demo["main"]()
    assert error.value.code == 2
