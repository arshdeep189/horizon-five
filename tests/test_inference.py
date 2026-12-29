"""Development-only fitting, trusted model reload, parity and label-free inference."""

import json
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from horizon_five import persistence
from horizon_five.data.storage import StorageError
from horizon_five.evidence import LOCK_HASH
from horizon_five.features import FEATURES
from horizon_five.inference import SCHEDULE, _probabilities, _score_day, predict_day, replay
from horizon_five.persistence import fit_development, load_bundle
from horizon_five.pilot import DAYS, PLANS, development_pilot, receipt
from horizon_five.walk_forward import stack_features

ROOT = Path(__file__).resolve().parents[1]
DAY = SCHEDULE[0][1]


@pytest.fixture(scope="module")
def fits():
    return fit_development(ROOT / "docs", source_commit="a" * 40)


@pytest.fixture(scope="module")
def model(fits):
    return fits[0][0]


@pytest.fixture(scope="module")
def panel():
    return development_pilot()


@pytest.fixture
def history(panel):
    return panel.history(DAY)


def test_fitted_state_and_temporal_limits(fits, tmp_path):
    for (bundle, pipe), n in zip(fits, [50, 80, 110, 140], strict=True):
        key = bundle.save(tmp_path)
        raw = (tmp_path / f"{key}.json").read_bytes()
        assert key == sha256(raw).hexdigest() == bundle.model_version == bundle.save(tmp_path)
        assert load_bundle(tmp_path, key) == bundle
        meta = json.loads(raw)
        assert meta["source_commit"] == "a" * 40 and meta["lock_sha256_lf"] == LOCK_HASH
        assert meta["fit_rows"] == pipe["scale"].n_samples_seen_ == n
        assert meta["calibration"] is None and meta["calibration_policy"] == "raw"
        assert meta["features"] == list(FEATURES)
        assert meta["classes"] == [0, 1]
        assert meta["latest_label_available_at"] == receipt(bundle.training_cutoff).isoformat()
        assert bundle.training_cutoff < PLANS[bundle.fold_id - 1].calibration
        assert (
            DAYS[DAYS.get_loc(pd.Timestamp(meta["last_fit_signal"])) + 5].date()
            == bundle.training_cutoff
        )
        assert meta["training_snapshot_id"] == bundle.training_snapshot_id
        np.testing.assert_array_equal(bundle.mean, pipe["scale"].mean_)
        np.testing.assert_array_equal(bundle.scale, pipe["scale"].scale_)
        np.testing.assert_array_equal(bundle.coefficients, pipe["model"].coef_[0])


def test_reloaded_and_reference_all_days(fits, tmp_path, monkeypatch):
    loaded = tuple(load_bundle(tmp_path, m.save(tmp_path)) for m, _ in fits)
    refs = tuple(p for _, p in fits)
    with pytest.raises(ValueError, match="ordered model"):
        replay(loaded[::-1])
    with pytest.raises(ValueError, match="reference"):
        replay(loaded, refs[:2])

    def forbidden(*args, **kwargs):
        pytest.fail("Scoring attempted to fit or obtain future labels")

    monkeypatch.setattr(persistence, "fit_baselines", forbidden)
    monkeypatch.setattr(persistence, "build_targets", forbidden)
    records, error = replay(loaded, refs)
    assert len(records) == 120 and error <= 1e-12
    assert {r.reason for r in records} == {"READY"}
    assert records[0].probability_up == pytest.approx(0.8349612089872666, abs=1e-7)
    assert records[-1].probability_up == pytest.approx(0.7504964399159552, abs=1e-7)
    assert len({r.snapshot_id for r in records}) == 120
    assert all(r.model_version == loaded[r.fold_id - 1].model_version for r in records)


def test_model_corruption_rejected(model, tmp_path, monkeypatch):
    key = model.save(tmp_path)
    target = tmp_path / f"{key}.json"
    target.write_bytes(b"edited")
    with pytest.raises(StorageError, match="checksum"):
        load_bundle(tmp_path, key)
    with pytest.raises(StorageError):
        model.save(tmp_path)
    assert target.read_bytes() == b"edited"
    with pytest.raises(ValueError, match="identifier"):
        load_bundle(tmp_path, "../model")
    monkeypatch.setattr(Path, "is_junction", lambda _: True)
    with pytest.raises(ValueError, match="directory"):
        model.save(tmp_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_commit", "invalid"),
        ("fold_id", True),
        ("fold_id", 5),
        ("scale", [0.0] * 11),
        ("mean", [0.0] * 10),
        ("coefficients", [float("nan")] * 11),
        ("intercept", True),
        ("training_snapshot_id", "x"),
        ("mean", None),
    ],
)
def test_invalid_bundle_even_when_rehashed(model, field, value, tmp_path):
    raw = json.loads(model.serialize())
    raw[field] = value
    blob = json.dumps(raw).encode()
    key = sha256(blob).hexdigest()
    (tmp_path / f"{key}.json").write_bytes(blob)
    with pytest.raises(ValueError, match="Malformed"):
        load_bundle(tmp_path, key)


@pytest.mark.parametrize(
    "field,value",
    [
        ("features", list(reversed(FEATURES))),
        ("calibration", "sigmoid"),
        ("versions", {}),
        ("scope", "prospective"),
        ("is_synthetic", False),
        ("horizon_sessions", 1),
        ("threshold", 0.6),
        ("label_end", "fake"),
        ("training_cutoff", "2024-01-01"),
    ],
)
def test_runtime_and_manifest_drift(model, field, value, tmp_path):
    raw = json.loads(model.serialize())
    raw[field] = value
    blob = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    key = sha256(blob).hexdigest()
    (tmp_path / f"{key}.json").write_bytes(blob)
    with pytest.raises(ValueError, match="Incompatible"):
        load_bundle(tmp_path, key)


def test_reject_incomplete_or_single_class(monkeypatch, panel):
    days = persistence.fitting_days(1)
    x = stack_features(panel.history(d.date()).features() for d in days)
    with pytest.raises(ValueError, match="incomplete"):
        persistence._fit_fold(panel, x.iloc[1:], 1, None)
    with monkeypatch.context() as patch:
        patch.setattr(persistence, "training_mask", lambda f, **kw: f.target.isna() & False)
        with pytest.raises(ValueError, match="maturity"):
            persistence._fit_fold(panel, x, 1, None)
    empty = SimpleNamespace(pipeline=None, logistic_status="SINGLE_CLASS")
    monkeypatch.setattr(persistence, "fit_baselines", lambda x: empty)
    with pytest.raises(ValueError, match="SINGLE_CLASS"):
        persistence._fit_fold(panel, x, 1, None)


def test_future_perturbation_and_snapshot_keys(model, panel, history):
    before = predict_day(model, history)
    future = replace(panel, bars=panel.bars.copy(), benchmark=panel.benchmark.copy())
    future.bars.loc[future.bars.index.get_level_values("date") > pd.Timestamp(DAY), "close"] *= 100
    future.benchmark.loc[future.benchmark.index > pd.Timestamp(DAY)] *= 100
    assert predict_day(model, future.history(DAY)) == before
    altered = history.bars.copy()
    altered.loc[(pd.Timestamp(DAY), "ALPHA"), "volume"] *= 2
    after = predict_day(model, replace(history, bars=altered))
    assert after[0].snapshot_id != before[0].snapshot_id
    assert after[1] == before[1]


def test_bad_mode_and_out_of_window(model, history):
    with pytest.raises(ValueError, match="window"):
        predict_day(model, replace(history, day=PLANS[0].stop))
    with pytest.raises(ValueError, match="security"):
        predict_day(model, replace(history, identities={**history.identities, "OTHER": None}))
    history.bars.attrs["is_synthetic"] = False
    with pytest.raises(ValueError, match="synthetic"):
        predict_day(model, history)


def test_common_failures_preserve_both_abstentions(model, panel, history):
    wrong = history.bars.copy()
    wrong.attrs["price_basis"] = "unknown"
    for invalid, expected in [
        (replace(history, bars=wrong), "UNKNOWN_BASIS"),
        (replace(history, bars=history.bars.iloc[::-1]), "PANEL_ORDER"),
        (replace(history, bars=history.bars.drop(columns="volume")), "PANEL_SCHEMA"),
        (replace(history, bars=panel.bars), "FUTURE_DATA"),
        (replace(history, benchmark=panel.benchmark), "FUTURE_DATA"),
        (replace(history, identities=panel.identities), "FUTURE_DATA"),
        (replace(history, benchmark=history.benchmark.iloc[:-1]), "MARKET_UNAVAILABLE"),
        (replace(history, benchmark=history.benchmark.iloc[-20:]), "MARKET_UNAVAILABLE"),
        (
            replace(history, benchmark_at=history.benchmark_at - timedelta(days=1)),
            "RECEIPT_MISMATCH",
        ),
        (
            replace(history, available_at=history.available_at + timedelta(days=1)),
            "RECEIPT_MISMATCH",
        ),
    ]:
        responses = predict_day(model, invalid)
        assert [r.reason for r in responses] == [expected] * 2
        assert all(r.probability_up is r.snapshot_id is None for r in responses)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("missing", "PANEL_MISSING"),
        ("duplicate", "PANEL_DUPLICATE"),
        ("price", "PANEL_PRICE"),
        ("bad_id", "IDENTITY_MISMATCH"),
        ("unknown", "MISSING_EVIDENCE"),
        ("book", "UNEXPECTED_ACTION_BOOK"),
        ("illiquid", "LOW_LIQUIDITY"),
    ],
)
def test_local_failure_does_not_change_peer(model, history, fault, reason):
    normal = predict_day(model, history)
    if fault == "missing":
        history = replace(history, bars=history.bars.iloc[1:])
    elif fault == "duplicate":
        history = replace(history, bars=pd.concat([history.bars.iloc[:1], history.bars]))
    elif fault == "price":
        history.bars.iloc[0, 0] = -1
    elif fault == "bad_id":
        history.identities["ALPHA"].iloc[:] = "different"
    elif fault == "unknown":
        history.books.pop("ALPHA")
    elif fault == "book":
        history.books["ALPHA"] = replace(history.books["ALPHA"], reference="wrong")
    else:
        history.bars.loc[history.bars.index.get_level_values("symbol") == "ALPHA", "volume"] = 1
    rejected, other = predict_day(model, history)
    assert rejected.reason == reason and rejected.probability_up is None
    assert other == normal[1]


def test_numerical_guards_and_parity_mismatch(model, history, fits):
    x = history.features().values
    with pytest.raises(ValueError, match="features"):
        _probabilities(model, x.iloc[:, ::-1], DAY)
    with pytest.raises(ValueError, match="cutoff"):
        _probabilities(model, x, SCHEDULE[1][1])
    unsafe = x.copy()
    unsafe.iloc[0, 0] = np.finfo(float).max
    with pytest.raises(ValueError, match="Unsafe"):
        _probabilities(model, unsafe, DAY)
    with pytest.raises(ValueError, match="disagree"):
        _score_day(replace(model, intercept=model.intercept + 1), history, fits[0][1])
    scores = _probabilities(replace(model, intercept=-10000.0), x, DAY)
    assert scores.tolist() == [0.0, 0.0]


def test_exact_score_for_either_stock_across_memory_layouts(model, history):
    x = history.features().values
    expected = _probabilities(model, x, DAY)
    for order in ("C", "F"):
        layout = pd.DataFrame(np.array(x, order=order), index=x.index, columns=x.columns)
        layout.attrs = x.attrs.copy()
        np.testing.assert_array_equal(_probabilities(model, layout, DAY), expected)
        for i in range(len(layout)):
            assert _probabilities(model, layout.iloc[[i]], DAY)[0] == expected[i]


def test_overflow_in_finite_sum_is_rejected(model, history):
    x = history.features().values
    x.iloc[:, :] = 1e308
    params = replace(model, mean=(0.0,) * 11, scale=(1.0,) * 11, coefficients=(1.0,) * 11)
    with pytest.raises(ValueError, match="Unsafe logistic score"):
        _probabilities(params, x, DAY)
