"""Exercise the complete engineering path, persistence failures and statistical unit."""

import json
import runpy
import shutil
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss

from horizon_five.data.market import generate_market
from horizon_five.expansion import archive, ledger, trial
from horizon_five.expansion.clock import UNIVERSE, Block, Clock, grid
from horizon_five.expansion.matrix import build_matrix
from horizon_five.expansion.paired_scores import (
    _classification,
    evaluate,
    paired_interval,
    score_case,
)
from horizon_five.expansion.panel import prepare_panel
from horizon_five.expansion.protocol import MODELS, SCENARIOS, SEEDS
from horizon_five.expansion.scenarios import count_feature, paired_markets

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "paired-protocol.json"
TRAIN = Block(1, "fit", 59, 90)
EVAL = Block(1, "evaluation", 100, 110)
DEMO = runpy.run_path(str(ROOT / "examples" / "run_paired.py"))


@pytest.fixture(scope="module")
def inputs():
    c = Clock(112)
    p = prepare_panel(c, generate_market(c.size, seed=42, universe=UNIVERSE))
    return p, build_matrix(p).values, count_feature(p)


@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    root = tmp_path_factory.mktemp("paired") / "paired-v1"
    recorded = []
    original = trial.fit_models

    def record(*args):
        fit = original(*args)
        recorded.append(fit.training_id)
        return fit

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trial, "fit_models", record)
        code = archive.create_archive(root, PLAN, study=False)
    assert len(recorded) == len(set(recorded)) == 15
    result = archive.open_archive(root, PLAN, study=False, receipt=code)
    assert result["complete"] and result["records"][0]["seed"] == 42
    return root, code, result["records"][0]["files"]


@pytest.fixture(scope="module")
def scores(rehearsal):
    root, code, _ = rehearsal
    return evaluate(root, PLAN, study=False, receipt=code)


def test_rehearsal_grid_and_external_loss_check(rehearsal, scores):
    root, _, hashes = rehearsal
    assert len(hashes) == 34
    assert scores.paired.status.to_dict() == {42: "OK"}
    assert scores.interval is None and len(scores.methods) == 25
    assert scores.methods.rows.sum() == 198900
    assert scores.methods.dates.sum() == 16575
    for name in ("null", "weak", "strong", "reversal", "disappearance"):
        assert set(scores.methods.loc[scores.methods.case == name, "model"]) == set(MODELS)
    # Full set of predictions for each switch differs only after the first signal.
    raw = archive.read_seed(root, 42, hashes)
    for name in ("disappearance", "reversal"):
        pd.testing.assert_series_equal(
            raw[name].count_logistic, raw["strong"].iloc[:2400].count_logistic, check_exact=True
        )
        assert raw[name].training_id.unique().tolist() == [raw["strong"].training_id.iloc[0]]
        assert not raw[name].logistic.equals(raw["strong"].iloc[:2400].logistic)
    rows = raw["strong"].dropna()
    for model in MODELS:
        reference = log_loss(rows.target.to_numpy(dtype=int), rows[model])
        m = scores.methods.query("model == @model and case == 'strong'").iloc[0]
        assert m.loss == pytest.approx(reference, abs=1e-12)
    assert scores.paired.change.iloc[0] == scores.paired.strong.iloc[0] - scores.paired.null.iloc[0]


def test_all_slices_reconcile_and_theory_is_separate(scores):
    assert len(scores.slices) == 248
    for (case, model, _), sub in scores.slices.groupby(["case", "model", "slice"]):
        m = scores.methods.loc[
            (scores.methods.case == case) & (scores.methods.model == model)
        ].iloc[0]
        assert sub.n.sum() == m.rows
        assert sub.contribution.sum() == pytest.approx(m.minus_frequency, abs=1e-12)
    theory = scores.slices.dropna(subset=["theory"])
    assert len(theory) == 18 and theory.model.eq("count_logistic").all()
    assert theory.loc[theory.case == "null", "theory"].eq(0.5).all()


def test_train_only_and_feature_separation(inputs):
    panel, x, c = inputs
    fitted = trial.fit_models(panel, TRAIN, x, c)
    assert fitted.last_signal == 84 and fitted.last_endpoint == 89 and fitted.n == 312
    assert fitted.primary["scale"].n_features_in_ == 11
    assert fitted.diagnostic["scale"].n_features_in_ == 1
    y = ledger.learning_rows(panel, TRAIN).target.dropna()
    assert fitted.frequency == (y.sum() + 1) / (len(y) + 2)
    for flag in (True, False):
        subset = y.loc[x.loc[y.index, "log_return_5"].gt(0) == flag]
        assert fitted.momentum[flag] == (subset.sum() + 1) / (len(subset) + 2)
    later = x.copy()
    later.loc[85:] = 1e6
    other = c.copy()
    other.loc[85:] = 0
    changed = trial.fit_models(panel, TRAIN, later, other)
    assert changed.training_id == fitted.training_id
    pd.testing.assert_frame_equal(fitted.predict(x, c), changed.predict(x, c), check_exact=True)


def test_fallback_for_missing_group():
    # Flat histories give no positive momentum. Later endpoints still give both classes.
    clock = Clock(112)
    market = generate_market(clock.size, seed=42, universe=UNIVERSE)
    prices = ["open", "high", "low", "close"]
    market.bars.loc[:, prices] = 100.0
    market.bars.loc[clock.dates[85] :, prices] = 101.0
    panel = prepare_panel(clock, market)
    x = build_matrix(panel).values
    assert x.loc[:84, "log_return_5"].eq(0).all()
    fit = trial.fit_models(panel, TRAIN, x, count_feature(panel))
    assert fit.momentum[True] == fit.frequency


def test_invalid_design_or_training_is_rejected(inputs):
    panel, x, c = inputs
    with pytest.raises(ValueError, match="schema"):
        trial.fit_models(panel, TRAIN, x.join(c), c)
    flags = panel.eligibility.copy()
    flags.iloc[0] = "IDENTITY_CHANGE"
    with pytest.raises(ValueError, match="Incomplete training"):
        trial.fit_models(replace(panel, eligibility=flags), TRAIN, x, c)
    with pytest.raises(ValueError, match="Unregistered"):
        paired_markets(12345)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.01, 1.01])
def test_any_model_failure_stops_issuance(inputs, bad):
    panel, x, c = inputs
    p = trial.fit_models(panel, TRAIN, x, c).predict(x, c)
    p.iloc[0, 4] = bad
    with pytest.raises(ValueError, match="invalid forecast"):
        trial.validate_probabilities(p)


def test_all_probabilities_must_be_saved_before_grading(inputs, monkeypatch):
    panel, x, c = inputs
    fit = trial.fit_models(panel, TRAIN, x, c)
    keys = grid(100, 110)
    p = fit.predict(x.loc[keys], c.loc[keys])

    def fail(name, data):
        from io import BytesIO

        before = pd.read_parquet(BytesIO(data))
        assert name.endswith("forecasts.parquet") and set(MODELS) <= set(before)
        assert not {"target", "mature_at", "reason", "outcome_status", "theory"} & set(before)
        raise OSError("simulated disk failure")

    monkeypatch.setattr(ledger, "_grade", lambda *args: pytest.fail("premature grading"))
    with pytest.raises(OSError, match="disk failure"):
        trial.record_fold(panel, "null", EVAL, fit, p, c.loc[keys], fail)
    with pytest.raises(ValueError, match="crosses"):
        trial.record_fold(
            panel, "null", EVAL, replace(fit, last_endpoint=100), p, c.loc[keys], fail
        )


def test_nonstandard_endpoint_gap_is_not_an_exclusion(inputs):
    panel, x, c = inputs
    fit = trial.fit_models(panel, TRAIN, x, c)
    keys = grid(100, 110)
    p = fit.predict(x.loc[keys], c.loc[keys])
    receipts = panel.receipts.copy()
    receipts.loc[107] = pd.NaT
    with pytest.raises(ValueError, match="Incomplete evaluation"):
        trial.record_fold(
            replace(panel, receipts=receipts), "null", EVAL, fit, p, c.loc[keys], lambda *args: None
        )


def test_bad_manifest_or_mode_and_no_overwrite(rehearsal):
    root, code, hashes = rehearsal
    assert sha256((root / "manifest.json").read_bytes()).hexdigest() == code
    with pytest.raises(FileExistsError):
        archive.create_archive(root, PLAN, study=False)
    with pytest.raises(ValueError, match="receipt"):
        archive.open_archive(root, PLAN, study=False, receipt="bad")
    with pytest.raises(ValueError, match="manifest"):
        archive.open_archive(root, PLAN, study=True)
    with pytest.raises(ValueError, match="Incomplete paired"):
        archive.read_seed(root, 42, dict(list(hashes.items())[1:]))


def test_invalid_fold_keys_times_and_targets(rehearsal):
    root, _, _ = rehearsal
    pred, out = [
        pd.read_parquet(root / trial.file_key(42, "null", 1, k)).set_index(archive.KEYS)
        for k in ("forecasts", "outcomes")
    ]
    train, block = trial.PAIRS[0]
    for invalid in (
        pred.iloc[::-1],
        pred.assign(training_cutoff=1300),
        pred.assign(fit_rows=10),
        pred.assign(label_end=pred.label_end + 1),
        pred.assign(half=0.6),
    ):
        with pytest.raises(ValueError, match="Invalid forecast"):
            archive.validate_fold(invalid, out, train, block)
    for invalid in (out.assign(target=1), out.assign(mature_at=pd.NaT), out.assign(reason="USED")):
        with pytest.raises(ValueError, match="maturity"):
            archive.validate_fold(pred, invalid, train, block)


def test_tampered_grid_suppresses_results(rehearsal, tmp_path):
    root, code, hashes = rehearsal
    copy = tmp_path / "replay"
    shutil.copytree(root, copy)
    key = trial.file_key(42, "null", 1, "forecasts")
    bad = pd.read_parquet(copy / key).assign(seed=99)
    bad.to_parquet(copy / key, index=False)
    result = evaluate(copy, PLAN, study=False, receipt=code)
    assert result.paired.status.iloc[0] == "INVALID" and result.interval is None
    assert "Checksum" in result.paired.error.iloc[0]
    unhashed = {**hashes, key: sha256((copy / key).read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match="identity"):
        archive.read_seed(copy, 42, unhashed)


def test_failed_study_retains_every_seed_without_simulations(tmp_path, monkeypatch):
    def fake_failure(seed, write):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(archive, "simulate", fake_failure)
    root = tmp_path / "broken"
    code = archive.create_archive(root, PLAN, study=True)
    data = evaluate(root, PLAN, study=True, receipt=code)
    assert tuple(data.paired.index) == SEEDS and data.paired.status.eq("FAILED").all()
    assert data.methods.empty and data.interval is None
    with pytest.raises(SystemExit, match="INCOMPLETE"):
        DEMO["display"](data, study=True)
    assert "withheld" in DEMO["render"](data, code, {})


def test_readback_error_is_fatal(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "read_bytes", lambda _: b"different")
    with pytest.raises(OSError, match="Saved bytes"):
        archive._exclusive(tmp_path / "item", b"expected")


def test_bootstrap_uses_paired_seeds_and_rejects_subsets():
    records = pd.DataFrame(
        {"null": np.arange(20.0), "strong": np.arange(20.0) - 0.25, "status": "OK"}, index=SEEDS
    )
    assert paired_interval(records) == (-0.25, -0.25)
    records["strong"] = np.arange(20.0) * 1.01
    expected = np.random.default_rng(160700).choice(np.arange(20) * 0.01, (5000, 20)).mean(axis=1)
    np.testing.assert_allclose(paired_interval(records), np.percentile(expected, [2.5, 97.5]))
    for bad in (
        records.iloc[:-1],
        records.iloc[::-1],
        records.assign(status="FAILED"),
        records.assign(strong=np.nan),
    ):
        with pytest.raises(ValueError):
            paired_interval(bad)
    assert DEMO["decision"]((-0.5, 0)) == "INCONCLUSIVE"
    assert DEMO["decision"]((-0.5, -0.1)) == "IMPROVED_RELATIVE_LOSS"
    assert DEMO["decision"]((0.1, 0.5)) == "WORSE_RELATIVE_LOSS"


def test_equal_date_weights_and_half_threshold(rehearsal):
    root, _, hashes = rehearsal
    example = archive.read_seed(root, 42, hashes)["strong"]
    with pytest.raises(ValueError, match="Unbalanced"):
        score_case(42, SCENARIOS[2], example.iloc[1:])
    r = _classification(np.array([True, False]), np.array([0.5, 0.5]))
    assert r["tp"] == r["fp"] == 1
    one = _classification(np.array([False, False]), np.array([0.1, 0.3]))
    assert one["roc_auc"] is None and one["precision"] is None
    assert one["balanced_accuracy"] is None


def test_published_seed_rows_and_interval_match_registration():
    text = (ROOT / "docs" / "paired-results.md").read_text(encoding="utf-8")
    records = [row.split("|") for row in text.splitlines() if row.startswith("| 1600")]
    assert tuple(int(row[1]) for row in records) == SEEDS
    changes = np.array([float(row[7]) - float(row[4]) for row in records])
    # The human-readable table is rounded to six decimals.
    np.testing.assert_allclose(changes, [float(row[8]) for row in records], rtol=0, atol=1.1e-6)
    assert np.isclose(changes.mean(), -0.003612, atol=1e-6, rtol=0)
    assert json.loads(PLAN.read_text(encoding="utf-8"))["seeds"] == list(SEEDS)


def test_duplicated_saved_key_fails_even_if_checksummed(rehearsal, tmp_path):
    root, _, hashes = rehearsal
    key = trial.file_key(42, "null", 1, "forecasts")
    frame = pd.read_parquet(root / key)
    frame.iloc[1] = frame.iloc[0]
    (tmp_path / "42").mkdir()
    data = frame.to_parquet(index=False)
    (tmp_path / key).write_bytes(data)
    with pytest.raises(ValueError, match="identity"):
        archive.read_seed(tmp_path, 42, {**hashes, key: sha256(data).hexdigest()})


def test_paired_report_table_writer(scores, tmp_path):
    # Exercise export with a fabricated interval. No study path is generated.
    fake = replace(scores, interval=(-0.11, -0.02))
    DEMO["write_tables"](tmp_path, fake, "fixture", {"python": "fixture"})
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "[-0.110000, -0.020000]" in report and "Strong fold 1" in report
    assert len(pd.read_csv(tmp_path / "slices.csv")) == 248
    with pytest.raises(FileExistsError):
        DEMO["write_tables"](tmp_path, fake, "fixture", {})


def test_reference_check_recomputes_inputs_labels_and_forecasts(rehearsal):
    tools = runpy.run_path(str(ROOT / "examples" / "audit_reference.py"))
    root, receipt, _ = rehearsal
    market = paired_markets(42)["weak"]
    x = build_matrix(prepare_panel(archive.CLOCK, market)).values
    raw = tools["checked"](root / "manifest.json", receipt)
    with pytest.raises(ValueError, match="Receipt mismatch"):
        tools["checked"](root / "manifest.json", "bad")
    pred, obs, column = tools["tables"](root, json.loads(raw), 42, "weak", 1)
    assert column == "logistic"
    verify = tools["verify_block"]
    assert verify(market, x, 1, pred, obs, "logistic") <= 1e-10
    bad = obs.copy()
    bad.at[obs.index[0], "target"] = 1 - obs.target.iloc[0]
    with pytest.raises(ValueError, match="fifth closes"):
        verify(market, x, 1, pred, bad, "logistic")
    for defect, message in (
        (pred.iloc[::-1], "keys"),
        (pred.assign(frequency=0.0), "Frequency"),
        (pred.assign(high_volume_count_5=0), "volume counts"),
        (pred.assign(logistic=0.5), "logistic reference"),
    ):
        with pytest.raises(ValueError, match=message):
            verify(market, x, 1, defect, obs, "logistic")
