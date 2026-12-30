"""Selection tests use only the synthetic engineering seed. No outer performance scores."""

import json
import shutil
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

from horizon_five.data.controls import generate_control_market
from horizon_five.expansion import ledger, selection, selection_plan
from horizon_five.expansion.clock import FIRST, SYMBOLS, UNIVERSE, Block, Clock, grid
from horizon_five.expansion.matrix import build_matrix
from horizon_five.expansion.panel import prepare_panel
from horizon_five.expansion.protocol import CLOCK, SEEDS
from horizon_five.expansion.selection import choose, forecast_menu, nominate
from horizon_five.expansion.selection_plan import (
    DEVELOPMENT_SEEDS,
    MENU,
    NAMES,
    SELECTION_ID,
    VOLUME,
    inner_windows,
    outer_training,
    verify_selection,
)
from horizon_five.features import FEATURES
from horizon_five.trees import Recipe

PLAN = Path(__file__).resolve().parents[1] / "docs" / "selection-protocol.json"
TRAIN = Block(1, "fit", FIRST, 900)
VALID = inner_windows(1)[0]


def market(n):
    return generate_control_market(n, seed=42, effect=0.0015, universe=UNIVERSE)


@pytest.fixture(scope="module")
def panel():
    return prepare_panel(Clock(1300), market(1300))


@pytest.fixture(scope="module")
def matrix(panel):
    return build_matrix(panel).values


@pytest.fixture(scope="module")
def rehearsal(panel):
    # Track the actual fitted estimators so we can inspect their scalers independently.
    calls, saved = [], {}
    positive = selection._positive

    def capture(model, future):
        calls.append((model, tuple(future.columns)))
        return positive(model, future)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(selection, "_positive", capture)
        result = choose(panel, 1, save=saved.__setitem__)
    return result, saved, calls


def test_pinned_configuration_and_budget():
    assert verify_selection(PLAN) == SELECTION_ID
    doc = json.loads(PLAN.read_text(encoding="utf-8"))
    assert DEVELOPMENT_SEEDS == tuple(range(161001, 161021))
    assert not set(DEVELOPMENT_SEEDS).intersection((*SEEDS, 42, 161963, 161700))
    assert doc["seeds_in_order"] == list(DEVELOPMENT_SEEDS)
    assert doc["cases"] == {"null": 0.0, "weak": 0.0015, "strong": 0.006}
    assert doc["budget"]["decisions"] == 300
    assert doc["budget"]["inner_fits_per_decision"] == 16
    assert doc["budget"]["outer_fits_per_decision"] == 8
    assert doc["report"]["interval"]["draws"] == 5000
    assert doc["report"]["interval"]["rng"] == 161700
    assert [x["name"] for x in doc["menu_in_tie_order"]] == list(NAMES)
    assert len(set(NAMES)) == 8
    assert [m.recipe.parameters()["C"] for m in MENU[:6]] == [1, 0.0001, 0.001, 1, 1, 1]
    assert [m.recipe.parameters()["max_depth"] for m in MENU[-2:]] == [2, 1]
    assert all(set(m.columns) <= set(FEATURES) for m in MENU)
    assert MENU[3].columns == (VOLUME,)
    assert set(MENU[4].columns) == set(FEATURES) - {VOLUME}
    assert MENU[5].recent == 500


def test_line_endings_and_both_protocols_are_checked(tmp_path):
    for file in (PLAN, PLAN.with_name("paired-protocol.json")):
        (tmp_path / file.name).write_bytes(
            file.read_text(encoding="utf-8").replace("\n", "\r\n").encode()
        )
    copy = tmp_path / PLAN.name
    assert verify_selection(copy) == SELECTION_ID
    copy.write_text(copy.read_text().replace("161001", "161002"))
    with pytest.raises(ValueError, match="pinned"):
        verify_selection(copy)
    shutil.copy(PLAN, copy)
    (tmp_path / "paired-protocol.json").write_text("{}")
    with pytest.raises(ValueError, match="Paired"):
        verify_selection(copy)


def test_package_settings_drift_fails(monkeypatch):
    monkeypatch.setattr(selection_plan, "MENU", MENU[::-1])
    with pytest.raises(ValueError, match="Runtime"):
        verify_selection(PLAN)


@pytest.mark.parametrize("fold", [1, 2, 3, 4, 5])
def test_complete_market_boundaries(fold):
    fit, cal, test = CLOCK.blocks()[(fold - 1) * 3 : fold * 3]
    assert fit == outer_training(fold)
    w1, w2 = inner_windows(fold)
    assert w1.stop == w2.start and w2.stop == fit.stop == cal.start
    assert cal.stop == test.start
    assert (w1.start, w2.start) == (900 + 200 * (fold - 1), 1100 + 200 * (fold - 1))
    assert sum(len(b.scorable) for b in (w1, w2)) == 390
    for block in (w1, w2):
        assert block.scorable[-1] + 5 == block.stop - 1 < cal.start
        assert block.start - 6 + 5 < block.start
        assert MENU[5].start(block.start) == block.start - 500
        assert MENU[0].start(block.start) == 59


@pytest.mark.parametrize("fold", [0, 6, True, 1.0, -1])
def test_invalid_fold_rejected(fold):
    with pytest.raises(ValueError, match="Unknown outer"):
        inner_windows(fold)


def test_near_ties_use_global_minimum_and_registered_order():
    raw = {k: 1.0 for k in reversed(NAMES)}
    assert nominate(raw) == "reference"
    raw[NAMES[0]] = 0.50018
    raw[NAMES[1]] = 0.50009
    raw[NAMES[2]] = 0.50000
    assert nominate(raw) == NAMES[1]
    raw[NAMES[0]] = 0.5001
    assert nominate(raw) == NAMES[0]
    raw[NAMES[0]] = 0.50010001
    assert nominate(raw) == NAMES[1]


@pytest.mark.parametrize("bad", [np.inf, np.nan, -0.01])
def test_failed_candidates_are_not_silently_discarded(bad):
    losses = dict.fromkeys(NAMES, 0.69)
    losses["boost_1"] = bad
    with pytest.raises(ValueError):
        nominate(losses)
    del losses["boost_1"]
    with pytest.raises(ValueError):
        nominate(losses)


def test_first_fold_actual_scores_and_purges(panel, rehearsal):
    result, saved, models = rehearsal
    assert len(models) == 16 and result.cutoff == 1300
    assert tuple(saved) == inner_windows(1)
    assert [v.last_fit_signal for v in result.windows] == [894, 1094]
    assert [v.last_fit_endpoint for v in result.windows] == [899, 1099]
    assert [v.scored_dates for v in result.windows] == [195, 195]
    checks = []
    for info in result.windows:
        b = info.block
        data = saved[b]
        assert data.index.equals(grid(b.start, b.stop))
        assert len(data) == 2400
        assert not {"target", "mature_at", "reason", "outcome_status"}.intersection(data)
        assert (data.label_end >= b.stop).sum() == 60
        p = panel.bars.close.unstack("symbol").iloc[b.start : b.stop]
        signs = (p.shift(-5) > p).iloc[:-5].to_numpy().ravel()
        score = [log_loss(signs, data[name].iloc[:-60], labels=[0, 1]) for name in NAMES]
        np.testing.assert_allclose(score, list(info.losses.values()), rtol=0, atol=1e-12)
        checks.append(score)
        y = ledger.learning_rows(panel, replace(TRAIN, stop=b.start)).target.dropna()
        assert data.frequency.eq((int(y.sum()) + 1) / (len(y) + 2)).all()
    means = np.mean(checks, axis=0)
    np.testing.assert_allclose(means, list(result.losses.values()), rtol=0, atol=1e-12)
    assert result.selected == NAMES[np.flatnonzero(means <= means.min() + 0.0001)[0]]


def test_fresh_training_only_scalers_and_raw_trees(matrix, rehearsal):
    _, _, models = rehearsal
    assert len({id(m) for m, cols in models}) == 16
    for i, (model, cols) in enumerate(models):
        candidate = MENU[i % 8]
        stop = 900 if i < 8 else 1100
        expected = matrix.loc[candidate.start(stop) : stop - 6, list(cols)]
        assert cols == candidate.columns
        if candidate.recipe.family == "logistic":
            assert isinstance(model, Pipeline)
            scale = model["scale"]
            assert scale.n_samples_seen_ == len(expected)
            if candidate.name == "recent_500":
                assert len(expected) == 5940
            np.testing.assert_allclose(scale.mean_, expected.mean(), rtol=0, atol=1e-12)
            np.testing.assert_allclose(scale.var_, expected.var(ddof=0), rtol=0, atol=1e-12)
        else:
            assert not isinstance(model, Pipeline)
            assert model.n_features_in_ == 11


def test_outer_changes_cannot_affect_any_inner_prediction(rehearsal):
    baseline, original, _ = rehearsal
    full = Clock(1700)
    path = market(full.size)
    future = path.bars.index.get_level_values("date") >= full.dates[1300]
    path.bars.loc[future, ["open", "high", "low", "close"]] *= 4
    path.bars.loc[future, "volume"] *= 7
    path.benchmark.iloc[1300:] *= 0.2
    panel = prepare_panel(
        full,
        path,
        holds={(1300, SYMBOLS[0]): "MISSING_EVIDENCE", (1500, SYMBOLS[1]): "IDENTITY_CHANGE"},
    )
    snapshots = {}
    observed = choose(panel, 1, save=snapshots.__setitem__)
    assert observed == baseline
    for b, data in snapshots.items():
        pd.testing.assert_frame_equal(data, original[b], check_exact=True)


def test_missing_or_short_selection_history_stops(panel):
    with pytest.raises(ValueError, match="Insufficient"):
        choose(panel, 2, save=lambda *_: None)
    flags = panel.eligibility.copy()
    flags.iloc[-1] = "MISSING_EVIDENCE"
    with pytest.raises(ValueError, match="Incomplete evidence"):
        choose(replace(panel, eligibility=flags), 1, save=lambda *_: None)


def test_bad_boundaries_and_predictor_injection(panel, matrix):
    for train, future in (
        (replace(TRAIN, stop=901), VALID),
        (TRAIN, replace(VALID, role="calibration")),
        (replace(TRAIN, start=60), VALID),
        (TRAIN, replace(VALID, fold=2)),
        (outer_training(1), CLOCK.blocks()[2]),
    ):
        with pytest.raises(ValueError, match="chronology"):
            forecast_menu(panel, matrix, train, future)
    for bad in (matrix.assign(target=1), matrix.iloc[::-1], matrix.iloc[1:]):
        with pytest.raises(ValueError, match="feature matrix"):
            forecast_menu(panel, bad, TRAIN, VALID)


def test_exact_deadline_counts_as_mature(panel):
    stamps = panel.receipts.dt.as_unit("ns").copy()
    stamps.at[(899, SYMBOLS[0])] = panel.clock.cutoffs[899]
    y = selection._targets(replace(panel, receipts=stamps), TRAIN)
    assert (894, SYMBOLS[0]) in y.index


def test_late_label_rejected(panel, matrix):
    stamps = panel.receipts.dt.as_unit("ns").copy()
    stamps.at[(899, SYMBOLS[0])] = panel.clock.cutoffs[899] + pd.Timedelta(nanoseconds=1)
    with pytest.raises(ValueError, match="training labels"):
        forecast_menu(replace(panel, receipts=stamps), matrix, TRAIN, VALID)


def test_one_class_and_convergence_fail_closed(panel, matrix, monkeypatch):
    y = ledger.learning_rows(panel, TRAIN).target.dropna()
    inputs = matrix.loc[y.index]
    future = matrix.loc[900:1099]
    with pytest.raises(ValueError, match="single class"):
        selection._predict(MENU[0], 900, inputs, y * 0, future)

    class Failing:
        def fit(self, x, y):
            warnings.warn("fixture", ConvergenceWarning, stacklevel=1)

    monkeypatch.setattr(Recipe, "build", lambda self: Failing())
    with pytest.raises(ValueError, match="Failed candidate reference"):
        forecast_menu(panel, matrix, TRAIN, VALID)


def test_no_grading_before_persistence(panel, monkeypatch):
    events = []
    original = ledger._grade

    def guard(panel, block, rows):
        if block.role == "evaluation":
            pytest.fail("attached labels before a successful save")
        return original(panel, block, rows)

    def save(block, data):
        events.append(block)
        assert set(NAMES) <= set(data) and "target" not in data
        raise OSError("storage unavailable")

    monkeypatch.setattr(ledger, "_grade", guard)
    monkeypatch.setattr(selection, "_predict", lambda *args: np.full(len(args[-1]), 0.5))
    with pytest.raises(OSError):
        choose(panel, 1, save=save)
    assert events == [VALID]


def test_unexpected_inner_outage_or_mask_blocks_choice(panel, monkeypatch):
    monkeypatch.setattr(selection, "_predict", lambda *args: np.full(len(args[-1]), 0.5))
    stamps = panel.receipts.copy()
    stamps.at[(1099, SYMBOLS[0])] = pd.NaT
    changed = replace(panel, receipts=stamps)
    with pytest.raises(ValueError, match="Incomplete inner"):
        choose(changed, 1, save=lambda *_: None)
    # Even a broken upstream coverage report must not admit misaligned scores.
    monkeypatch.setattr(selection, "coverage", lambda *args: {"complete": True})
    with pytest.raises(ValueError, match="Unexpected validation"):
        choose(changed, 1, save=lambda *_: None)
