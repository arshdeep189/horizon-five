"""Seed-42 fault injection. No reserved simulation, archive writes or study seeds."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from horizon_five.data.controls import generate_control_market
from horizon_five.expansion import selection, trial
from horizon_five.expansion.clock import FIRST, SYMBOLS, UNIVERSE, Block, Clock, grid
from horizon_five.expansion.matrix import build_matrix, feature_rows, verified_rows
from horizon_five.expansion.panel import prepare_panel
from horizon_five.expansion.scenarios import count_feature
from horizon_five.expansion.selection_plan import inner_windows, outer_training

FIT = Block(1, "fit", FIRST, 900)
VALID = inner_windows(1)[0]


def _market(effect):
    clock = Clock(1700)
    source = generate_control_market(clock.size, seed=42, effect=effect, universe=UNIVERSE)
    panel = prepare_panel(clock, source)
    return panel, build_matrix(panel).values, count_feature(panel)


@pytest.fixture(scope="module")
def weak():
    return _market(0.0015)


@pytest.fixture(scope="module")
def strong():
    return _market(0.006)


def test_same_seed_and_dates_do_not_identify_a_scenario(weak, strong):
    panel, x, count = weak
    wrong = strong[1]
    assert x.attrs == wrong.attrs and x.index.identical(wrong.index)
    assert not x.equals(wrong)
    with pytest.raises(ValueError, match="Feature matrix"):
        trial.fit_models(panel, FIT, wrong, count)
    with pytest.raises(ValueError, match="Feature matrix"):
        selection.forecast_menu(panel, wrong, FIT, VALID)


@pytest.mark.parametrize("outer", [False, True])
@pytest.mark.parametrize("fault", ["fit", "forecast", "tail"])
def test_edited_inputs_fail_before_candidate_fit(weak, monkeypatch, outer, fault):
    panel, x, _ = weak
    train = outer_training(1) if outer else FIT
    block = panel.clock.blocks(folds=1)[2] if outer else VALID
    position = {"fit": train.scorable[-1], "forecast": block.start, "tail": block.stop - 1}[fault]
    bad = x.copy()
    key = (position, SYMBOLS[0])
    bad.at[key, "log_return_1"] += 0.03
    assert bad.attrs == x.attrs

    def refuse(*args):
        pytest.fail("A candidate saw corrupt inputs")

    monkeypatch.setattr(selection, "_predict", refuse)
    with pytest.raises(ValueError, match="Feature matrix"):
        selection.forecast_menu(panel, bad, train, block)


def test_shifted_column_without_new_name_is_rejected(weak):
    panel, x, count = weak
    shifted = x.assign(log_return_1=x.log_return_1.shift(-5 * len(SYMBOLS), fill_value=0.0))
    with pytest.raises(ValueError, match="Feature matrix"):
        trial.fit_models(panel, FIT, shifted, count)


def test_control_counts_must_be_from_the_training_rows(weak):
    panel, x, count = weak
    bad = count.copy()
    bad.iloc[0, 0] = (bad.iloc[0, 0] + 1) % 6
    with pytest.raises(ValueError, match="Volume counts"):
        trial.fit_models(panel, FIT, x, bad)


def test_rows_preserve_symbol_order_and_ignore_unused_values(weak):
    panel, x, _ = weak
    keys = grid(800, 804)[::-1]
    changed = x.copy()
    changed.loc[804:] = np.nan
    result = verified_rows(panel, changed, keys)
    pd.testing.assert_frame_equal(result, x.loc[keys], check_exact=True)
    with pytest.raises(ValueError, match="Feature matrix"):
        verified_rows(panel, x.drop(keys[0]), keys)
    with pytest.raises(ValueError, match="Feature matrix"):
        verified_rows(panel, pd.concat([x, x.iloc[:1]]), keys)


def test_unknown_or_held_rows_cannot_be_rebuilt(weak):
    panel, _, _ = weak
    with pytest.raises(ValueError, match="ineligible"):
        feature_rows(panel, grid(FIRST - 1, FIRST))
    flags = panel.eligibility.copy()
    flags.iloc[0] = "IDENTITY_CHANGE"
    with pytest.raises(ValueError, match="ineligible"):
        feature_rows(replace(panel, eligibility=flags), grid(FIRST, FIRST + 1))


def test_forecast_from_the_wrong_market_stops_before_writing(weak, strong):
    panel, x, count = weak
    fit = trial.fit_models(panel, FIT, x, count)
    keys = grid(VALID.start, VALID.stop)
    wrong = fit.predict(strong[1].loc[keys], count.loc[keys])
    with pytest.raises(ValueError, match="Forecasts disagree"):
        trial.record_fold(
            panel, "weak", VALID, fit, wrong, count.loc[keys], lambda *_: pytest.fail("Saved")
        )


def test_wrong_binary_label_stops_before_saving_outcomes(weak, monkeypatch):
    panel, x, count = weak
    fit = trial.fit_models(panel, FIT, x, count)
    keys = grid(VALID.start, VALID.stop)
    probs = fit.predict(x.loc[keys], count.loc[keys])
    original = trial.record_evaluation
    written = {}

    def flip(*args, **kwargs):
        ledger = original(*args, **kwargs)
        ledger.at[keys[0], "target"] = 1 - ledger.at[keys[0], "target"]
        return ledger

    monkeypatch.setattr(trial, "record_evaluation", flip)
    with pytest.raises(ValueError, match="scheduled fifth closes"):
        trial.record_fold(panel, "weak", VALID, fit, probs, count.loc[keys], written.__setitem__)
    assert list(written) == ["42/weak-1-forecasts.parquet"]


def test_forecasts_using_a_different_scenarios_fit_fail_before_writing(weak, strong):
    panel, x, count = weak
    other, z, counts = strong
    wrong_fit = trial.fit_models(other, FIT, z, counts)
    keys = grid(VALID.start, VALID.stop)
    predictions = wrong_fit.predict(x.loc[keys], count.loc[keys])
    with pytest.raises(ValueError, match="Training history"):
        trial.record_fold(
            panel,
            "weak",
            VALID,
            wrong_fit,
            predictions,
            count.loc[keys],
            lambda *_: pytest.fail("Saved"),
        )
