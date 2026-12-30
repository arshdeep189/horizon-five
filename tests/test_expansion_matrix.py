"""Cross-check the synthetic batch implementation against the point-in-time path."""

import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horizon_five.data.market import generate_market
from horizon_five.expansion.clock import FIRST, POLICY, SCHEMA, SYMBOLS, UNIVERSE, Clock, grid
from horizon_five.expansion.matrix import build_matrix
from horizon_five.expansion.panel import prepare_panel
from horizon_five.features import FEATURES

A, B, D = SYMBOLS[:3]
PRICES = ["open", "high", "low", "close"]
TOL = 1e-12


def market(clock):
    return generate_market(clock.size, seed=42, universe=UNIVERSE)


@pytest.fixture(scope="module")
def panel():
    c = Clock(106)
    return prepare_panel(c, market(c))


def reference(panel):
    dates = [panel.reference(t) for t in range(FIRST, panel.clock.size)]
    return pd.concat([x.values for x in dates]), pd.concat([x.audit for x in dates])


def test_dense_matrix_and_fresh_training_only_scalers(panel):
    tools = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "check_matrix.py"))
    batch = build_matrix(panel, batch_size=31)
    expected, flags = reference(panel)
    pd.testing.assert_frame_equal(batch.values, expected, check_exact=False, atol=TOL, rtol=0)
    pd.testing.assert_series_equal(batch.audit, flags)
    assert tuple(batch.values.columns) == FEATURES
    assert batch.values.attrs == dict(
        calendar=panel.clock.identifier,
        policy=POLICY,
        schema=SCHEMA,
        role="features",
        is_synthetic=True,
        lookback=60,
        seed=42,
    )
    blocks = panel.clock.blocks(folds=2, calibration=10, evaluation=10)
    fits, evals = blocks[::3], blocks[2::3]
    predictions = []
    for x in (batch.values, expected):
        models = tools["fit_models"](panel, x, fits)
        assert models[1]["scale"] is not models[2]["scale"]
        for b in fits:
            scale = models[b.fold]["scale"]
            train = expected.loc[b.start : b.stop - 6].to_numpy()
            assert scale.n_samples_seen_ == len(train)
            np.testing.assert_allclose(scale.mean_, train.mean(axis=0), atol=TOL, rtol=0)
            np.testing.assert_allclose(scale.var_, train.var(axis=0), atol=TOL, rtol=0)
        predictions.append(tools["score_models"](panel, x, evals, models))
    tools["compare_forecasts"](*predictions)
    assert len(predictions[0]) == 240 and predictions[0].target.count() == 120


@pytest.mark.parametrize("size", [1, 7, 12, 13, 2048])
def test_chunk_size_is_invisible(size):
    c = Clock(67)
    p = prepare_panel(c, market(c), holds={(60, A): "IDENTITY_CHANGE", (62, B): "MISSING_EVIDENCE"})
    expected = build_matrix(p, batch_size=500)
    got = build_matrix(p, batch_size=size)
    pd.testing.assert_frame_equal(got.values, expected.values, check_exact=True)
    pd.testing.assert_series_equal(got.audit, expected.audit)


def test_gaps_late_receipts_and_holds_preserve_ordinals():
    c = Clock(91)
    dates = c.dates
    path = market(c)
    path.bars = path.bars.drop(index=(dates[3], A))
    path.bars.at[(dates[5], B), "volume"] = 0
    path.benchmark = path.benchmark.drop(index=dates[60])
    stamps = pd.Series(
        c.closes.repeat(12).as_unit("ns"),
        index=pd.MultiIndex.from_product([dates, SYMBOLS], names=["date", "symbol"]),
    ).loc[path.bars.index]
    stamps.at[(dates[81], D)] = c.cutoffs[82] + pd.Timedelta(nanoseconds=1)
    p = prepare_panel(
        c,
        path,
        allow_gaps=True,
        receipts=stamps,
        holds={
            (83, D): "MISSING_EVIDENCE",
            (84, B): "IDENTITY_CHANGE",
            (85, A): "UNRESOLVED_ACTIONS",
        },
    )
    batch = build_matrix(p, batch_size=11)
    expected, flags = reference(p)
    pd.testing.assert_series_equal(batch.audit, flags)
    pd.testing.assert_frame_equal(batch.values, expected, atol=TOL, rtol=0, check_exact=False)
    assert len(batch.audit) == 32 * 12
    assert batch.audit.at[(59, A)] == "HISTORY_UNAVAILABLE"
    assert batch.audit.at[(59, B)] == "ZERO_VOLUME"
    assert batch.audit.loc[70].eq("MARKET_UNAVAILABLE").all()
    assert batch.audit.at[(82, D)] == "HISTORY_UNAVAILABLE"
    assert (83, D) not in batch.values.index and (84, D) in batch.values.index
    assert batch.values.index.equals(flags.index[flags.eq("READY")])


def test_empty_eligibility_keeps_audit_and_columns():
    c = Clock(60)
    p = prepare_panel(c, market(c), holds={(59, s): "MISSING_EVIDENCE" for s in SYMBOLS})
    batch = build_matrix(p)
    assert batch.values.shape == (0, 11) and tuple(batch.values.columns) == FEATURES
    assert batch.audit.index.equals(grid(59, 60))
    assert batch.audit.eq("MISSING_EVIDENCE").all()


def test_prefix_and_changed_future_match_exactly(panel):
    c = panel.clock
    end = 85
    short = Clock(end + 1)
    prefix = build_matrix(prepare_panel(short, market(short)))
    original = build_matrix(panel)
    path = market(c)
    later = path.bars.index.get_level_values("date") > c.dates[end]
    path.bars.loc[later, PRICES] *= 3.0
    path.bars.loc[later, "volume"] *= 7
    path.benchmark.iloc[end + 1 :] *= 0.1
    changed = build_matrix(prepare_panel(c, path, holds={(end + 2, A): "IDENTITY_CHANGE"}))
    for batch in (original, changed):
        pd.testing.assert_frame_equal(batch.values.loc[:end], prefix.values, check_exact=True)
        pd.testing.assert_series_equal(batch.audit.loc[:end], prefix.audit)
    assert (
        changed.values.at[(86, B), "market_return_5"]
        != original.values.at[(86, B), "market_return_5"]
    )


def test_an_old_shock_expires_exactly_after_60_bars(panel):
    c = panel.clock
    path = market(c)
    path.bars.loc[(c.dates[2], A), PRICES] *= 2.5
    base = build_matrix(panel).values
    altered = build_matrix(prepare_panel(c, path)).values
    for name in ("rsi_centered_14", "atr_ratio_14"):
        assert base.at[(61, A), name] != altered.at[(61, A), name]
    pd.testing.assert_frame_equal(base.loc[62:], altered.loc[62:], check_exact=True)
    pd.testing.assert_frame_equal(
        base.xs(B, level="symbol"), altered.xs(B, level="symbol"), check_exact=True
    )


def test_flat_and_monotone_windows_and_prior_volume_only():
    c = Clock(60)
    path = market(c)
    for s, trend in ((A, 0), (B, 1), (D, -1)):
        mask = path.bars.index.get_level_values("symbol") == s
        prices = 100.0 + trend * np.arange(60)
        path.bars.loc[mask, PRICES] = np.repeat(prices[:, None], 4, axis=1)
        path.bars.loc[mask, "volume"] = 10
        path.bars.at[(c.dates[59], s), "volume"] = 40
    p = prepare_panel(c, path)
    x = build_matrix(p).values
    pd.testing.assert_frame_equal(x, p.reference(59).values, atol=TOL, rtol=0, check_exact=False)
    assert x["rsi_centered_14"].iloc[:3].tolist() == [0, 1, -1]
    assert x.at[(59, A), "atr_ratio_14"] == x.at[(59, A), "volatility_20"] == 0
    assert x.at[(59, A), "relative_volume_20"] == 4


@pytest.mark.parametrize("value", [False, 0, -1, 2.0, None])
def test_invalid_batch_size(panel, value):
    with pytest.raises(ValueError, match="batch size"):
        build_matrix(panel, batch_size=value)


def test_reject_misalignment_or_corrupted_flags(panel):
    bad = panel.eligibility.copy()
    bad.iloc[0] = "UNKNOWN"
    for invalid in (
        replace(panel, bars=panel.bars.iloc[::-1]),
        replace(panel, benchmark=panel.benchmark.iloc[1:]),
        replace(panel, eligibility=panel.eligibility.iloc[::-1]),
        replace(panel, eligibility=bad),
    ):
        with pytest.raises(ValueError, match="Misaligned"):
            build_matrix(invalid)


def test_fail_closed_on_nonfinite_input(panel):
    raw = panel.bars.copy()
    raw.at[(59, A), "close"] = np.nan
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        build_matrix(replace(panel, bars=raw))


def test_no_cached_results_can_contaminate_another_call(panel):
    one = build_matrix(panel)
    one.values.iloc[0, 0] = -500
    one.audit.iloc[0] = "IDENTITY_CHANGE"
    two = build_matrix(panel)
    assert two.values.iloc[0, 0] != -500 and two.audit.iloc[0] == "READY"
    assert panel.eligibility.iloc[0] == "READY"
