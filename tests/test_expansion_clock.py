"""Phase 16D.1. Independent session positions, raw inputs and causal histories."""

from dataclasses import replace
from datetime import time

import numpy as np
import pandas as pd
import pytest

from horizon_five.baselines import logistic_pipeline
from horizon_five.data.calendar import CALENDAR_ID, IST
from horizon_five.data.market import generate_market
from horizon_five.data.universe import POLICY_ID
from horizon_five.expansion.clock import POLICY, SCHEMA, SYMBOLS, UNIVERSE, Block, Clock
from horizon_five.expansion.ledger import learning_rows
from horizon_five.expansion.panel import prepare_panel
from horizon_five.features import FEATURES
from horizon_five.features import SCHEMA as PILOT_SCHEMA

C = Clock(108)
A, B = SYMBOLS[:2]


def market():
    return generate_market(C.size, seed=42, universe=UNIVERSE)


def test_fixed_clock_plan_and_terminal_boundary():
    c = Clock()
    assert c.identifier != CALENDAR_ID and POLICY != POLICY_ID and SCHEMA != PILOT_SCHEMA
    assert len(UNIVERSE) == 12 and len(set(UNIVERSE.values())) == 6
    assert len(c.dates) == 2500 and c.cutoffs[-1].date() > c.dates[-1].date()
    assert c.cutoffs[-1].time() == time(8, 30) and c.closes[-1].time() == time(15, 30)
    assert c.cutoffs[2].tzinfo == IST
    assert all(c.cutoffs[i].date() == day for i, day in enumerate(c.dates[1:].date))
    blocks = c.blocks()
    assert len(blocks) == 15
    fit_sizes = []
    evaluation = []
    for i in range(5):
        fit, cal, test = blocks[3 * i : 3 * i + 3]
        assert fit.start == 59
        assert fit.stop == cal.start == 1300 + i * 200
        assert cal.stop == test.start == 1500 + i * 200
        assert test.stop == test.start + 200
        assert fit.fold == cal.fold == test.fold == i + 1
        assert len(test.scorable) == len(cal.scorable) == 195
        assert test.scorable[-1] + 5 == test.stop - 1
        fit_sizes.append(12 * len(fit.scorable))
        evaluation.extend(range(test.start, test.stop))
    assert fit_sizes == [14832, 17232, 19632, 22032, 24432]
    assert evaluation == list(range(1500, 2500))


@pytest.mark.parametrize("bad", [False, 60.0, 59, 0])
def test_invalid_clock(bad):
    with pytest.raises(ValueError):
        Clock(bad)


@pytest.mark.parametrize(
    "params",
    [
        (0, "fit", 59, 80),
        (1, "test", 59, 80),
        (1, "fit", 58, 100),
        (1, "fit", 59, 64),
        (1, "fit", 59.0, 100),
    ],
)
def test_invalid_block(params):
    with pytest.raises(ValueError):
        Block(*params)


@pytest.mark.parametrize(
    "params",
    [dict(folds=True), dict(folds=0), dict(evaluation=5), dict(calibration=9.0), dict(folds=12)],
)
def test_reject_impossible_plan(params):
    with pytest.raises(ValueError):
        Clock().blocks(**params)


def test_native_shares_stable_keys_and_ownership():
    path = market()
    p = prepare_panel(C, path)
    assert p.eligibility.eq("READY").all()
    np.testing.assert_array_equal(p.bars.volume, path.bars.volume)
    x = p.reference(59).values
    assert tuple(x.columns) == FEATURES
    assert x.attrs["schema"] == SCHEMA and x.attrs["policy"] == POLICY
    assert x.attrs["cutoff"] == C.cutoffs[59].isoformat()
    assert x.shape == (12, 11)
    v = path.bars.volume.xs(A, level="symbol")
    assert x.at[(59, A), "relative_volume_20"] == pytest.approx(v.iloc[59] / v.iloc[39:59].mean())
    assert p.receipts.iloc[0] == C.closes[0] + pd.Timedelta(minutes=15)
    path.bars.loc[:, "close"] = 1.0
    path.benchmark.iloc[:] = 1.0
    pd.testing.assert_frame_equal(x, p.reference(59).values)
    with pytest.raises(ValueError):
        p.reference(58)
    with pytest.raises(ValueError):
        p.reference(C.size)


def test_prefix_and_future_changes_leave_earlier_fit_and_forecasts_unchanged():
    # Small engineering fit, no model selection or performance comparison.
    path = market()
    original = prepare_panel(C, path)
    cutoff = 90
    prefix = Clock(cutoff + 1)
    short = prepare_panel(prefix, generate_market(prefix.size, seed=42, universe=UNIVERSE))
    future = path.bars.index.get_level_values("date") > C.dates[cutoff]
    path.bars.loc[future, ["open", "high", "low", "close"]] *= 3.0
    path.bars.loc[future, "volume"] *= 5
    path.benchmark.iloc[cutoff + 1 :] *= 0.5
    changed = prepare_panel(
        C, path, holds={(91, A): "IDENTITY_CHANGE", (92, B): "UNRESOLVED_ACTIONS"}
    )
    fit = Block(1, "fit", 59, 70)

    def forecast(panel):
        y = learning_rows(panel, fit).target.dropna()
        x = pd.concat([panel.reference(t).values for t in fit.scorable])
        assert x.index.equals(y.index)
        model = logistic_pipeline(1.0).fit(x, y.to_numpy(dtype=int))
        last = panel.reference(cutoff)
        return x, last, model.predict_proba(last.values)

    train, batch, prediction = forecast(original)
    for panel in (short, changed):
        x, latest, probs = forecast(panel)
        pd.testing.assert_frame_equal(x, train, check_exact=True)
        pd.testing.assert_series_equal(latest.audit, batch.audit)
        pd.testing.assert_frame_equal(latest.values, batch.values, check_exact=True)
        np.testing.assert_allclose(probs, prediction, atol=1e-12, rtol=0)
    # The changed prices flip earlier labels even where both signals were eligible.
    span = Block(1, "fit", 84, 100)
    before = learning_rows(original, span).target.loc[86:90]
    after = learning_rows(changed, span).target.loc[86:90]
    assert before.notna().all() and after.notna().all() and before.ne(after).any()


@pytest.mark.parametrize(
    "key,value",
    [
        ("is_synthetic", False),
        ("price_basis", "split_bonus"),
        ("volume_basis", "unknown"),
        ("adjusted_through", "later"),
        ("seed", 99),
    ],
)
def test_reject_wrong_source_units_or_seed(key, value):
    path = market()
    path.bars.attrs[key] = value
    with pytest.raises(ValueError, match="matching raw"):
        prepare_panel(C, path)


def test_symbol_and_evidence_contract():
    path = market()
    with pytest.raises(ValueError):
        prepare_panel(C, replace(path, sectors={**path.sectors, A: "OTHER"}))
    for flags in [
        {(80, A): "READY"},
        {(80, "TCS"): "MISSING_EVIDENCE"},
        {(108, A): "IDENTITY_CHANGE"},
    ]:
        with pytest.raises(ValueError, match="Unknown decision"):
            prepare_panel(C, path, holds=flags)


@pytest.mark.parametrize("gaps", [True, False])
@pytest.mark.parametrize("problem", ["duplicate", "order", "unexpected", "inconsistent"])
def test_bad_rows_rejected_even_in_outage_mode(gaps, problem):
    path = market()
    if problem == "duplicate":
        path.bars = pd.concat([path.bars, path.bars.iloc[[-1]]])
    elif problem == "order":
        path.bars = path.bars.iloc[::-1]
    elif problem == "unexpected":
        path.bars = path.bars.rename(index={A: "FOREIGN"}, level="symbol").sort_index()
    else:
        path.bars.iloc[0, 1] = 0.5
    with pytest.raises(ValueError):
        prepare_panel(C, path, allow_gaps=gaps)


def test_market_gap_is_a_trailing_21_session_hold_for_every_stock():
    path = market()
    path.benchmark = path.benchmark.drop(C.dates[73])
    with pytest.raises(ValueError, match="benchmark"):
        prepare_panel(C, path)
    p = prepare_panel(C, path, allow_gaps=True)
    assert p.eligibility.loc[73:93].eq("MARKET_UNAVAILABLE").all()
    assert p.reference(73).values.empty
    assert p.eligibility.loc[94].eq("READY").all()


@pytest.mark.parametrize("case", ["infinite", "wrong_index", "unsorted", "negative", "duplicate"])
def test_bad_benchmark(case):
    path = market()
    if case == "infinite":
        path.benchmark.iloc[-1] = np.inf
    elif case == "wrong_index":
        path.benchmark.index = path.benchmark.index + pd.Timedelta(hours=1)
    elif case == "unsorted":
        path.benchmark = path.benchmark.iloc[::-1]
    elif case == "negative":
        path.benchmark.iloc[0] = -1.0
    else:
        path.benchmark = pd.concat([path.benchmark, path.benchmark.iloc[[-1]]])
    with pytest.raises(ValueError):
        prepare_panel(C, path, allow_gaps=True)


def test_receipt_validation_and_exact_expiry():
    path = market()
    stamp = pd.Series(C.closes.as_unit("ns"), index=C.dates)
    stamp.iloc[71] = C.cutoffs[71]
    stamp.iloc[72] = C.cutoffs[73] + pd.Timedelta(nanoseconds=1)
    p = prepare_panel(C, path, market_receipts=stamp.dt.tz_convert("UTC"))
    assert p.eligibility.loc[71].eq("READY").all()
    assert p.eligibility.loc[72:73].eq("MARKET_UNAVAILABLE").all()
    assert p.eligibility.loc[74].eq("READY").all()
    for bad in (
        stamp.iloc[::-1],
        stamp.dt.tz_localize(None),
        stamp.shift(),
        stamp - pd.Timedelta(hours=1),
    ):
        with pytest.raises(ValueError, match="receipt"):
            prepare_panel(C, path, market_receipts=bad)
