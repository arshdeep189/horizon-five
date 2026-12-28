"""Global calendar partitions and deliberately leaky counterexamples."""

import runpy
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from horizon_five.data.adjustments import Book
from horizon_five.data.calendar import CALENDAR_ID, IST, forecast_cutoff, session_close, sessions
from horizon_five.data.universe import POLICY_ID, WINDOW
from horizon_five.features import FEATURES, SCHEMA, FeatureBatch
from horizon_five.targets import build_targets
from horizon_five.walk_forward import (
    SEAL,
    Fold,
    expanding_plan,
    prepare_fold,
    stack_features,
)

DAYS = sessions(date(2023, 1, 1), date(2023, 12, 31))[59:120]
DATES = tuple(DAYS.date)
PLAN = Fold(DATES[0], DATES[16], DATES[26], DATES[36])
NAMES = ("A", "B", "C")


def batch(i, keep=NAMES):
    index = pd.MultiIndex.from_product([DAYS[i : i + 1], NAMES], names=["date", "symbol"])
    flags = pd.Series(["READY" if s in keep else "GAP" for s in NAMES], index=index, dtype="string")
    x = pd.DataFrame(
        np.arange(33, dtype=float).reshape(3, 11) + i**2, index=index, columns=FEATURES
    )
    x.attrs.update(
        role="features",
        is_synthetic=True,
        calendar=CALENDAR_ID,
        policy=POLICY_ID,
        schema=SCHEMA,
        lookback=WINDOW,
        cutoff=forecast_cutoff(DATES[i]).isoformat(),
    )
    return FeatureBatch(x.loc[flags.eq("READY")], flags)


@pytest.fixture(scope="module")
def dataset():
    x = stack_features(batch(i) for i in range(50))
    index = pd.MultiIndex.from_product([DAYS, NAMES], names=["date", "symbol"])
    prices = np.repeat(np.where(np.arange(len(DAYS)) % 2, 100.0, 120.0), 3)
    bars = pd.DataFrame(
        dict(open=prices, high=prices + 1, low=prices - 1, close=prices, volume=2000000),
        index=index,
    )
    bars.attrs.update(is_synthetic=True, price_basis="raw", volume_basis="raw")
    receipts = pd.Series(
        [session_close(t.date()) + timedelta(minutes=2) for t, _ in index], index=index
    )
    books = {
        s: Book("test", (s,), DATES[0], DATES[-1], session_close(DATES[0]), (), True) for s in NAMES
    }
    y = build_targets(
        bars, forecasts=x.index, available_at=receipts, books=books, as_of=receipts.iloc[-1]
    )
    return x, y


@pytest.fixture
def case(dataset):
    return tuple(obj.copy() for obj in dataset)


def test_calendar_plan():
    folds = expanding_plan(DATES[0], initial=16, calibration=10, evaluation=10, folds=3)
    assert folds == (
        PLAN,
        Fold(DATES[0], DATES[26], DATES[36], DATES[46]),
        Fold(DATES[0], DATES[36], DATES[46], DATES[56]),
    )
    assert SEAL == (date(2024, 1, 1), date(2025, 12, 31))


@pytest.mark.parametrize(
    "change",
    [
        dict(initial=5),
        dict(calibration=3),
        dict(evaluation=True),
        dict(folds=0),
        dict(folds=1.5),
        dict(start=date(2023, 1, 26)),
        dict(start=SEAL[0]),
        dict(initial=246),
    ],
)
def test_invalid_plan(change):
    with pytest.raises(ValueError):
        expanding_plan(
            **(dict(start=DATES[0], initial=16, calibration=10, evaluation=10, folds=2) | change)
        )


@pytest.mark.parametrize(
    "values",
    [
        (DATES[0], DATES[16], DATES[11], DATES[33]),
        (DATES[0], DATES[16], DATES[21], DATES[35]),
        (DATES[0], DATES[16], DATES[26], SEAL[0]),
        (DATES[0], DATES[16], DATES[26], date(2023, 6, 29)),
    ],
)
def test_manual_boundary_guard(values):
    with pytest.raises(ValueError):
        Fold(*values)


def test_every_date_has_one_role(case):
    x, y = case
    fold = prepare_fold(x, y, PLAN)
    assert len(fold.audit) == 36 * 3
    assert fold.audit.groupby(level=0).block.nunique().eq(1).all()
    assert fold.audit.reason.eq("OVERLAP").sum() == 45
    assert (len(fold.fit.x), len(fold.calibration.x), len(fold.evaluation.x)) == (33, 15, 30)
    assert fold.evaluation.y.notna().sum() == 15
    for block, begin, end in [
        (fold.fit, 0, 16),
        (fold.calibration, 16, 26),
        (fold.evaluation, 26, 36),
    ]:
        assert block.x.index.equals(block.y.index)
        assert block.x.index[0][0] == DAYS[begin]
        scored = block.y.dropna().index
        assert y.loc[scored, "label_end"].max() == DAYS[end - 1]
        assert tuple(block.x.columns) == FEATURES
        assert fold.audit.loc[(DAYS[end - 6], "A"), "reason"] == "USED"
        assert fold.audit.loc[(DAYS[end - 5], "A"), "reason"] == "OVERLAP"


def test_partial_panel_and_empty_day_keep_calendar(case):
    _, y = case
    x = stack_features(batch(i, () if i == 3 else ("B",) if i == 8 else NAMES) for i in range(50))
    fold = prepare_fold(x, y.loc[x.index], PLAN)
    assert len(fold.fit.x) == 28 and len(fold.calibration.x) == 15
    assert fold.audit.loc[(DAYS[11], "A"), "reason"] == "OVERLAP"
    assert fold.evaluation.x.index[0][0] == DAYS[26]


@pytest.mark.parametrize(("row", "edge"), [(3, 16), (18, 26), (27, 36)])
def test_actual_maturity_and_equal_deadline(case, row, edge):
    x, y = case
    deadline = datetime.combine(DATES[edge], datetime.min.time(), IST) + timedelta(
        hours=8, minutes=30
    )
    y.loc[(DAYS[row], "A"), "mature_at"] = pd.Timestamp(deadline).tz_convert("UTC")
    y.loc[(DAYS[row], "B"), "mature_at"] = pd.Timestamp(deadline + timedelta(seconds=1)).tz_convert(
        "UTC"
    )
    fold = prepare_fold(x, y, PLAN)
    assert fold.audit.loc[(DAYS[row], "A"), "reason"] == "USED"
    assert fold.audit.loc[(DAYS[row], "B"), "reason"] == "LATE"
    block = fold.evaluation if row == 27 else fold.calibration if row == 18 else fold.fit
    assert (DAYS[row], "B") not in block.y.dropna().index


def test_missing_outcomes_do_not_remove_evaluation_forecasts(case):
    x, y = case
    for i in (2, 17, 28):
        key = (DAYS[i], "A")
        y.loc[key, "status"] = "MISSING_ENDPOINT"
        y.loc[key, ["target", "forward_return", "mature_at"]] = None
    f = prepare_fold(x, y, PLAN)
    assert len(f.fit.x) == 32 and len(f.calibration.x) == 14
    assert len(f.evaluation.x) == 30 and f.evaluation.y.count() == 14
    assert f.audit.reason.eq("MISSING_ENDPOINT").sum() == 3


def test_fit_statistics_exclude_future_labels_features_and_purged_rows(case):
    x, y = case
    a = prepare_fold(x, y, PLAN)
    np.testing.assert_allclose(a.scaler.mean_, a.fit.x.mean())
    np.testing.assert_allclose(a.scaler.var_, a.fit.x.var(ddof=0))
    np.testing.assert_allclose(a.scaled(a.fit).mean(), 0, atol=1e-12)
    assert a.scaled(a.calibration).mean().min() > 1
    assert a.scaled(a.evaluation).index.equals(a.evaluation.x.index)
    assert a.scaler.n_samples_seen_ == len(a.fit.x)
    x.iloc[33:, :] += 1e6
    y.loc[DAYS[11] :, "target"] = 1 - y.loc[DAYS[11] :, "target"]
    y.loc[DAYS[11] :, "forward_return"] *= -1
    b = prepare_fold(x, y, PLAN)
    np.testing.assert_array_equal(a.scaler.mean_, b.scaler.mean_)
    np.testing.assert_array_equal(a.scaler.scale_, b.scaler.scale_)
    pd.testing.assert_series_equal(a.fit.y, b.fit.y)
    assert not a.evaluation.y.equals(b.evaluation.y)


def test_separate_scalers_and_constant_column(case):
    x, y = case
    x.iloc[:, 0] = 1.0
    left, right = expanding_plan(DATES[0], initial=16, calibration=10, evaluation=10, folds=2)
    a, b = (prepare_fold(x, y, p) for p in (left, right))
    assert a.scaler is not b.scaler
    assert b.scaler.n_samples_seen_ > a.scaler.n_samples_seen_
    assert a.scaled(a.fit).iloc[:, 0].eq(0).all()
    assert a.evaluation.x.index.intersection(b.evaluation.x.index).empty


@pytest.mark.parametrize("bad", ["role", "calendar", "horizon", "basis", "is_synthetic", "as_of"])
def test_label_metadata_required(case, bad):
    x, y = case
    y.attrs.pop(bad)
    with pytest.raises(ValueError):
        prepare_fold(x, y, PLAN)


@pytest.mark.parametrize("field", ["target", "forward_return", "mature_at", "label_end", "status"])
def test_deliberate_label_corruption_fails(case, field):
    x, y = case
    if field == "label_end":
        y.loc[(DAYS[11], "A"), field] = DAYS[15]
    elif field == "mature_at":
        y.loc[(DAYS[8], "A"), field] = y.mature_at.iloc[0]
    elif field == "target":
        y.iloc[0, y.columns.get_loc(field)] = 1 - y.target.iloc[0]
    else:
        y.iloc[0, y.columns.get_loc(field)] = None
    with pytest.raises(ValueError):
        prepare_fold(x, y, PLAN)


def test_reject_misaligned_and_missing_batches(case):
    x, y = case
    with pytest.raises(ValueError, match="keys"):
        prepare_fold(x, y.iloc[::-1], PLAN)
    x.attrs["session_dates"] = DATES[1:]
    with pytest.raises(ValueError, match="audit"):
        prepare_fold(x, y, PLAN)


@pytest.mark.parametrize("mode", ["extra", "bad_number", "private", "schema", "out_of_order"])
def test_features_do_not_accept_outcomes_or_wrong_provenance(case, mode):
    x, y = case
    if mode == "extra":
        x["target"] = y.target
    if mode == "bad_number":
        x.iloc[0, 0] = np.nan
    if mode == "private":
        x.attrs["is_synthetic"] = False
    if mode == "schema":
        x.attrs["schema"] = "bad"
    if mode == "out_of_order":
        x = x.iloc[::-1]
    with pytest.raises(ValueError, match="features"):
        prepare_fold(x, y, PLAN)


def test_unusable_fit_rejected(case):
    x, y = case
    y["mature_at"] = y.mature_at.max()
    with pytest.raises(ValueError, match="usable fit"):
        prepare_fold(x, y, PLAN)


def test_bad_scaler_rejected(case):
    with patch("horizon_five.walk_forward.StandardScaler") as scaler:
        scaler.return_value.set_output.return_value.fit.return_value.mean_ = np.array([np.inf])
        with pytest.raises(ValueError, match="statistics"):
            prepare_fold(*case, PLAN)


def test_batch_contract():
    with pytest.raises(ValueError, match="No feature"):
        stack_features([])
    with pytest.raises(ValueError, match="order"):
        stack_features([batch(2), batch(1)])
    broken = batch(0)
    broken.audit.iloc[0] = "GAP"
    with pytest.raises(ValueError, match="ready keys"):
        stack_features([broken])
    broken = batch(0)
    broken.values.attrs["cutoff"] = forecast_cutoff(DATES[2]).isoformat()
    with pytest.raises(ValueError, match="cutoff"):
        stack_features([broken])


def test_integrated_example(capsys):
    cli = Path(__file__).resolve().parents[1] / "examples" / "check_walk_forward.py"
    runpy.run_path(str(cli))["main"]()
    output = capsys.readouterr().out
    assert "Fit 140" in output and "Training scaler unchanged" in output
