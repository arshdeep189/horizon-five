"""Synthetic target tests with independent exchange dates and no live provider."""

import runpy
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horizon_five.data.adjustments import Action, Book
from horizon_five.data.calendar import IST, forecast_cutoff, session_close, sessions
from horizon_five.data.validation import OHLCV
from horizon_five.targets import build_targets, training_mask

JAN = pd.DatetimeIndex(
    [
        date(2023, 1, d)
        for d in (2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 23, 24, 25, 27, 30, 31)
    ],
    name="date",
)
KNOWN = datetime(2023, 1, 1, 10, tzinfo=IST)
NOW = datetime(2023, 1, 31, 18, tzinfo=IST)
BOUNDARY = date(2023, 1, 20)
FIT = datetime(2023, 1, 20, 8, tzinfo=IST)
END = date(2023, 1, 9)
START = date(2023, 1, 2)


def inputs(days=JAN, symbols=("A",)):
    grid = pd.MultiIndex.from_product([days, symbols], names=["date", "symbol"])
    raw = pd.DataFrame([(100.0, 101.0, 99.0, 100.0, 123)] * len(grid), index=grid, columns=OHLCV)
    raw.attrs.update(is_synthetic=True, price_basis="raw", volume_basis="raw")
    receipts = pd.Series(
        [session_close(t.date()) + timedelta(minutes=2) for t, _ in grid], index=grid
    )
    books = {
        s: Book("fixture", (s,), days[0].date(), days[-1].date(), KNOWN, (), complete=True)
        for s in symbols
    }
    return dict(bars=raw, forecasts=grid, available_at=receipts, books=books, as_of=NOW)


def price(case, i, value):
    case["bars"].iloc[i, :4] = value


def action(case, *events):
    case["books"]["A"] = replace(case["books"]["A"], actions=events)


def first(case):
    return build_targets(**(case | dict(forecasts=case["forecasts"][:1]))).iloc[0]


def unknown(row, reason):
    assert row.status == reason
    assert pd.isna(row.target) and pd.isna(row.forward_return) and pd.isna(row.mature_at)


@pytest.mark.parametrize(
    ("close", "ret", "label"),
    [
        (100, 0, 0),
        (101, 0.01, 1),
        (99, -0.01, 0),
        (100.0000001, 1e-9, 1),
        (99.9999999, -1e-9, 0),
    ],
)
def test_sign_without_rounding(close, ret, label):
    case = inputs()
    price(case, 5, close)
    row = first(case)
    assert row.status == "SCORED" and row.target == label
    assert row.forward_return == pytest.approx(ret, abs=1e-15)
    assert row.label_end == pd.Timestamp(END)


@pytest.mark.parametrize(
    ("events", "start", "finish", "ret"),
    [
        ((Action("A", END, KNOWN, "split", 2, 1),), 100, 50, 0),
        ((Action("A", START, KNOWN, "split", 2, 1),), 100, 101, 0.01),
        ((Action("A", date(2023, 1, 10), KNOWN, "split", 2, 1),), 100, 100, 0),
        ((Action("A", END, KNOWN, "split", 1, 5),), 100, 505, 0.01),
        ((Action("A", END, KNOWN, "bonus", 1, 2),), 0.3, 0.2, 0),
        ((Action("A", END, KNOWN, "dividend"),), 100, 98, -0.02),
        (
            (
                Action("A", date(2023, 1, 4), KNOWN, "split", 2, 1),
                Action("A", END, KNOWN, "bonus", 1, 2),
            ),
            300,
            102,
            0.02,
        ),
    ],
)
def test_share_units_and_exclusive_left_inclusive_right(events, start, finish, ret):
    case = inputs()
    price(case, 0, start)
    price(case, 5, finish)
    action(case, *events)
    row = first(case)
    assert row.target == int(ret > 0) and row.forward_return == pytest.approx(ret)


def test_calendar_and_per_stock_last_five():
    case = inputs(symbols=("A", "B", "C"))
    before = case["bars"].copy()
    out = build_targets(**case)
    pd.testing.assert_frame_equal(before, case["bars"])
    assert out.index.equals(case["forecasts"])
    assert out.status.value_counts().to_dict() == {"SCORED": 48, "PENDING": 15}
    assert out.attrs["role"] == "outcomes" and out.attrs["horizon"] == 5
    assert str(out.target.dtype) == "Int8"
    for symbol in ("A", "B", "C"):
        block = out.xs(symbol, level="symbol")
        assert block.label_end.iloc[:16].tolist() == JAN[5:].tolist()
        assert block.target.iloc[-5:].isna().all()
        assert block.forward_return.iloc[-5:].isna().all()
        assert block.mature_at.iloc[-5:].isna().all()
        assert block.label_end.iloc[-5:].notna().all()


def test_sparse_grid_order_and_clock():
    case = inputs(symbols=("A", "B"))
    case["forecasts"] = case["forecasts"][[29, 0, 1]]
    out = build_targets(**case)
    assert out.index.equals(case["forecasts"])
    assert out.label_end.iloc[0] == pd.Timestamp("2023-01-30")
    case["forecasts"] = case["forecasts"][:0]
    assert build_targets(**case).empty


@pytest.mark.parametrize(("missing", "status"), [(0, "MISSING_ANCHOR"), (5, "MISSING_ENDPOINT")])
def test_forecast_survives_missing_bar(missing, status):
    case = inputs()
    price(case, 6, 1000)
    for key in ("bars", "available_at"):
        case[key] = case[key].drop(index=case["forecasts"][missing])
    out = build_targets(**case)
    assert out.index.equals(case["forecasts"])
    unknown(out.iloc[0], status)
    assert out.iloc[0].label_end == pd.Timestamp(END)


def test_interior_gap_keeps_endpoints_and_other_symbols():
    case = inputs(symbols=("A", "B"))
    for k in ("bars", "available_at"):
        case[k] = case[k].drop(index=(JAN[1], "A"))
    result = build_targets(**case)
    assert result.iloc[0].target == 0
    unknown(result.loc[(JAN[1], "A")], "MISSING_ANCHOR")
    assert result.loc[(JAN[1], "B")].target == 0


def test_no_future_change_to_earlier_target_or_other_stock():
    case = inputs(symbols=("A", "B"))
    baseline = build_targets(**case)
    price(case, 10, 130)
    price(case, 12, 500)
    changed = build_targets(**case)
    assert changed.iloc[0].target == 1
    assert changed.iloc[1].target == 0
    pd.testing.assert_frame_equal(baseline.xs("B", level=1), changed.xs("B", level=1))
    price(case, 12, 1)
    pd.testing.assert_series_equal(changed.iloc[0], first(case))


@pytest.mark.parametrize("pos", [0, 5])
def test_unconfirmed_volume(pos):
    case = inputs()
    case["bars"].iloc[pos, 4] = 0
    unknown(first(case), "ZERO_VOLUME")


@pytest.mark.parametrize(
    "change",
    [
        dict(complete=False),
        dict(symbols=("B",)),
        dict(start=END),
        dict(end=START),
        dict(known_at=NOW + timedelta(seconds=1)),
        dict(actions=(Action("A", END, KNOWN, "rights"),)),
        dict(actions=(Action("A", END, KNOWN, "split", 2, 1),) * 2),
    ],
)
def test_uncertain_actions_never_become_class_zero(change):
    case = inputs()
    case["books"]["A"] = replace(case["books"]["A"], **change)
    unknown(first(case), "UNRESOLVED_ACTIONS")
    case["books"] = {}
    unknown(first(case), "UNRESOLVED_ACTIONS")


def test_book_timestamp_controls_maturity():
    case = inputs()
    case["books"]["A"] = replace(case["books"]["A"], known_at=FIT)
    assert first(case).mature_at == FIT.astimezone(UTC)
    result = build_targets(**case)
    assert not training_mask(result, boundary=BOUNDARY, fit_at=FIT - timedelta(seconds=1)).any()
    assert training_mask(result, boundary=BOUNDARY, fit_at=FIT).sum() == 9


def test_endpoint_release_and_asof_instant():
    case = inputs()
    received = case["available_at"].iloc[5]
    case["as_of"] = received - timedelta(microseconds=1)
    unknown(first(case), "PENDING")
    case["as_of"] = received
    assert first(case).mature_at == received
    case["available_at"].iloc[0] = forecast_cutoff(START)
    assert first(case).target == 0
    case["available_at"].iloc[0] += timedelta(microseconds=1)
    unknown(first(case), "LATE_ANCHOR")


def test_muhurat_and_end_of_year():
    case = inputs(sessions(date(2023, 11, 6), date(2023, 12, 31)))
    case["as_of"] = datetime(2023, 11, 12, 18, tzinfo=IST)
    unknown(first(case), "PENDING")
    case["as_of"] = datetime(2023, 12, 31, 20, tzinfo=IST)
    out = build_targets(**case)
    assert out.label_end.iloc[0] == pd.Timestamp("2023-11-12")
    assert out.status.iloc[-5:].eq("OUTSIDE_CALENDAR").all()
    assert out.label_end.iloc[-5:].isna().all()
    assert out.target.iloc[-5:].isna().all()


def test_purge_all_stocks_on_same_day():
    case = inputs(symbols=("A", "B", "C"))
    out = build_targets(**case)
    mask = training_mask(out, boundary=BOUNDARY, fit_at=FIT)
    assert mask.sum() == 27
    assert mask.unstack().all(axis=1).tolist() == [True] * 9 + [False] * 12
    assert out.loc[mask, "label_end"].max() == pd.Timestamp("2023-01-19")
    assert not mask.loc[(pd.Timestamp("2023-01-13"), "A")]
    with pytest.raises(ValueError, match="Fit time"):
        training_mask(out, boundary=BOUNDARY, fit_at=NOW)


def test_exact_ends_alone_do_not_imply_maturity():
    case = inputs()
    case["available_at"].iloc[13] = FIT + timedelta(minutes=1)
    out = build_targets(**case)
    assert out.iloc[8].status == "SCORED"
    assert not training_mask(out, boundary=BOUNDARY, fit_at=FIT).iloc[8]


@pytest.mark.parametrize(
    ("key", "val"),
    [
        ("price_basis", "unverified"),
        ("volume_basis", "split_bonus"),
        ("is_synthetic", False),
        ("is_synthetic", 1),
        ("adjusted_through", END),
    ],
)
def test_no_private_or_adjusted_bars(key, val):
    case = inputs()
    case["bars"].attrs[key] = val
    with pytest.raises(ValueError, match="synthetic"):
        first(case)


@pytest.mark.parametrize("bad", [None, pd.NaT, datetime(2023, 1, 31)])
def test_invalid_asof(bad):
    case = inputs()
    case["as_of"] = bad
    with pytest.raises(ValueError, match="timestamp"):
        first(case)


def test_receipts_must_match():
    case = inputs()
    case["available_at"].iloc[0] = KNOWN
    with pytest.raises(ValueError, match="predates"):
        first(case)
    case["available_at"] = case["available_at"].iloc[::-1]
    with pytest.raises(ValueError, match="aligned"):
        first(case)


@pytest.mark.parametrize(
    "bad",
    [
        pd.Index(["A"]),
        pd.MultiIndex.from_product([JAN, ["TCS"]], names=["date", "symbol"]),
        pd.MultiIndex.from_product([JAN, ["MARKET"]], names=["date", "symbol"]),
        pd.MultiIndex.from_product([JAN[:1].repeat(2), ["A"]], names=["date", "symbol"]),
        pd.MultiIndex.from_product(
            [pd.DatetimeIndex(["2023-01-26"]), ["A"]], names=["date", "symbol"]
        ),
    ],
)
def test_reject_invalid_forecasts(bad):
    with pytest.raises(ValueError):
        build_targets(**(inputs() | dict(forecasts=bad)))


@pytest.mark.parametrize("bad", [np.inf, np.nan, -1, 0])
def test_invalid_prices_are_errors(bad):
    case = inputs()
    price(case, 5, bad)
    with pytest.raises(ValueError):
        first(case)


@pytest.mark.parametrize("counts", [(10**500, 1), (1, 10**500)])
def test_unrepresentable_return(counts):
    case = inputs()
    action(case, Action("A", END, KNOWN, "split", *counts))
    unknown(first(case), "UNSAFE_RETURN")


def test_offline_example(monkeypatch, capsys):
    cli = Path(__file__).resolve().parents[1] / "examples" / "check_targets.py"
    monkeypatch.syspath_prepend(str(cli.parent))
    runpy.run_path(str(cli))["main"]()
    out = capsys.readouterr().out
    assert "48 scored" in out and "MISSING" not in out and "27 trainable" in out
