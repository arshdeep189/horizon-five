"""Share-unit, provenance, cutoff and leakage regressions on synthetic panels."""

import runpy
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horizon_five.data.adjustments import Action, Book, adjust_history
from horizon_five.data.calendar import IST, forecast_cutoff, sessions
from horizon_five.data.validation import OHLCV, PanelError

FIRST, LAST = date(2023, 1, 20), date(2023, 1, 30)
EX = date(2023, 1, 24)
KNOWN = datetime(2023, 1, 18, 12, tzinfo=IST)
ASOF = forecast_cutoff(LAST)
SPLIT = Action("A", EX, KNOWN, "split", 2, 1)
BONUS = Action("A", date(2023, 1, 27), KNOWN, "bonus", 1, 2)
BOOK = Book("fixture", ("A", "B"), FIRST, LAST, KNOWN, (SPLIT, BONUS), True)


@pytest.fixture
def raw():
    idx = pd.MultiIndex.from_product(
        [sessions(FIRST, LAST), BOOK.symbols], names=["date", "symbol"]
    )
    frame = pd.DataFrame([(297, 303, 294, 300, 101)] * len(idx), index=idx, columns=OHLCV)
    frame.attrs.update(is_synthetic=True, price_basis="raw", volume_basis="raw")
    return frame


def view(raw, book=BOOK, stamp=ASOF, through=LAST, start=FIRST):
    return adjust_history(raw, start=start, through=through, available_at=stamp, book=book)


def test_multiple_actions_independent_price_volume_oracle(raw):
    original = raw.copy(deep=True)
    out = view(raw)
    a = out.xs("A", level="symbol")
    b = out.xs("B", level="symbol")
    for col in OHLCV[:-1]:
        np.testing.assert_allclose(a[col], raw[col].iloc[0] / np.array([3, 3, 1.5, 1.5, 1, 1]))
    np.testing.assert_allclose(a.volume, [303, 303, 151.5, 151.5, 101, 101])
    np.testing.assert_allclose(b, raw.xs("B", level="symbol"))
    np.testing.assert_allclose(out.close * out.volume, raw.close * raw.volume)
    assert out.attrs["adjusted_through"] == LAST.isoformat()
    assert out.attrs["action_reference"] == "fixture"
    assert out.attrs["cutoff"] == ASOF.isoformat()
    pd.testing.assert_frame_equal(out, view(raw, replace(BOOK, actions=(BONUS, SPLIT))))
    pd.testing.assert_frame_equal(raw, original)
    assert original.attrs == raw.attrs
    with pytest.raises(ValueError, match="raw"):
        view(out)


def test_no_lookahead_or_cross_stock_effect(raw):
    stamp = forecast_cutoff(EX)
    earlier = replace(BOOK, end=EX, actions=(SPLIT,))
    past = raw.loc[: pd.Timestamp(EX)]
    expected = view(past, earlier, stamp, EX)
    # Even an invalid later price cannot influence the earlier feature slice.
    raw.iloc[-1, 3] = -1
    future = replace(BONUS, numerator=99, known_at=ASOF)
    later = replace(BOOK, actions=(SPLIT, future), known_at=stamp)
    actual = view(raw, later, stamp, EX)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.xs("A", level="symbol").close.tolist() == [150, 150, 300]


def test_action_effective_on_first_day_and_cash_are_neutral(raw):
    cash = Action("A", EX, KNOWN, "dividend")
    out = view(raw, replace(BOOK, actions=(replace(SPLIT, effective=FIRST), cash, cash)))
    np.testing.assert_allclose(out, raw)


def test_reverse_split_and_exact_cancel(raw):
    reverse = replace(SPLIT, numerator=1, denominator=2)
    doubling = replace(BONUS, numerator=1, denominator=1)
    a = view(raw, replace(BOOK, actions=(reverse, doubling))).xs("A", level="symbol")
    assert a.close.tolist() == [300, 300, 150, 150, 300, 300]
    assert a.volume.tolist() == [101, 101, 202, 202, 101, 101]


def test_verified_empty_book_is_identity(raw):
    np.testing.assert_array_equal(view(raw, replace(BOOK, actions=())), raw)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("price_basis", "unverified"),
        ("volume_basis", "unverified"),
        ("is_synthetic", False),
        ("price_basis", "adjusted"),
        ("volume_basis", "adjusted"),
        ("adjusted_through", "2023-01-24"),
        ("is_synthetic", 1),
        ("volume_basis", None),
    ],
)
def test_basis_guard(raw, key, value):
    raw.attrs[key] = value
    with pytest.raises(ValueError, match="raw"):
        view(raw)


@pytest.mark.parametrize(
    "change",
    [
        dict(complete=False),
        dict(complete=1),
        dict(reference=" "),
        dict(start=EX),
        dict(end=EX),
        dict(start=None),
        dict(end=None),
        dict(known_at=ASOF + timedelta(seconds=1)),
        dict(known_at=KNOWN.replace(tzinfo=None)),
        dict(actions=(replace(SPLIT, known_at=KNOWN + timedelta(seconds=1)),)),
        dict(actions=(replace(SPLIT, symbol="WRONG"),)),
        dict(actions=(SPLIT, SPLIT)),
        dict(actions=(SPLIT, replace(BONUS, effective=EX))),
        dict(actions=(object(),)),
        dict(actions=(replace(SPLIT, effective=date(2023, 1, 26)),)),
        dict(actions=(replace(SPLIT, effective=None),)),
        dict(actions=(replace(SPLIT, kind="rights"),)),
        dict(actions=(replace(SPLIT, kind="dividend"),)),
        dict(actions=(replace(SPLIT, numerator=1),)),
        dict(actions=(replace(SPLIT, numerator=None),)),
        dict(actions=(replace(SPLIT, numerator=False),)),
        dict(actions=(replace(SPLIT, denominator=0),)),
        dict(actions=(replace(SPLIT, numerator=10**500),)),
        dict(actions=(replace(SPLIT, denominator=10**500),)),
    ],
)
def test_unusable_evidence(raw, change):
    with pytest.raises(ValueError):
        view(raw, replace(BOOK, **change))


@pytest.mark.parametrize(
    "stamp",
    [
        ASOF + timedelta(microseconds=1),
        ASOF.replace(tzinfo=None),
        datetime(2023, 1, 30, 15, 29, tzinfo=IST),
        pd.NaT,
        None,
    ],
)
def test_bad_availability(raw, stamp):
    with pytest.raises(ValueError):
        view(raw, stamp=stamp)


def test_exact_cutoff_utc(raw):
    pd.testing.assert_frame_equal(view(raw), view(raw, stamp=ASOF.astimezone(UTC)))


def test_gaps_and_invalid_start(raw):
    with pytest.raises(PanelError, match="missing"):
        view(raw.iloc[:-1])
    with pytest.raises(ValueError, match="begin"):
        view(raw, start=date(2023, 1, 21))
    raw.iloc[0, 4] = 0
    with pytest.raises(ValueError, match="zero-volume"):
        view(raw)


def test_example(capsys):
    cli = Path(__file__).resolve().parents[1] / "examples" / "check_adjustments.py"
    runpy.run_path(str(cli))["main"]()
    output = capsys.readouterr().out
    assert "-66.00%" in output and "+2.00%" in output and "HOLD" in output


def test_snapshot_inputs_are_replayable(raw):
    with pytest.raises(ValueError, match="coverage"):
        view(raw, replace(BOOK, actions=iter(BOOK.actions)))
    with pytest.raises(ValueError, match="index"):
        view(raw.reset_index())
    damaged = raw.copy()
    damaged.index = pd.MultiIndex.from_arrays(
        [pd.DatetimeIndex([None] * len(raw)), raw.index.get_level_values("symbol")],
        names=["date", "symbol"],
    )
    with pytest.raises(ValueError, match="scope"):
        view(damaged)


def test_muhurat_close_gate(raw):
    day = date(2023, 11, 12)
    frame = raw.iloc[:2].copy()
    frame.index = pd.MultiIndex.from_product(
        [pd.DatetimeIndex([day]), BOOK.symbols], names=["date", "symbol"]
    )
    book = replace(BOOK, start=day, end=day, actions=())
    close = datetime(2023, 11, 12, 19, 15, tzinfo=IST)
    with pytest.raises(ValueError, match="predates"):
        view(frame, book, close - timedelta(minutes=1), day, day)
    assert len(view(frame, book, close, day, day)) == 2


def test_whole_year_compare_with_forward_product():
    from fractions import Fraction
    from math import prod

    days = sessions(date(2023, 1, 1), date(2023, 12, 28))
    index = pd.MultiIndex.from_product([days, ["Z"]], names=["date", "symbol"])
    raw = pd.DataFrame([(12, 13, 11, 12, 99)] * len(days), index=index, columns=OHLCV)
    raw.attrs.update(is_synthetic=True, price_basis="raw", volume_basis="raw")
    known = datetime(2022, 12, 20, tzinfo=IST)
    dates = days[::21].date
    events = tuple(Action("Z", d, known, "bonus", 1, 3) for d in dates)
    book = Book("full-test", ("Z",), days[0].date(), days[-1].date(), known, events, True)
    out = view(raw, book, forecast_cutoff(book.end), book.end, book.start)
    for day, c, v in zip(days.date, out.close, out.volume, strict=True):
        factor = prod(Fraction(4, 3) for d in dates if d > day)
        assert c == pytest.approx(float(12 / factor))
        assert v == pytest.approx(float(99 * factor))
