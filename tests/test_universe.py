"""Frozen candidate rules, temporal integrity and exact liquidity boundaries."""

from dataclasses import replace
from datetime import date, timedelta

import pandas as pd
import pytest

from horizon_five.data.adjustments import Action, Book
from horizon_five.data.calendar import forecast_cutoff, sessions
from horizon_five.data.universe import (
    CANDIDATES,
    GROUPS,
    MIN_INR,
    POLICY_ID,
    WINDOW,
    screen_synthetic,
)
from horizon_five.data.upstox import PILOT_SYMBOLS
from horizon_five.data.validation import OHLCV

DAYS = sessions(date(2023, 1, 1), date(2023, 5, 31))
TODAY = DAYS[60].date()
STAMP = forecast_cutoff(TODAY)
BOOK = Book("test", ("A",), DAYS[0].date(), TODAY, STAMP, (), complete=True)


def test_design_lock():
    assert POLICY_ID == "0a4a7bc48db988fb49ba1e9daf97276a208441ae4b5a84de2609abff560505db"
    assert len(CANDIDATES) == len(set(CANDIDATES)) == 12
    assert len(GROUPS) == 6 and all(len(pair) == 2 for pair in GROUPS.values())
    assert set(PILOT_SYMBOLS).issubset(CANDIDATES)
    assert "M&M" in CANDIDATES and "NIFTY 50" not in CANDIDATES
    assert (WINDOW, MIN_INR) == (60, 100_000_000)
    with pytest.raises(TypeError):
        GROUPS["banking"] = ()


@pytest.fixture
def case():
    keys = pd.MultiIndex.from_product([DAYS, ["A", "B"]], names=["date", "symbol"])
    raw = pd.DataFrame([(100, 101, 99, 100, 1_000_000)] * len(keys), index=keys, columns=OHLCV)
    raw.attrs.update(is_synthetic=True, price_basis="raw", volume_basis="raw")
    return dict(
        bars=raw,
        day=TODAY,
        symbol="A",
        book=BOOK,
        available_at=STAMP,
        identities=pd.Series("id", index=DAYS, name="A"),
    )


@pytest.mark.parametrize(
    ("volume", "status"),
    [(999999, "EXCLUDE"), (1000000, "ELIGIBLE"), (1000001, "ELIGIBLE"), (10**18, "ELIGIBLE")],
)
def test_exact_threshold_and_large_products(case, volume, status):
    case["bars"]["volume"] = volume
    result = screen_synthetic(**case)
    assert result.status == status
    assert result.median_inr == 100 * volume
    assert "median_inr" not in repr(result)


def test_even_median_includes_today_and_excludes_61st(case):
    data = case["bars"]
    data.loc[(DAYS[1:31], "A"), "volume"] = 900000
    data.loc[(DAYS[31:61], "A"), "volume"] = 1100000
    data.loc[(DAYS[0], "A"), "volume"] = 1
    assert screen_synthetic(**case).median_inr == MIN_INR
    data.loc[(DAYS[60], "A"), "volume"] = 1
    assert screen_synthetic(**case).median_inr == 90_000_000


def test_future_and_unrelated_rows_cannot_change_decision(case):
    expected = screen_synthetic(**case)
    data = case["bars"]
    data.loc[(slice(None), "B"), "volume"] = -1
    data.loc[(DAYS[61:], "A"), "volume"] = -1
    case["identities"].iloc[61:] = "changed"
    assert screen_synthetic(**case) == expected
    case["bars"] = data.loc[: pd.Timestamp(TODAY)]
    assert screen_synthetic(**case) == expected


def test_restatement_and_fractional_volume(case):
    data = case["bars"]
    data["volume"] = 1_000_001
    bonus = Action("A", DAYS[40].date(), STAMP, "bonus", 1, 2)
    assert screen_synthetic(**case) == screen_synthetic(
        **(case | dict(book=replace(BOOK, actions=(bonus,))))
    )


@pytest.mark.parametrize("symbol", ["", " A", "TCS", "m&m", "NIFTY 50", "MARKET"])
def test_deny_reserved_names(case, symbol):
    with pytest.raises(ValueError):
        screen_synthetic(**(case | dict(symbol=symbol)))


@pytest.mark.parametrize("value", [False, None, 1])
def test_never_pass_private_data(case, value):
    case["bars"].attrs["is_synthetic"] = value
    with pytest.raises(ValueError):
        screen_synthetic(**case)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(book=replace(BOOK, symbols=("B",))), "BOOK_MISMATCH"),
        (dict(book=replace(BOOK, complete=False)), "UNVERIFIED_INPUT"),
        (dict(available_at=STAMP + timedelta(seconds=1)), "UNVERIFIED_INPUT"),
        (dict(day=DAYS[58].date()), "SHORT_HISTORY"),
        (dict(day=date(2023, 1, 26)), "NO_FORECAST_CLOCK"),
        (dict(day=date(2023, 12, 29)), "NO_FORECAST_CLOCK"),
        (dict(identities=pd.Series(["id"])), "IDENTITY_UNKNOWN"),
        (dict(identities=pd.Series("x", index=DAYS, name="B")), "IDENTITY_UNKNOWN"),
        (dict(bars=pd.DataFrame()), "INVALID_INDEX"),
    ],
)
def test_holds(case, change, reason):
    if "bars" in change:
        change["bars"].attrs["is_synthetic"] = True
    result = screen_synthetic(**(case | change))
    assert result.status == "HOLD" and result.median_inr is None and result.reasons == (reason,)


@pytest.mark.parametrize(
    ("value", "reason"),
    [(" ", "IDENTITY_UNKNOWN"), (None, "IDENTITY_UNKNOWN"), ("different", "IDENTITY_CHANGE")],
)
def test_identifier_continuity(case, value, reason):
    case["identities"].iloc[33] = value
    assert screen_synthetic(**case).reasons == (reason,)


@pytest.mark.parametrize("column", ["price_basis", "volume_basis"])
def test_unit_verification(case, column):
    case["bars"].attrs[column] = "unverified"
    assert screen_synthetic(**case).status == "HOLD"


def test_no_backfill_for_gap_or_empty_session(case):
    case["bars"].loc[(DAYS[10], "A"), "volume"] = 0
    assert screen_synthetic(**case).status == "HOLD"
    case["bars"] = case["bars"].drop(index=(DAYS[10], "A"))
    assert screen_synthetic(**case).reasons == ("PANEL_MISSING",)
