"""NSE cash session regression cases, independent of provider observations."""

from datetime import date, datetime, time

import pandas as pd
import pytest

from horizon_five.data.calendar import (
    IST,
    audit_sessions,
    fifth_session,
    forecast_cutoff,
    session_close,
    sessions,
)
from horizon_five.data.history import january_sessions

START, END = date(2023, 1, 1), date(2023, 12, 31)


def test_pilot_and_whole_year():
    actual = sessions(START, END)
    assert len(actual) == 246 and actual.is_unique and actual.is_monotonic_increasing
    assert actual[actual.month == 1].equals(january_sessions())
    assert list(actual[actual.day_of_week >= 5].date) == [date(2023, 11, 12)]
    assert sessions(date(2023, 6, 27), date(2023, 6, 30)).day.tolist() == [27, 28, 30]
    assert sessions(date(2023, 11, 10), date(2023, 11, 15)).day.tolist() == [10, 12, 13, 15]


@pytest.mark.parametrize(
    ("day", "end"),
    [
        ("2023-01-20", "2023-01-30"),
        ("2023-03-29", "2023-04-10"),
        ("2023-06-22", "2023-06-30"),
        ("2023-11-06", "2023-11-12"),
        ("2023-11-10", "2023-11-17"),
        ("2023-12-21", "2023-12-29"),
    ],
)
def test_fixed_horizons(day, end):
    assert fifth_session(date.fromisoformat(day)) == date.fromisoformat(end)


def test_special_session_clock():
    special = date(2023, 11, 12)
    assert forecast_cutoff(date(2023, 11, 10)) == datetime(2023, 11, 12, 8, 30, tzinfo=IST)
    assert session_close(special).time() == time(19, 15)
    assert session_close(date(2023, 11, 13)).time() == time(15, 30)
    assert forecast_cutoff(special) == datetime(2023, 11, 13, 8, 30, tzinfo=IST)


def test_year_boundary_is_unknown():
    assert fifth_session(date(2023, 12, 22)) is None
    with pytest.raises(ValueError, match="outside"):
        forecast_cutoff(date(2023, 12, 29))


@pytest.mark.parametrize(
    "bad", [START, END, date(2023, 1, 26), date(2023, 6, 29), date(2024, 1, 1), None]
)
def test_non_session(bad):
    with pytest.raises(ValueError):
        fifth_session(bad)


@pytest.mark.parametrize(
    ("a", "b"), [(END, START), (START, date(2024, 1, 1)), (datetime(2023, 1, 2), END)]
)
def test_invalid_scope(a, b):
    with pytest.raises(ValueError):
        sessions(a, b)


def test_equal_counts_can_hide_missing_bar():
    days = january_sessions()
    altered = days.drop(pd.Timestamp("2023-01-30")).union(pd.DatetimeIndex(["2023-01-26"]))
    assert len(altered) == len(days)
    report = audit_sessions(altered, start=START, end=date(2023, 1, 31))
    assert report.unexpected == (date(2023, 1, 26),)
    assert report.missing == (fifth_session(date(2023, 1, 20)),)


def test_full_suspension_never_extends_horizon():
    endpoint = date(2023, 1, 30)
    observed = january_sessions().drop(pd.Timestamp(endpoint))
    report = audit_sessions(observed, start=START, end=date(2023, 1, 31), suspended=(endpoint,))
    assert report.suspended == (fifth_session(date(2023, 1, 20)),)
    assert not report.missing and observed[-1].day == 31


@pytest.mark.parametrize("bad", [date(2023, 1, 26), date(2023, 1, 30), "2023-01-26"])
def test_inconsistent_suspension(bad):
    with pytest.raises(ValueError, match="Suspension"):
        audit_sessions(january_sessions(), start=START, end=END, suspended=(bad,))


@pytest.mark.parametrize(
    "days",
    [
        pd.Index([1]),
        pd.DatetimeIndex([None]),
        january_sessions()[::-1],
        january_sessions().tz_localize("UTC"),
        january_sessions() + pd.Timedelta(hours=1),
        january_sessions().repeat(2),
    ],
)
def test_bad_observation_dates(days):
    with pytest.raises(ValueError, match="distinct"):
        audit_sessions(days, start=START, end=END)
