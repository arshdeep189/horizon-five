"""Contract tests for raw OHLCV, independent session coverage and the consumer boundary."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from quantlens.data.candles import parse_daily_candles

from horizon_five.data.controls import generate_control_market
from horizon_five.data.market import generate_market
from horizon_five.data.synthetic import synthetic_sessions
from horizon_five.data.validation import PanelError, PanelSummary, validate_panel

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
# Specify the calendar independently of the fixture under test.
DATES = pd.bdate_range("2020-01-01", periods=8, name="date")
SYMBOLS = ("B", "A")
KEY = (DATES[5], "A")


@pytest.fixture
def bars() -> pd.DataFrame:
    return generate_market(8, universe={"A": "S", "B": "T"}).bars


def check(bars: pd.DataFrame) -> PanelSummary:
    return validate_panel(bars, sessions=DATES, symbols=SYMBOLS)


@pytest.mark.parametrize("effect", [0.0, 0.006, -0.006])
def test_clean_controls_are_unchanged(effect: float) -> None:
    frame = generate_control_market(8, effect=effect, universe={"B": "T", "A": "S"}).bars
    before = frame.copy(deep=True)
    assert check(frame) == PanelSummary(16, 8, 2, 0)
    pd.testing.assert_frame_equal(frame, before, check_exact=True)
    assert frame.attrs == before.attrs


def test_quantlens_parser_with_special_weekend_and_holiday_gap() -> None:
    # Fictional schedule. Two UTC instants map to the intended local session dates.
    frame = parse_daily_candles(
        [
            ["2024-01-08T18:30:00Z", 101, 101, 101, 101, 0, 0],
            ["2024-01-05T18:30:00Z", 100, 104, 99, 102, 3, 0],
        ]
    )
    panel = frame.assign(symbol="X").set_index("symbol", append=True)
    schedule = pd.DatetimeIndex(["2024-01-06", "2024-01-09"])
    summary = validate_panel(panel, sessions=schedule, symbols=["X"])
    assert summary == PanelSummary(2, 2, 1, 1)


@pytest.mark.parametrize("n", [0, True, 2.5])
def test_invalid_synthetic_schedule(n: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        synthetic_sessions(n)


@pytest.mark.parametrize(
    "calendar,code",
    [
        (DATES[:0], "calendar"),
        (DATES[::-1], "calendar"),
        (DATES.insert(0, DATES[0]), "calendar"),
        (DATES.tz_localize("UTC"), "date"),
        (DATES + pd.Timedelta(minutes=1), "date"),
        (DATES.insert(0, pd.NaT), "date"),
        (pd.RangeIndex(8), "date"),
    ],
)
def test_invalid_reference_calendar(bars, calendar, code) -> None:
    with pytest.raises(PanelError) as caught:
        validate_panel(bars, sessions=calendar, symbols=SYMBOLS)
    assert caught.value.code == code


@pytest.mark.parametrize("symbols", [[], ["A", "A"], "AB", [" A"], [""], [None], [1]])
def test_invalid_universe(bars, symbols) -> None:
    with pytest.raises(PanelError, match="universe|symbol"):
        validate_panel(bars, sessions=DATES, symbols=symbols)


def test_exact_schema_and_index(bars) -> None:
    for invalid in (
        bars.drop(columns="open"),
        bars.assign(label=1),
        bars.iloc[:, ::-1],
        pd.concat([bars, bars[["volume"]]], axis=1),
        None,
    ):
        with pytest.raises(PanelError, match="schema"):
            check(invalid)
    with pytest.raises(PanelError, match="index"):
        check(bars.reset_index(drop=True))
    with pytest.raises(PanelError, match="index"):
        check(bars.swaplevel())


def test_bad_keys_are_not_normalized_or_sorted_silently(bars) -> None:
    with pytest.raises(PanelError, match="order"):
        check(bars.iloc[::-1])
    with pytest.raises(PanelError, match="symbol"):
        check(bars.rename(index={"A": "A "}, level="symbol"))
    for date in (pd.NaT, DATES[0] + pd.Timedelta(seconds=1)):
        with pytest.raises(PanelError, match="date"):
            check(bars.rename(index={DATES[0]: date}, level="date"))
    with pytest.raises(PanelError, match="date"):
        check(bars.tz_localize("Asia/Kolkata", level="date"))


def test_duplicate_hides_missing_row_even_when_size_matches(bars) -> None:
    broken = pd.concat([bars.drop(index=KEY), bars.loc[[(DATES[0], "A")]]]).sort_index()
    assert len(broken) == len(bars)
    with pytest.raises(PanelError, match=r"duplicate.*2020-01-01 / A"):
        check(broken)


def test_detect_absent_rows_dates_and_whole_symbols(bars) -> None:
    for incomplete, count in (
        (bars.drop(index=KEY), 1),
        (bars.drop(index=DATES[5], level="date"), 2),
        (bars.drop(index="A", level="symbol"), 8),
        (bars.iloc[:0], 16),
    ):
        with pytest.raises(PanelError, match=rf"missing.*{count} affected"):
            check(incomplete)


def test_unexpected_keys_cannot_replace_expected_ones(bars) -> None:
    weekend = pd.Timestamp("2020-01-04")
    wrong_day = bars.rename(index={DATES[2]: weekend}, level="date").sort_index()
    with pytest.raises(PanelError, match=r"unexpected.*2020-01-04 / A"):
        check(wrong_day)
    with pytest.raises(PanelError, match="unexpected"):
        check(bars.rename(index={"B": "C"}, level="symbol"))


@pytest.mark.parametrize("field", ["open", "high", "low", "close"])
def test_prices_are_finite_and_positive(bars, field) -> None:
    for value in (0.0, -1.0, np.nan, np.inf, -np.inf):
        bars.at[KEY, field] = value
        rule = "price" if np.isfinite(value) else "nonfinite"
        with pytest.raises(PanelError, match=rf"{rule}.*2020-01-08 / A"):
            check(bars)


@pytest.mark.parametrize("field,value", [("high", 99), ("low", 101), ("open", 103), ("close", 97)])
def test_candle_must_enclose_open_and_close(bars, field, value) -> None:
    bars.loc[KEY, ["open", "high", "low", "close"]] = [100, 102, 98, 100]
    bars.at[KEY, field] = value
    with pytest.raises(PanelError, match="range"):
        check(bars)


def test_zero_volume_is_reported_and_negative_volume_fails(bars) -> None:
    bars.at[KEY, "volume"] = 0
    assert check(bars).zero_volume_rows == 1
    bars.at[KEY, "volume"] = -1
    with pytest.raises(PanelError, match="volume"):
        check(bars)
    assert bars.at[KEY, "volume"] == -1


@pytest.mark.parametrize(
    "field,dtype", [("open", bool), ("high", complex), ("volume", str), ("close", object)]
)
def test_no_implicit_numeric_conversion(bars, field, dtype) -> None:
    with pytest.raises(PanelError, match="dtype"):
        check(bars.astype({field: dtype}))


def test_reject_fractional_raw_volume_and_pandas_missing_values(bars) -> None:
    fractional = bars.astype({"volume": float})
    fractional.at[KEY, "volume"] = 1.5
    with pytest.raises(PanelError, match="volume_dtype"):
        check(fractional)
    nullable = bars.astype({"volume": "Int64", "close": "Float64"})
    assert check(nullable) == check(bars)
    for field in ("volume", "close"):
        missing = nullable.copy()
        missing.at[KEY, field] = pd.NA
        with pytest.raises(PanelError, match="nonfinite"):
            check(missing)


def test_corruption_demo_and_missing_endpoint(capsys) -> None:
    runpy.run_path(str(EXAMPLES / "check_data_quality.py"), run_name="__main__")
    output = capsys.readouterr().out
    assert output.count("REJECT [") == 10
    assert "2020-01-08  -0.24%" in output
    assert "2020-01-09  +0.75%" in output
    assert "UNKNOWN" in output


def test_signal_comparison_stops_if_an_entire_session_is_missing(monkeypatch) -> None:
    compare = runpy.run_path(str(EXAMPLES / "compare_signals.py"))["compare"]
    market = generate_market(12)
    market.bars = market.bars.drop(index=DATES[5], level="date")
    monkeypatch.setitem(compare.__globals__, "generate_control_market", lambda *a, **kw: market)
    with pytest.raises(PanelError, match="missing.*6 affected"):
        compare(12, 42, 0.006)
