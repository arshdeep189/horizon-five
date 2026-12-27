"""The same simulated history must be available in separate inclusive requests."""

from datetime import date, datetime

import pandas as pd
import pytest

from horizon_five.data.controls import PLANTED_EFFECT, generate_control_market
from horizon_five.data.providers import SyntheticProvider
from horizon_five.data.synthetic import synthetic_sessions
from horizon_five.data.validation import validate_panel

START = date(2020, 1, 1)
END = date(2020, 1, 31)
TICKERS = ("TECH_A", "AUTO_B")


@pytest.mark.parametrize("effect", [0.0, PLANTED_EFFECT, -PLANTED_EFFECT])
def test_subsets_dates_and_overlapping_requests_match(effect: float) -> None:
    source = SyntheticProvider(seed=17, effect=effect)
    full = source.fetch(symbols=TICKERS, start=START, end=END)
    validate_panel(full, sessions=synthetic_sessions(23), symbols=TICKERS)
    assert full.attrs == {"source": "horizon-five.synthetic", "seed": 17, "is_synthetic": True}
    all_stocks = generate_control_market(23, seed=17, effect=effect).bars
    expected = all_stocks.loc[all_stocks.index.get_level_values("symbol").isin(TICKERS)]
    pd.testing.assert_frame_equal(full, expected, check_exact=True)
    partial = source.fetch(symbols=("TECH_A",), start=date(2020, 1, 8), end=date(2020, 1, 14))
    dates = partial.index.get_level_values("date")
    assert len(partial) == 5
    assert (dates[0].date(), dates[-1].date()) == (date(2020, 1, 8), date(2020, 1, 14))
    pd.testing.assert_frame_equal(partial, full.loc[partial.index], check_exact=True)


def test_no_bars_in_weekend_only_window() -> None:
    result = SyntheticProvider().fetch(
        symbols=TICKERS, start=date(2020, 1, 4), end=date(2020, 1, 5)
    )
    assert result.empty
    assert result.attrs["is_synthetic"] is True


@pytest.mark.parametrize("symbols", [(), "TECH_A", ("REAL",), ("AUTO_B", "AUTO_B")])
def test_invalid_symbols(symbols) -> None:
    with pytest.raises(ValueError, match="symbol"):
        SyntheticProvider().fetch(symbols=symbols, start=START, end=END)


@pytest.mark.parametrize(
    "start,end",
    [
        (END, START),
        (date(2019, 12, 31), END),
        (datetime(2020, 1, 1, 9, 15), END),
        (START, "2020-01-06"),
    ],
)
def test_invalid_date_range(start, end) -> None:
    with pytest.raises(ValueError, match="inclusive dates"):
        SyntheticProvider().fetch(symbols=TICKERS, start=start, end=end)
