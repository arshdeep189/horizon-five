"""Timing, numerical controls and independent checks of five-session outcomes."""

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from quantlens.indicators.engine import calculate_indicators

from horizon_five.data.controls import (
    PLANTED_EFFECT,
    generate_control_market,
    high_volume_counts,
    reference_probability,
)
from horizon_five.data.market import generate_market

COMPARE = Path(__file__).resolve().parents[1] / "examples" / "compare_signals.py"


def test_null_replays_the_unchanged_market() -> None:
    original = generate_market(120)
    control = generate_control_market(120)
    pd.testing.assert_frame_equal(control.bars, original.bars, check_exact=True)
    pd.testing.assert_series_equal(control.benchmark, original.benchmark, check_exact=True)
    assert original.sectors == control.sectors


def test_no_effect_before_sixth_session() -> None:
    a = generate_control_market(5, effect=0.01)
    b = generate_market(5)
    pd.testing.assert_frame_equal(a.bars, b.bars, check_exact=True)


@pytest.mark.parametrize("effect", [0.006, -0.006])
def test_exact_lag_and_intraday_invariance_for_every_stock(effect: float) -> None:
    null = generate_control_market(90, seed=5)
    trial = generate_control_market(90, seed=5, effect=effect)
    pd.testing.assert_series_equal(trial.benchmark, null.benchmark, check_exact=True)
    pd.testing.assert_series_equal(trial.bars.volume, null.bars.volume, check_exact=True)
    assert list(trial.bars) == ["open", "high", "low", "close", "volume"]
    assert trial.bars.attrs == null.bars.attrs
    for ticker in trial.sectors:
        base = null.bars.xs(ticker, level="symbol")
        bars = trial.bars.xs(ticker, level="symbol")
        pd.testing.assert_frame_equal(base.iloc[:5], bars.iloc[:5], check_exact=True)
        gap = np.log(bars.open / bars.close.shift()) - np.log(base.open / base.close.shift())
        expected = np.where(base.volume.to_numpy()[:-5] > 100_000, effect, -effect)
        np.testing.assert_allclose(gap.iloc[5:], expected, atol=1e-13, rtol=0)
        for field in ["high", "low", "close"]:
            np.testing.assert_allclose(bars[field] / bars.open, base[field] / base.open, rtol=1e-13)
        assert np.isfinite(calculate_indicators(bars).iloc[-1]["rsi"])


def test_unseen_future_and_new_symbol_cannot_rewrite_features() -> None:
    short = generate_control_market(65, effect=0.006, universe={"TECH_A": "TECH"})
    long = generate_control_market(100, effect=0.006)
    earlier = long.bars.xs("TECH_A", level="symbol").iloc[:65]
    pd.testing.assert_frame_equal(
        earlier, short.bars.xs("TECH_A", level="symbol"), check_exact=True
    )
    pd.testing.assert_series_equal(
        high_volume_counts(short.bars.volume)["TECH_A"],
        high_volume_counts(long.bars.volume)["TECH_A"].iloc[:65],
        check_exact=True,
    )


def test_five_session_log_return_difference_matches_only_trailing_information() -> None:
    null = generate_control_market(100)
    planted = generate_control_market(100, effect=0.006)
    for symbol in planted.sectors:
        a = null.bars.xs(symbol, level="symbol")
        b = planted.bars.xs(symbol, level="symbol")
        # A separate scalar calculation uses only the five known volumes at t.
        for t in range(4, 95):
            count = sum(v > 100_000 for v in a.volume.iloc[t - 4 : t + 1])
            actual = np.log(b.close.iloc[t + 5] / b.close.iloc[t])
            baseline = np.log(a.close.iloc[t + 5] / a.close.iloc[t])
            assert actual - baseline == pytest.approx(0.006 * (2 * count - 5), abs=1e-13)


def test_threshold_ties_and_warmup_stay_with_each_stock() -> None:
    panel = generate_market(6, universe={"A": "X", "B": "X"})
    volume = panel.bars.volume.copy()
    volume[:] = np.array([100_000, 100_001] * 5 + [100_001, 99_999])
    k = high_volume_counts(volume)
    assert k.iloc[:4].isna().all().all()
    assert k.iloc[4:].values.tolist() == [[0, 5], [1, 4]]
    with pytest.raises(ValueError, match="complete"):
        high_volume_counts(volume.iloc[1:])


def test_reference_probabilities_are_symmetric_and_increasing() -> None:
    observed = [reference_probability(k, effect=PLANTED_EFFECT) for k in range(6)]
    np.testing.assert_allclose(
        observed, [0.1855, 0.2958, 0.4290, 0.5710, 0.7042, 0.8145], atol=5e-5
    )
    for k in range(6):
        assert reference_probability(k, effect=0) == 0.5
        assert reference_probability(k, effect=-0.006) == pytest.approx(1 - observed[k])


@pytest.mark.parametrize("count", [-1, 6, True, 2.5])
def test_invalid_count(count: int) -> None:
    with pytest.raises(ValueError, match="count"):
        reference_probability(count, effect=0.006)


@pytest.mark.parametrize("effect", [np.nan, np.inf, False, "0.006", 1.01])
def test_invalid_effect(effect: float) -> None:
    with pytest.raises(ValueError, match="effect"):
        generate_control_market(6, effect=effect)


def test_extreme_path_stops_instead_of_passing_infinite_prices(monkeypatch) -> None:
    market = generate_market(800, universe={"A": "X"})
    market.bars["volume"] = 110_000
    monkeypatch.setattr("horizon_five.data.controls.generate_market", lambda *a, **kw: market)
    with pytest.raises(ValueError, match="numerical range"):
        generate_control_market(800, effect=1.0)


def test_one_scored_date_and_empty_bins_in_the_diagnostic() -> None:
    compare = runpy.run_path(str(COMPARE))["compare"]
    result = compare(10, 42, 0.0)
    assert result.n.sum() == 6
    assert result["null"].equals(result.planted)
    assert result["null"].isna().equals(result.n == 0)
    with pytest.raises(ValueError, match="10 sessions"):
        compare(9, 42, 0.0)


def test_aggregated_diagnostic_follows_the_planted_rule() -> None:
    compare = runpy.run_path(str(COMPARE))["compare"]
    table = compare(2009, 42, 0.006, runs=2)
    assert table.n.sum() == 2 * 2_000 * 6
    # Fixed-seed regression checks, not significance tests on independent rows.
    assert table.planted.is_monotonic_increasing
    assert table.reversed.is_monotonic_decreasing
    np.testing.assert_allclose(table.planted, table.theory, atol=0.09)
    np.testing.assert_allclose(table["null"], 0.5, atol=0.09)
