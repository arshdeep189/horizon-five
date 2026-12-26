"""Test known relationships between paths instead of betting on a single outcome."""

import numpy as np
import pandas as pd
import pytest
from quantlens.indicators.engine import calculate_indicators

from horizon_five.data.regimes import BEARISH, BULLISH, HIGH_VOLATILITY, SIDEWAYS, Regime
from horizon_five.data.synthetic import generate_ohlcv


def log_moves(bars: pd.DataFrame) -> np.ndarray:
    return np.diff(np.log(np.r_[100.0, bars["close"]]))


def test_neutral_default_replays_phase_31() -> None:
    bars = generate_ohlcv(5)
    pd.testing.assert_frame_equal(bars, generate_ohlcv(5, regime=SIDEWAYS), check_exact=True)
    np.testing.assert_array_equal(bars["close"].round(2), [99.03, 98.03, 99.73, 99.40, 98.43])


def test_direction_changes_only_the_mean_of_matched_log_returns() -> None:
    neutral = log_moves(generate_ohlcv(252))
    for regime, shift in [(BULLISH, 0.0008), (BEARISH, -0.0008)]:
        moves = log_moves(generate_ohlcv(252, regime=regime))
        np.testing.assert_allclose(moves - neutral, shift, atol=1e-12, rtol=0)


def test_double_volatility_scales_shocks_but_preserves_volume() -> None:
    base = generate_ohlcv(252)
    noisy = generate_ohlcv(252, regime=HIGH_VOLATILITY)
    np.testing.assert_allclose(log_moves(noisy), 2 * log_moves(base), atol=1e-12, rtol=0)
    pd.testing.assert_series_equal(base["volume"], noisy["volume"])


def test_switch_cannot_rewrite_history_or_leak_into_features() -> None:
    before = generate_ohlcv(60, regime=BULLISH)
    after = generate_ohlcv(120, regime=BULLISH, switches={61: BEARISH})
    pd.testing.assert_frame_equal(before, after.iloc[:60], check_exact=True)
    assert list(after.columns) == ["open", "high", "low", "close", "volume"]
    pd.testing.assert_frame_equal(
        calculate_indicators(before), calculate_indicators(after).iloc[:60], check_exact=True
    )


def test_unsorted_switches_apply_to_exact_sessions_without_price_resets() -> None:
    up = Regime(0.01, 0)
    down = Regime(-0.01, 0)
    bars = generate_ohlcv(5, regime=up, switches={5: up, 2: down, 4: Regime(0, 0)})
    np.testing.assert_allclose(log_moves(bars), [0.01, -0.01, -0.01, 0, 0.01], atol=1e-12)
    np.testing.assert_allclose(bars["open"], np.r_[100, bars["close"].iloc[:-1]])


def test_custom_volatile_downtrend_has_valid_candles() -> None:
    bars = generate_ohlcv(252, regime=Regime(drift=-0.001, volatility=0.04))
    assert np.isfinite(bars.to_numpy()).all()
    assert (bars["low"] > 0).all()
    body = bars[["open", "close"]]
    assert (bars["low"] <= body.min(axis=1)).all()
    assert (bars["high"] >= body.max(axis=1)).all()


@pytest.mark.parametrize(
    ("drift", "volatility"),
    [(False, 0.01), (np.inf, 0.01), (0, np.nan), (0, -0.01), (0, "0.02")],
)
def test_invalid_parameters(drift: float, volatility: float) -> None:
    with pytest.raises(ValueError):
        Regime(drift, volatility)


@pytest.mark.parametrize("start", [1, 11, 2.5, True])
def test_invalid_switch_session(start: int) -> None:
    with pytest.raises(ValueError, match="switch session"):
        generate_ohlcv(10, switches={start: BULLISH})


@pytest.mark.parametrize("kwargs", [{"regime": "up"}, {"switches": []}, {"switches": {2: None}}])
def test_invalid_regime_types(kwargs: dict) -> None:
    with pytest.raises(TypeError):
        generate_ohlcv(10, **kwargs)


@pytest.mark.parametrize("drift", [-1000, 1000])
def test_unrepresentable_prices_raise_instead_of_returning_bad_bars(drift: float) -> None:
    with pytest.raises(ValueError, match="numerical range"):
        generate_ohlcv(10, regime=Regime(drift, 0))
