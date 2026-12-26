"""Research invariants for the single-stock synthetic generator."""

import numpy as np
import pandas as pd
import pytest
from quantlens.indicators.engine import calculate_indicators

from horizon_five.data.synthetic import generate_ohlcv


def test_same_seed_replays_and_different_seed_changes_prices() -> None:
    first = generate_ohlcv(80, seed=42)
    pd.testing.assert_frame_equal(first, generate_ohlcv(80, seed=42), check_exact=True)
    assert not first["close"].equals(generate_ohlcv(80, seed=43)["close"])


def test_extending_history_preserves_every_earlier_bar() -> None:
    short = generate_ohlcv(60, seed=7)
    long = generate_ohlcv(80, seed=7)
    pd.testing.assert_frame_equal(short, long.iloc[:60], check_exact=True)


def test_valid_candles_and_metadata() -> None:
    bars = generate_ohlcv(252, seed=0)
    assert bars.attrs == {"is_synthetic": True, "seed": 0}
    assert bars.shape == (252, 5)
    assert list(bars) == ["open", "high", "low", "close", "volume"]
    assert bars.index.is_unique and bars.index.is_monotonic_increasing
    assert np.isfinite(bars.to_numpy()).all()
    assert (bars > 0).all().all()
    assert pd.api.types.is_integer_dtype(bars["volume"])
    body = bars[["open", "close"]]
    assert (bars["low"] <= body.min(axis=1)).all()
    assert (bars["high"] >= body.max(axis=1)).all()


def test_one_session_uses_the_reference_close() -> None:
    bar = generate_ohlcv(1, seed=42).iloc[0]
    # First two standard normal draws for PCG64 seed 42, rounded to 10 decimals.
    expected_open = 100 * np.exp(0.009 * 0.3047170798)
    expected_close = expected_open * np.exp(0.012 * -1.0399841062)
    assert bar["open"] == pytest.approx(expected_open, rel=1e-10)
    assert bar["close"] == pytest.approx(expected_close, rel=1e-10)


def test_quantlens_accepts_synthetic_history() -> None:
    bars = generate_ohlcv(80)
    indicators = calculate_indicators(bars)
    pd.testing.assert_index_equal(indicators.index, bars.index)
    assert np.isfinite(indicators[["sma", "rsi", "atr", "rvol"]].iloc[-1]).all()


@pytest.mark.parametrize("sessions", [0, -1, 1.5, True])
def test_invalid_session_count(sessions: object) -> None:
    with pytest.raises(ValueError, match="sessions"):
        generate_ohlcv(sessions)


@pytest.mark.parametrize("seed", [-1, 1.5, False])
def test_invalid_seed(seed: object) -> None:
    with pytest.raises(ValueError, match="seed"):
        generate_ohlcv(5, seed=seed)
