"""Reproducible fictional bars for offline research and testing."""

import numpy as np
import pandas as pd


def generate_ohlcv(sessions: int, *, seed: int = 42) -> pd.DataFrame:
    """Generate one fictional stock with independent, zero-mean daily log returns.

    The previous close before the first row is 100. Dates are weekday labels,
    not a historical exchange calendar. Reuse the seed and NumPy version to replay.
    """
    if type(sessions) is not int or sessions < 1:
        raise ValueError("sessions must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    rng = np.random.Generator(np.random.PCG64(seed))
    # Each row consumes five draws. Appending sessions preserves all earlier rows.
    gap, intraday, upper, lower, activity = rng.standard_normal((sessions, 5)).T

    # Independent 0.9% overnight and 1.2% intraday shocks give 1.5% daily volatility.
    overnight = 0.009 * gap
    log_returns = overnight + 0.012 * intraday
    close = 100.0 * np.exp(np.cumsum(log_returns))
    previous_close = np.r_[100.0, close[:-1]]
    opening = previous_close * np.exp(overnight)

    # Wicks extend beyond the candle body. Volume is an independent share count.
    high = np.maximum(opening, close) * np.exp(0.005 * np.abs(upper))
    low = np.minimum(opening, close) * np.exp(-0.005 * np.abs(lower))
    volume = np.rint(100_000 * np.exp(0.4 * activity)).astype(np.int64)

    dates = pd.bdate_range("2020-01-01", periods=sessions, name="date")
    bars = pd.DataFrame(
        {"open": opening, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )
    bars.attrs["is_synthetic"] = True
    bars.attrs["seed"] = seed
    return bars
