"""Reproducible fictional bars for offline research and testing."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from horizon_five.data.regimes import SIDEWAYS, Regime, daily_parameters


def generate_ohlcv(
    sessions: int,
    *,
    seed: int = 42,
    regime: Regime = SIDEWAYS,
    switches: Mapping[int, Regime] | None = None,
) -> pd.DataFrame:
    """Generate one synthetic stock starting from a previous close of 100.

    Switches are one-based: {61: BEARISH} changes the first return after 60 bars.
    Dates are weekday labels, not exchange sessions. Keep the input schedule
    in the experiment configuration, outside the observable feature columns.
    """
    if type(sessions) is not int or sessions < 1:
        raise ValueError("sessions must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    drift, volatility = daily_parameters(sessions, regime, switches)
    rng = np.random.Generator(np.random.PCG64(seed))
    # Use the same five draws per session, even when regimes change.
    gap, intraday, upper, lower, activity = rng.standard_normal((sessions, 5)).T

    try:
        with np.errstate(over="raise", under="raise", invalid="raise"):
            # Independent shocks: 0.6**2 + 0.8**2 = 1. Place all drift intraday.
            overnight = 0.6 * volatility * gap
            log_returns = drift + (overnight + 0.8 * volatility * intraday)
            close = 100.0 * np.exp(np.cumsum(log_returns))
            previous_close = np.r_[100.0, close[:-1]]
            opening = previous_close * np.exp(overnight)

            # A noisier scenario also has wider wicks. Volume remains independent.
            wick = volatility / 3.0
            high = np.maximum(opening, close) * np.exp(wick * np.abs(upper))
            low = np.minimum(opening, close) * np.exp(-wick * np.abs(lower))
    except FloatingPointError as exc:
        raise ValueError("price outside numerical range; check regime and horizon") from exc

    volume = np.rint(100_000 * np.exp(0.4 * activity)).astype(np.int64)
    dates = pd.bdate_range("2020-01-01", periods=sessions, name="date")
    bars = pd.DataFrame(
        {"open": opening, "high": high, "low": low, "close": close, "volume": volume},
        index=dates,
    )
    bars.attrs["is_synthetic"] = True
    bars.attrs["seed"] = seed
    return bars
