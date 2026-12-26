"""Offline checks for the QuantLens interfaces used by Horizon Five."""

import unittest
from importlib.metadata import version

import pandas as pd
from quantlens.indicators.engine import calculate_indicators
from quantlens.indicators.trend import sma


def synthetic_prices() -> pd.DataFrame:
    """Return 80 fictional sessions with both gains and losses."""
    dates = pd.bdate_range("2020-01-01", periods=80)
    close = pd.Series([100 + i // 3 + i % 5 for i in range(80)], index=dates, dtype=float)
    prices = pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1000}
    )
    prices.loc[dates[20], "volume"] = 2000
    return prices


class TestQuantLensIntegration(unittest.TestCase):
    def test_installed_version(self) -> None:
        self.assertEqual(version("quantlens"), "1.1.0")

    def test_sma_warmup_and_values(self) -> None:
        close = pd.Series([100.0, 102.0, 104.0, 106.0])
        result = sma(close, period=3)
        self.assertTrue(result.iloc[:2].isna().all())
        self.assertEqual(result.iloc[2:].tolist(), [102.0, 104.0])

    def test_engine_contract_and_relative_volume(self) -> None:
        prices = synthetic_prices()
        result = calculate_indicators(prices)
        pd.testing.assert_index_equal(result.index, prices.index)
        required = ["sma", "rsi", "atr", "rvol"]
        self.assertTrue(result[required].iloc[-1].notna().all())
        # Session 21 has twice the volume of each of the previous 20 sessions.
        self.assertAlmostEqual(result["rvol"].iloc[20], 2.0)

    def test_future_sessions_do_not_change_past_indicators(self) -> None:
        prices = synthetic_prices()
        first_60 = calculate_indicators(prices.iloc[:60].copy())
        all_80 = calculate_indicators(prices)
        pd.testing.assert_frame_equal(first_60, all_80.iloc[:60], check_exact=True)
