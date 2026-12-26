"""Invariants and independent calculations for a synthetic equity panel."""

import numpy as np
import pandas as pd
import pytest
from quantlens.indicators.engine import calculate_indicators

from horizon_five.data.market import BENCHMARK, DEFAULT_UNIVERSE, FactorShares, generate_market
from horizon_five.data.regimes import BEARISH, HIGH_VOLATILITY, Regime


def test_panel_is_sorted_aligned_and_accepted_by_quantlens() -> None:
    market = generate_market(100)
    assert market.bars.shape == (600, 5)
    assert list(market.bars.columns) == ["open", "high", "low", "close", "volume"]
    assert market.bars.index.names == ["date", "symbol"]
    assert market.bars.index.is_unique and market.bars.index.is_monotonic_increasing
    assert market.bars.attrs == market.benchmark.attrs == {"is_synthetic": True, "seed": 42}
    assert BENCHMARK not in market.sectors
    assert np.isfinite(market.bars.to_numpy()).all() and (market.bars > 0).all().all()
    assert pd.api.types.is_integer_dtype(market.bars["volume"])
    for symbol in market.sectors:
        bars = market.bars.xs(symbol, level="symbol")
        pd.testing.assert_index_equal(bars.index, market.benchmark.index)
        body = bars[["open", "close"]]
        assert (bars.low <= body.min(axis=1)).all()
        assert (bars.high >= body.max(axis=1)).all()
        assert calculate_indicators(bars)["rsi"].iloc[-1] >= 0


def test_returns_use_adjacent_dates_within_the_same_stock() -> None:
    market = generate_market(10, seed=33)
    moves = market.log_returns()
    assert moves.shape == (9, 7)
    for symbol in market.sectors:
        closes = market.bars.xs(symbol, level="symbol").close
        np.testing.assert_allclose(moves[symbol], np.log(closes / closes.shift()).iloc[1:])
    np.testing.assert_allclose(moves[BENCHMARK], np.diff(np.log(market.benchmark)))


def test_replay_and_order_independence() -> None:
    base = generate_market(70, seed=11)
    reverse = generate_market(70, seed=11, universe=dict(reversed(DEFAULT_UNIVERSE.items())))
    pd.testing.assert_frame_equal(base.bars, reverse.bars, check_exact=True)
    pd.testing.assert_series_equal(base.benchmark, reverse.benchmark, check_exact=True)
    assert not base.bars.equals(generate_market(70, seed=12).bars)


def test_new_symbol_and_new_sector_cannot_change_existing_history() -> None:
    base = generate_market(99)
    expanded = generate_market(99, universe={**DEFAULT_UNIVERSE, "AAA": "NEW", "BBB": "TECH"})
    existing = expanded.bars.drop(["AAA", "BBB"], level="symbol")
    pd.testing.assert_frame_equal(base.bars, existing, check_exact=True)
    pd.testing.assert_series_equal(base.benchmark, expanded.benchmark, check_exact=True)


def test_future_regime_is_invisible_to_previous_dates() -> None:
    short = generate_market(60, regime=BEARISH)
    long = generate_market(130, regime=BEARISH, switches={61: HIGH_VOLATILITY})
    pd.testing.assert_frame_equal(short.bars, long.bars.iloc[: 60 * 6], check_exact=True)
    pd.testing.assert_series_equal(short.benchmark, long.benchmark.iloc[:60], check_exact=True)
    assert not long.benchmark.equals(generate_market(130, regime=BEARISH).benchmark)


def test_market_only_risk_gives_identical_stock_returns() -> None:
    moves = generate_market(80, shares=FactorShares(1, 0)).log_returns()
    for symbol in DEFAULT_UNIVERSE:
        np.testing.assert_allclose(moves[symbol], 1.5 * moves[BENCHMARK], atol=1e-13)


def test_sector_only_risk_matches_peers_but_not_other_sectors() -> None:
    moves = generate_market(80, shares=FactorShares(0, 1)).log_returns()
    np.testing.assert_array_equal(moves["TECH_A"], moves["TECH_B"])
    assert not moves["TECH_A"].equals(moves["BANK_A"])


def test_decomposition_reconstructs_each_stock_return() -> None:
    # Replay the three pure sources with identical seeds, then combine by hand.
    pure = [
        generate_market(120, shares=FactorShares(m, s)).log_returns()
        for m, s in [(1, 0), (0, 1), (0, 0)]
    ]
    mixed = generate_market(120).log_returns()
    for symbol in DEFAULT_UNIVERSE:
        m, s, e = (frame[symbol] for frame in pure)
        expected = 0.6 * m + 0.5 * s + np.sqrt(0.39) * e
        np.testing.assert_allclose(mixed[symbol], expected, atol=1e-13, rtol=0)


def test_zero_volatility_has_no_defined_return_correlation() -> None:
    moves = generate_market(20, regime=Regime(0, 0)).log_returns()
    assert (moves == 0).all().all()
    assert moves.corr().isna().all().all()


@pytest.mark.parametrize("market,sector", [(0.36, 0.25), (0, 0), (0.09, 0.55)])
def test_long_run_return_correlations_and_volatilities(market: float, sector: float) -> None:
    panel = generate_market(
        10_001,
        seed=17,
        universe={"A": "X", "B": "X", "C": "Y"},
        shares=FactorShares(market, sector),
    )
    returns = panel.log_returns()
    corr = returns.corr()
    # At n=10,000 independent return dates, sampling error in correlations is
    # about 0.01 or less. These are fixed-seed regression tolerances, not CIs.
    assert corr.at["A", "B"] == pytest.approx(market + sector, abs=0.05)
    assert corr.at["A", "C"] == pytest.approx(market, abs=0.05)
    assert corr.at["A", BENCHMARK] == pytest.approx(np.sqrt(market), abs=0.05)
    np.testing.assert_allclose(returns.std(), [0.015, 0.015, 0.015, 0.010], rtol=0.05)


@pytest.mark.parametrize(
    "market,sector", [(-0.1, 0), (0.8, 0.3), (0, np.nan), (True, 0), (0, np.inf), (2, 0)]
)
def test_invalid_variance_shares(market: float, sector: float) -> None:
    with pytest.raises(ValueError):
        FactorShares(market, sector)


@pytest.mark.parametrize(
    "universe", [{}, [], {"": "IT"}, {"A": " "}, {1: "IT"}, {"A": "IT "}, {"market": "X"}]
)
def test_invalid_universe(universe: dict) -> None:
    with pytest.raises(ValueError):
        generate_market(10, universe=universe)


def test_wrong_shares_type() -> None:
    with pytest.raises(TypeError, match="FactorShares"):
        generate_market(10, shares=None)
