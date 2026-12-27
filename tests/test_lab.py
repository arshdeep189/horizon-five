"""Synthetic ML controls, exact horizon, causality and out-of-sample checks."""

from dataclasses import dataclass
from datetime import date
from math import log

import numpy as np
import pandas as pd
import pytest

from horizon_five.data.controls import PLANTED_EFFECT, reference_probability
from horizon_five.data.providers import SyntheticProvider
from horizon_five.data.synthetic import synthetic_sessions
from horizon_five.data.validation import PanelError
from horizon_five.lab import SYMBOLS, fit, observations, run_trial, score, split


@dataclass
class MemoryProvider:
    """Supply a controlled panel in place of the generator."""

    bars: pd.DataFrame

    def fetch(self, *, symbols: tuple[str, ...], start: date, end: date) -> pd.DataFrame:
        return self.bars.copy()


@pytest.fixture
def sessions() -> pd.DatetimeIndex:
    return synthetic_sessions(120)


@pytest.fixture
def bars(sessions) -> pd.DataFrame:
    return SyntheticProvider(effect=PLANTED_EFFECT).fetch(
        symbols=SYMBOLS, start=sessions[0].date(), end=sessions[-1].date()
    )


def test_provider_boundary_rejects_unmarked_or_incomplete_data(bars, sessions) -> None:
    with pytest.raises(ValueError, match="ten"):
        observations(SyntheticProvider(), sessions[:9])
    for attrs in ({}, {"is_synthetic": False}, {"is_synthetic": "true"}):
        untrusted = bars.copy()
        untrusted.attrs = attrs
        with pytest.raises(ValueError, match="explicitly synthetic"):
            observations(MemoryProvider(untrusted), sessions)
    missing = bars.drop(index=sessions[10], level="date")
    with pytest.raises(PanelError, match="missing"):
        observations(MemoryProvider(missing), sessions)


def test_mature_examples_match_scalar_reference_by_stock(bars, sessions) -> None:
    rows = observations(MemoryProvider(bars), sessions)
    assert rows.shape == (111 * 6, 3)
    assert rows.index.is_unique
    for symbol in SYMBOLS:
        stock = bars.xs(symbol, level="symbol")
        part = rows.xs(symbol, level="symbol")
        assert part.index.equals(sessions[4:-5])
        for t in (4, 17, 114):
            row = part.loc[sessions[t]]
            count = sum(v > 100_000 for v in stock.volume.iloc[t - 4 : t + 1])
            assert row.high_days == count
            assert row.up == int(stock.close.iloc[t + 5] > stock.close.iloc[t])
            assert row.label_end == sessions[t + 5]


def test_tied_close_is_class_zero_and_no_tail_is_fabricated(bars, sessions) -> None:
    bars.loc[:, ["open", "high", "low", "close"]] = 100.0
    rows = observations(MemoryProvider(bars), sessions)
    assert (rows.up == 0).all()
    assert rows.label_end.max() == sessions[-1]
    with pytest.raises(ValueError, match="both outcome classes"):
        fit(rows)


def test_split_purges_all_symbols_on_the_same_five_dates(bars, sessions) -> None:
    rows = observations(MemoryProvider(bars), sessions)
    train, test = split(rows, sessions[80])
    assert train.label_end.max() == sessions[79]
    assert train.index.get_level_values("date").max() == sessions[74]
    assert test.index.get_level_values("date").min() == sessions[80]
    excluded = rows.index.difference(train.index.union(test.index))
    assert len(excluded) == 30
    assert set(excluded.get_level_values("date")) == set(sessions[75:80])
    for boundary in (sessions[0], sessions[-1]):
        with pytest.raises(ValueError, match="mature training"):
            split(rows, boundary)
    frozen = fit(train)
    with pytest.raises(ValueError, match="endpoint"):
        score(frozen, rows.loc[sessions[79] :])


def test_altering_test_prices_and_volume_cannot_change_the_fit(bars, sessions) -> None:
    before = observations(MemoryProvider(bars), sessions)
    cutoff = sessions[80]
    later = bars.index.get_level_values("date") >= cutoff
    bars.loc[later, ["open", "high", "low", "close"]] *= 2.0
    bars.loc[later, "volume"] = 0
    after = observations(MemoryProvider(bars), sessions)
    a, a_test = split(before, cutoff)
    b, b_test = split(after, cutoff)
    assert not a_test.high_days.equals(b_test.high_days)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert fit(a) == fit(b)


def test_future_bars_can_change_outcome_but_not_current_feature(bars, sessions) -> None:
    t = 30
    before = observations(MemoryProvider(bars), sessions)
    later = bars.index.get_level_values("date") > sessions[t]
    bars.loc[later, "volume"] = 0
    for symbol in SYMBOLS:
        up = before.at[(sessions[t], symbol), "up"]
        key = (sessions[t + 5], symbol)
        bars.loc[key, ["open", "high", "low", "close"]] = 1.0 if up else 1_000.0
    after = observations(MemoryProvider(bars), sessions)
    known = before.index.get_level_values("date") <= sessions[t]
    assert before.high_days[known].equals(after.high_days[known])
    assert (before.loc[sessions[t], "up"] != after.loc[sessions[t], "up"]).all()


def test_smoothed_frequency_and_losses_match_hand_calculation(bars, sessions) -> None:
    train, test = split(observations(MemoryProvider(bars), sessions), sessions[80])
    frozen = fit(train)
    assert frozen.frequency == (int(train.up.sum()) + 1) / (len(train) + 2)
    assert frozen.last_label_end == sessions[79]
    # Add an explicitly forbidden extra column. The fitted input is allowlisted.
    assert fit(train.assign(future_price=train.up)) == frozen
    sample = test.iloc[:2].copy()
    sample["up"] = [1, 0]
    sample["high_days"] = [5, 0]
    result = score(frozen, sample)
    loss = -(log(frozen.probabilities[5]) + log(1 - frozen.probabilities[0])) / 2
    base = -(log(frozen.frequency) + log(1 - frozen.frequency)) / 2
    assert result["logistic"] == pytest.approx(loss)
    assert result["baseline"] == pytest.approx(base)
    assert result["delta"] == pytest.approx(loss - base)


def test_signal_recovery_and_frozen_reversal() -> None:
    scores = run_trial(42)
    null, planted, reversed_fit, transferred = (scores.loc[key] for key in scores.index)
    assert abs(null.delta) < 0.005
    assert planted.slope > 0 > reversed_fit.slope
    assert planted.delta < -0.02 and reversed_fit.delta < -0.02
    assert transferred.delta > 0.05
    assert (transferred[["slope", "p0", "p5"]] == planted[["slope", "p0", "p5"]]).all()
    for k, p in [(0, planted.p0), (5, planted.p5)]:
        target = reference_probability(k, effect=PLANTED_EFFECT)
        assert np.isclose(p, target, atol=0.04)
