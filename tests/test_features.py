"""Independent numeric checks, time cutoffs and feature/target separation."""

import math
import runpy
import statistics
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from quantlens.indicators.volume import rvol

from horizon_five import features
from horizon_five.data.adjustments import Action, Book
from horizon_five.data.calendar import IST, forecast_cutoff, session_close, sessions
from horizon_five.data.market import BENCHMARK, generate_market
from horizon_five.data.universe import POLICY_ID, screen_synthetic
from horizon_five.features import FEATURES, build_features

DAYS = sessions(date(2023, 1, 1), date(2023, 6, 30))[:90]
DAY = DAYS[69].date()
AT = forecast_cutoff(DAY)
KNOWN = datetime(2023, 1, 1, 12, tzinfo=IST)
NAMES = ("A", "B")
SCHEMA = (
    "log_return_1",
    "log_return_5",
    "log_return_20",
    "lag_return_1",
    "sma_distance_20",
    "rsi_centered_14",
    "volatility_20",
    "atr_ratio_14",
    "relative_volume_20",
    "market_return_5",
    "market_return_20",
)


@pytest.fixture
def case():
    market = generate_market(len(DAYS), universe={"A": "xx", "B": "yy"}, seed=39)
    raw = market.bars
    raw.index = pd.MultiIndex.from_product([DAYS, NAMES], names=["date", "symbol"])
    # Deterministic, liquid synthetic fixture with deliberately varying activity.
    raw["volume"] = np.arange(len(raw)) + 3_000_000
    raw.attrs.update(price_basis="raw", volume_basis="raw")
    market.benchmark.index = DAYS
    books = {
        s: Book("fixture", (s,), DAYS[0].date(), DAYS[-1].date(), KNOWN, (), True) for s in NAMES
    }
    ids = {s: pd.Series(f"id-{s}", index=DAYS, name=s) for s in NAMES}
    return dict(
        bars=raw,
        benchmark=market.benchmark,
        day=DAY,
        symbols=NAMES,
        books=books,
        identities=ids,
        available_at=AT,
        benchmark_at=AT,
    )


def wilder(values):
    # Closed-form weights independent of QuantLens' iterative implementation.
    rest = values[14:]
    decay = 13 / 14
    return statistics.mean(values[:14]) * decay ** len(rest) + math.fsum(
        v * decay**i / 14 for i, v in enumerate(reversed(rest))
    )


def reference(stock, market):
    close = stock.close.tolist()
    changes = [b - a for a, b in zip(close[:-1], close[1:], strict=True)]
    gains = wilder([max(d, 0) for d in changes])
    losses = wilder([max(-d, 0) for d in changes])
    ranges = [
        max(high, prior) - min(low, prior)
        for high, low, prior in zip(
            stock.high.iloc[1:], stock.low.iloc[1:], close[:-1], strict=True
        )
    ]
    logs = [math.log(b) - math.log(a) for a, b in zip(close[-21:-1], close[-20:], strict=True)]
    return [
        logs[-1],
        math.fsum(logs[-5:]),
        math.fsum(logs),
        logs[-2],
        close[-1] / statistics.mean(close[-20:]) - 1,
        (gains - losses) / (gains + losses),
        statistics.stdev(logs),
        wilder(ranges) / close[-1],
        stock.volume.iloc[-1] / statistics.mean(stock.volume.tolist()[-21:-1]),
        math.log(market.iloc[-1] / market.iloc[-6]),
        math.log(market.iloc[-1] / market.iloc[-21]),
    ]


@pytest.mark.parametrize("i", [59, 60, 69, 89])
def test_all_eleven_against_independent_formulas(case, i):
    day = DAYS[i].date()
    ready = forecast_cutoff(day)
    batch = build_features(**(case | dict(day=day, available_at=ready, benchmark_at=ready)))
    x = batch.values
    assert tuple(x.columns) == FEATURES == SCHEMA and x.shape == (2, 11)
    assert x.attrs["policy"] == POLICY_ID and x.attrs["role"] == "features"
    assert x.index.names == ["date", "symbol"] and batch.audit.eq("READY").all()
    for symbol in NAMES:
        stock = case["bars"].xs(symbol, level=1).iloc[i - 59 : i + 1]
        expected = reference(stock, case["benchmark"].iloc[: i + 1])
        row = x.loc[(DAYS[i], symbol)]
        np.testing.assert_allclose(row, expected, rtol=1e-11, atol=1e-13)
        assert row.relative_volume_20 == pytest.approx(rvol(stock.volume, period=20).iloc[-1])


def test_future_perturbation_and_prefix_invariance(case):
    original = build_features(**case).values
    case["bars"].loc[(slice(DAYS[70], None), slice(None)), :] = -42
    case["benchmark"].iloc[70:] = np.nan
    case["identities"]["A"].iloc[70:] = "changed"
    event = Action("A", DAYS[71].date(), AT + timedelta(days=5), "split", 10, 1)
    case["books"]["A"] = replace(case["books"]["A"], actions=(event,))
    pd.testing.assert_frame_equal(original, build_features(**case).values, check_exact=True)
    case["bars"] = case["bars"].loc[: DAYS[69]]
    case["benchmark"] = case["benchmark"].iloc[:70]
    pd.testing.assert_frame_equal(original, build_features(**case).values, check_exact=True)


def test_older_values_outside_fixed_seed_do_not_matter(case):
    original = build_features(**case).values
    case["bars"].iloc[:20, :] = -8
    case["benchmark"].iloc[:49] = np.nan
    pd.testing.assert_frame_equal(original, build_features(**case).values, check_exact=True)


def test_no_cross_stock_contamination_or_mutation(case):
    raw = case["bars"]
    saved = raw.copy()
    x = build_features(**case).values
    pd.testing.assert_frame_equal(raw, saved)
    raw.loc[(DAYS[60], "B"), "close"] = -1
    batch = build_features(**case)
    assert batch.audit.tolist() == ["READY", "PANEL_PRICE"]
    pd.testing.assert_frame_equal(batch.values, x.iloc[:1], check_exact=True)


def test_flat_history_and_volume_spike(case):
    raw = case["bars"]
    raw.loc[:, ["open", "high", "low", "close"]] = 100.0
    raw["volume"] = 2_000_000
    raw.loc[(DAYS[69], "A"), "volume"] = 6_000_000
    case["benchmark"][:] = 1000.0
    x = build_features(**case).values
    assert x.relative_volume_20.tolist() == [3, 1]
    assert (x.drop(columns=["relative_volume_20"]) == 0).all().all()


def test_change_of_price_units(case):
    before = build_features(**case).values
    case["bars"].iloc[:, :4] *= 4
    case["benchmark"] *= 2
    np.testing.assert_allclose(build_features(**case).values, before, rtol=1e-12, atol=1e-14)


def test_bonus_effective_today_and_fractional_share_volume(case):
    raw = case["bars"]
    raw.loc[:, ["open", "high", "low", "close"]] = 150.0
    raw["volume"] = 2_000_001
    raw.loc[(DAYS[69], "A"), ["open", "high", "low", "close"]] = 100.0
    raw.loc[(DAYS[69], "A"), "volume"] = 3_000_002
    action = Action("A", DAY, KNOWN, "bonus", 1, 2)
    case["books"]["A"] = replace(case["books"]["A"], actions=(action,))
    row = build_features(**case).values.iloc[0]
    assert row.log_return_1 == 0 and row.rsi_centered_14 == 0 and row.atr_ratio_14 == 0
    assert row.relative_volume_20 == pytest.approx(3_000_002 / 3_000_001.5, abs=1e-14, rel=0)


def test_one_missing_stock_bar_no_backfill(case):
    case["bars"] = case["bars"].drop(index=(DAYS[30], "A"))
    batch = build_features(**case)
    assert batch.audit.tolist() == ["PANEL_MISSING", "READY"]
    assert batch.values.index.get_level_values("symbol").tolist() == ["B"]


def test_stock_screen_parity_and_empty_shape(case):
    case["bars"]["volume"] = 10
    batch = build_features(**case)
    assert batch.values.shape == (0, 11)
    assert batch.audit.tolist() == ["LOW_LIQUIDITY"] * 2
    for s in NAMES:
        decision = screen_synthetic(
            case["bars"],
            symbol=s,
            day=DAY,
            identities=case["identities"][s],
            book=case["books"][s],
            available_at=AT,
        )
        assert decision.reasons == (batch.audit.loc[(DAYS[69], s)],)


def test_early_history_and_missing_evidence(case):
    case["day"] = DAYS[58].date()
    del case["books"]["A"]
    result = build_features(**case)
    assert result.audit.tolist() == ["MISSING_EVIDENCE", "SHORT_HISTORY"]
    assert result.values.empty


@pytest.mark.parametrize("field", ["benchmark_at", "available_at"])
@pytest.mark.parametrize(
    "bad",
    [
        None,
        pd.NaT,
        AT.replace(tzinfo=None),
        AT + timedelta(seconds=1),
        session_close(DAY) - timedelta(seconds=1),
    ],
)
def test_unavailable_inputs(case, field, bad):
    case[field] = bad
    assert build_features(**case).values.empty


def test_utc_equivalence(case):
    expected = build_features(**case).values
    case["benchmark_at"] = case["available_at"] = AT.astimezone(UTC)
    pd.testing.assert_frame_equal(expected, build_features(**case).values)


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0, -1])
def test_invalid_market_block(case, bad):
    case["benchmark"].iloc[52] = bad
    result = build_features(**case)
    assert result.values.empty and result.audit.eq("MARKET_UNAVAILABLE").all()


def test_market_alignment(case):
    case["benchmark"] = case["benchmark"].drop(DAYS[50])
    assert build_features(**case).values.empty


@pytest.mark.parametrize("mode", ["tz", "name", "private", "dtype", "frame"])
def test_market_schema(case, mode):
    series = case["benchmark"]
    if mode == "tz":
        series.index = series.index.tz_localize("UTC")
    if mode == "name":
        series.name = "A"
    if mode == "private":
        series.attrs["is_synthetic"] = False
    if mode == "dtype":
        case["benchmark"] = series.astype(str)
    if mode == "frame":
        case["benchmark"] = series.to_frame()
    with pytest.raises(ValueError, match=BENCHMARK):
        build_features(**case)


@pytest.mark.parametrize("symbols", [(), ("A", "A"), (" ",), "A"])
def test_symbol_contract(case, symbols):
    with pytest.raises(ValueError, match="symbol"):
        build_features(**(case | dict(symbols=symbols)))


def test_no_targets_in_feature_builder(case):
    case["bars"]["target"] = 1
    batch = build_features(**case)
    assert batch.values.empty and batch.audit.eq("PANEL_SCHEMA").all()


def test_reserved_inputs(case):
    case["bars"].attrs["is_synthetic"] = False
    with pytest.raises(ValueError, match="synthetic"):
        build_features(**case)


def test_unusable_output_is_rejected(case, monkeypatch):
    monkeypatch.setattr(features, "sma", lambda *a, **k: pd.Series([np.nan]))
    result = build_features(**case)
    assert result.values.empty and result.audit.eq("UNSAFE_FEATURE").all()


def test_example(monkeypatch, capsys):
    path = Path(__file__).resolve().parents[1] / "examples" / "check_features.py"
    monkeypatch.syspath_prepend(str(path.parent))
    runpy.run_path(str(path))["main"]()
    assert "Target 1 -> 0" in capsys.readouterr().out
