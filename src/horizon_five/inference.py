"""Point-in-time scoring for the development replay. No outcome table is accepted."""

from dataclasses import dataclass
from datetime import date
from math import exp, fsum, isfinite

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from horizon_five.data.calendar import forecast_cutoff
from horizon_five.data.catalog import _json
from horizon_five.data.universe import WINDOW
from horizon_five.data.validation import OHLCV, _check_dates
from horizon_five.experiments import _digest
from horizon_five.persistence import Bundle, digest
from horizon_five.pilot import DAYS, PLANS, SEED, SYMBOLS, History, development_pilot, receipt
from horizon_five.walk_forward import _schema

ATOL = 1e-12
SCHEDULE = tuple(
    (i, t.date())
    for i, plan in enumerate(PLANS, 1)
    for t in DAYS
    if plan.evaluation <= t.date() < plan.stop
)


@dataclass(frozen=True, slots=True)
class Forecast:
    """An abstention retains its key and reason. It never carries an invented probability."""

    prediction_date: str
    symbol: str
    fold_id: int
    model_version: str
    snapshot_id: str | None
    probability_up: float | None
    reason: str


def _guard(model: Bundle, h: History) -> str | None:
    """Refuse foreign scopes, time travel and incorrect snapshot conventions."""
    if type(h.day) is not date or (model.fold_id, h.day) not in SCHEDULE:
        raise ValueError("Signal outside the fitted model's development window")
    bars, market = h.bars, h.benchmark
    if any(
        v.attrs.get("is_synthetic") is not True or v.attrs.get("seed") != SEED
        for v in (bars, market)
    ):
        raise ValueError("Only Phase 9 synthetic development inputs are allowed")
    if (
        not isinstance(bars.index, pd.MultiIndex)
        or list(bars.index.names) != ["date", "symbol"]
        or not bars.index.get_level_values("symbol").isin(SYMBOLS).all()
        or not set(h.identities).issubset(SYMBOLS)
        or not set(h.books).issubset(SYMBOLS)
    ):
        raise ValueError("Unexpected security or index")
    for idx in (
        bars.index.get_level_values("date"),
        market.index,
        *(v.index for v in h.identities.values()),
    ):
        _check_dates(idx)
        if (idx > pd.Timestamp(h.day)).any():
            return "FUTURE_DATA"
    if (
        bars.attrs.get("price_basis") != "raw"
        or bars.attrs.get("volume_basis") != "raw"
        or "adjusted_through" in bars.attrs
    ):
        return "UNKNOWN_BASIS"
    if not bars.index.is_monotonic_increasing:
        return "PANEL_ORDER"
    if not bars.columns.equals(pd.Index(OHLCV)):
        return "PANEL_SCHEMA"
    if h.available_at != receipt(h.day) or h.benchmark_at != receipt(h.day):
        return "RECEIPT_MISMATCH"
    if (
        market.index.has_duplicates
        or not market.index.is_monotonic_increasing
        or not len(market)
        or market.index[-1] != pd.Timestamp(h.day)
    ):
        return "MARKET_UNAVAILABLE"
    return None


def _snapshot(h: History, symbol: str) -> str:
    """Identify the consumed stock and benchmark windows and their dated evidence."""
    book = h.books[symbol]
    return digest(
        _json(
            {
                "symbol": symbol,
                "as_of": forecast_cutoff(h.day).isoformat(),
                "stock": _digest(h.bars.xs(symbol, level="symbol").tail(WINDOW)),
                "market": _digest(h.benchmark.tail(21).to_frame()),
                "identity": _digest(h.identities[symbol].tail(WINDOW).to_frame()),
                "basis": "raw",
                "received": h.available_at.isoformat(),
                "benchmark_received": h.benchmark_at.isoformat(),
                "empty_action_book": [
                    book.reference,
                    book.start.isoformat(),
                    book.end.isoformat(),
                    book.known_at.isoformat(),
                ],
            }
        ).encode()
    )


def _probabilities(model: Bundle, x: pd.DataFrame, day: date) -> np.ndarray:
    """Apply the saved training standardization and a numerically stable logistic link."""
    _schema(x)
    if (
        x.empty
        or not (x.index.get_level_values("date") == pd.Timestamp(day)).all()
        or not x.index.get_level_values("symbol").isin(SYMBOLS).all()
        or x.attrs.get("cutoff") != forecast_cutoff(day).isoformat()
    ):
        raise ValueError("Incorrect inference keys or feature cutoff")
    # Scalar operations keep both the reduction and sigmoid independent of batch
    # size, memory layout and vectorized math kernels. Preserve full precision.
    probabilities = []
    params = tuple(zip(model.mean, model.scale, model.coefficients, strict=True))
    for row in x.itertuples(index=False, name=None):
        try:
            score = model.intercept + fsum(
                ((float(value) - mean) / scale) * weight
                for value, (mean, scale, weight) in zip(row, params, strict=True)
            )
        except (OverflowError, ValueError) as exc:
            raise ValueError("Unsafe logistic score") from exc
        if not isfinite(score):
            raise ValueError("Unsafe logistic score")
        tail = exp(-abs(score))
        probabilities.append((1.0 if score >= 0 else tail) / (1.0 + tail))
    return np.asarray(probabilities)


def _score_day(
    model: Bundle, h: History, reference: Pipeline | None
) -> tuple[list[Forecast], float]:
    day = h.day
    reject = _guard(model, h)
    version = model.model_version
    probs = {}
    error = 0.0
    reasons = dict.fromkeys(SYMBOLS, reject)
    if not reject:
        batch = h.features()
        x = batch.values
        for (_, symbol), reason in batch.audit.items():
            if reason == "READY":
                ids = h.identities[symbol]
                book = h.books[symbol]
                if (
                    not ids.index.is_monotonic_increasing
                    or not ids.tail(WINDOW).eq(f"fixture-{symbol}").all()
                ):
                    reason = "IDENTITY_MISMATCH"
                elif book.actions or book.end != day or book.reference != "walk-demo":
                    reason = "UNEXPECTED_ACTION_BOOK"
            reasons[symbol] = reason
        keep = [s for s in SYMBOLS if reasons[s] == "READY"]
        if keep:
            x = x.loc[x.index.get_level_values("symbol").isin(keep)]
            p = _probabilities(model, x, day)
            if reference is not None:
                original = reference.predict_proba(x)[:, 1]
                error = float(np.max(np.abs(p - original)))
                if (
                    not np.isfinite(error)
                    or error > ATOL
                    or not np.array_equal(p >= 0.5, original >= 0.5)
                ):
                    raise ValueError("Reloaded predictions disagree with the fitted pipeline")
            probs = dict(zip(x.index.get_level_values("symbol"), p.tolist(), strict=True))
    return [
        Forecast(
            day.isoformat(),
            s,
            model.fold_id,
            version,
            _snapshot(h, s) if s in probs else None,
            probs.get(s),
            reasons[s],
        )
        for s in SYMBOLS
    ], error


def predict_day(model: Bundle, history: History) -> list[Forecast]:
    """Generate two development dispositions from a completed point-in-time snapshot."""
    return _score_day(model, history, None)[0]


def replay(
    models: tuple[Bundle, ...], references: tuple[Pipeline, ...] | None = None
) -> tuple[list[Forecast], float | None]:
    """Score every scheduled day. Optional sklearn parity checks never fit an estimator."""
    if tuple(m.fold_id for m in models) != tuple(range(1, len(PLANS) + 1)):
        raise ValueError("Expected one ordered model per development fold")
    if references is not None and len(references) != len(models):
        raise ValueError("Expected one reference pipeline per model")
    panel = development_pilot()
    output = []
    maximum = 0.0
    for i, day in SCHEDULE:
        ref = references[i - 1] if references is not None else None
        rows, error = _score_day(models[i - 1], panel.history(day), ref)
        output.extend(rows)
        maximum = max(maximum, error)
    return output, maximum if references is not None else None
