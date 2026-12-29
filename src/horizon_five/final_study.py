"""Fixed Phase 16 design. Only the run controller selects and opens a simulation."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from horizon_five.baselines import LOGISTIC, MODELS, Baselines, fit_baselines
from horizon_five.data.adjustments import Book
from horizon_five.data.calendar import IST, fifth_session, forecast_cutoff
from horizon_five.data.market import SyntheticMarket
from horizon_five.data.universe import POLICY_ID, WINDOW
from horizon_five.evaluation import REFERENCES, _section
from horizon_five.evidence import CLOCK, UNIVERSE, _group, confidence, regimes
from horizon_five.experiments import _digest
from horizon_five.features import FEATURES, SCHEMA
from horizon_five.pilot import SYMBOLS, History, receipt
from horizon_five.targets import build_targets, training_mask
from horizon_five.uncertainty import LENGTHS, offsets, stationary_intervals
from horizon_five.walk_forward import Block, _check_labels, stack_features

# Positions are zero-based and half open. The controller checks the signed-off plan.
DAYS = CLOCK[:244]
FIT = DAYS[59:119]
EVALUATE = DAYS[139:]
SCORABLE = EVALUATE[:-5]
Save = Callable[[str, dict], None]


@dataclass(frozen=True, slots=True)
class Panel:
    """Fictional raw data on the longer clock, independent of Phase 15's 164-day pilot."""

    bars: pd.DataFrame
    market: pd.Series
    identities: dict[str, pd.Series]

    def books(self, through: pd.Timestamp) -> dict[str, Book]:
        known = datetime(2023, 1, 1, 12, tzinfo=IST)
        return {
            s: Book("walk-demo", (s,), DAYS[0].date(), through.date(), known, (), True)
            for s in SYMBOLS
        }

    def history(self, t: pd.Timestamp) -> History:
        """Pass exactly one trailing history to the shared feature builder."""
        first = DAYS[DAYS.get_loc(t) - WINDOW + 1]
        stamp = receipt(t.date())
        return History(
            t.date(),
            self.bars.loc[first:t],
            self.market.loc[first:t],
            {s: v.loc[first:t] for s, v in self.identities.items()},
            self.books(t),
            stamp,
            stamp,
        )


def align(market: SyntheticMarket, seed: int) -> Panel:
    """Bind generated weekdays to the frozen calendar before any fitting or forecasting."""
    bars = market.bars.copy()
    benchmark = market.benchmark.copy()
    expected = pd.MultiIndex.from_product([benchmark.index, SYMBOLS], names=["date", "symbol"])
    if (
        market.sectors != UNIVERSE
        or len(benchmark) != len(DAYS)
        or not bars.index.equals(expected)
        or not benchmark.index.is_unique
        or not benchmark.index.is_monotonic_increasing
        or any(
            v.attrs.get("is_synthetic") is not True or v.attrs.get("seed") != seed
            for v in (bars, benchmark)
        )
    ):
        raise ValueError("Unexpected synthetic panel or seed")
    bars.index = pd.MultiIndex.from_product([DAYS, SYMBOLS], names=expected.names)
    bars["volume"] *= 30
    bars.attrs.update(price_basis="raw", volume_basis="raw")
    benchmark.index = DAYS
    ids = {s: pd.Series(f"fixture-{s}", index=DAYS, name=s) for s in SYMBOLS}
    return Panel(bars, benchmark, ids)


def _features(panel: Panel, days: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.Series]:
    batches = [panel.history(t).features() for t in days]
    x = stack_features(batches)
    audit = pd.concat([b.audit for b in batches], verify_integrity=True)
    return x, audit


def _outcomes(panel: Panel, keys: pd.MultiIndex, stop: int) -> pd.DataFrame:
    """Use only the prefix available at this boundary, even for retrospective fitting."""
    through = DAYS[stop - 1]
    bars = panel.bars.loc[:through]
    timestamps = {t: receipt(t.date()) for t in DAYS[:stop]}
    available = pd.Series([timestamps[t] for t, _ in bars.index], index=bars.index)
    deadline = forecast_cutoff(through.date())
    y = build_targets(
        bars, forecasts=keys, available_at=available, books=panel.books(through), as_of=deadline
    )
    _check_labels(y)
    allowed = training_mask(y, boundary=CLOCK[stop].date(), fit_at=deadline)
    crossing = y.label_end.isna() | y.label_end.ge(CLOCK[stop])
    y["reason"] = (
        y.status.where(y.status.ne("SCORED"), "LATE")
        .mask(crossing, "OVERLAP")
        .mask(allowed, "USED")
    )
    for column in ("target", "forward_return", "mature_at"):
        y[column] = y[column].where(allowed)
    return y


def _records(frame: pd.DataFrame) -> list[dict]:
    tab = frame.reset_index()
    tab["date"] = tab.date.dt.strftime("%Y-%m-%d")
    for col in ("mature_at", "label_end"):
        if col in tab:
            tab[col] = tab[col].map(lambda t: None if pd.isna(t) else t.isoformat())
    return tab.astype(object).where(tab.notna(), None).to_dict("records")


def _train(panel: Panel, save: Save) -> Baselines:
    x, audit = _features(panel, FIT)
    y = _outcomes(panel, audit.index, 119)
    reason = y.reason.where(audit.eq("READY"), audit)
    used = reason.index[reason.eq("USED")]
    fit = Block(x.loc[used], y.loc[used, "target"])
    save(
        "training",
        {
            "scheduled": len(reason),
            "used": len(used),
            "reasons": reason.value_counts().to_dict(),
            "audit": _records(reason.to_frame("reason")),
            "fit_features": _digest(fit.x),
            "fit_labels": _digest(y.loc[used]),
        },
    )
    fitted = fit_baselines(fit)
    if fitted.pipeline is None:
        raise ValueError(f"Frozen logistic fit unavailable: {fitted.logistic_status}")
    scale = fitted.pipeline["scale"]
    clf = fitted.pipeline["model"]
    save(
        "model",
        {
            "recipe": "lr_1",
            "parameters": dict(LOGISTIC),
            "features": list(FEATURES),
            "feature_version": SCHEMA,
            "eligibility_policy": POLICY_ID,
            "calibration": "raw",
            "training_rows": len(used),
            "first_signal": used[0][0].date().isoformat(),
            "last_signal": used[-1][0].date().isoformat(),
            "latest_label_end": y.loc[used, "label_end"].max().date().isoformat(),
            "latest_label_available_at": y.loc[used, "mature_at"].max().isoformat(),
            "mean": scale.mean_.tolist(),
            "scale": scale.scale_.tolist(),
            "coefficients": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0]),
            "frequency": fitted.pooled,
            "momentum": {str(k): v for k, v in fitted.momentum.items()},
        },
    )
    return fitted


def _forecast(panel: Panel, fitted: Baselines, save: Save) -> pd.DataFrame:
    x, audit = _features(panel, EVALUATE)
    if x.empty:
        p = pd.DataFrame(index=x.index, columns=MODELS, dtype=float)
    else:
        p = fitted.predict(x)[list(MODELS)]
    if (
        not p.index.equals(audit.index[audit.eq("READY")])
        or not np.isfinite(p.to_numpy()).all()
        or not ((p >= 0) & (p <= 1)).all().all()
    ):
        raise ValueError("Incomplete or invalid paired predictions")
    forecasts = audit.to_frame("eligibility").join(p)
    forecasts["as_of_at"] = [forecast_cutoff(t.date()).isoformat() for t, _ in forecasts.index]
    forecasts["endpoint"] = [
        end.isoformat() if (end := fifth_session(t.date())) else None for t, _ in forecasts.index
    ]
    save("forecasts", {"features_sha256": _digest(x), "rows": _records(forecasts)})
    return forecasts


def verdict(bounds: list[float] | None) -> str:
    """Describe each comparison independently. Negative loss differences favor logistic."""
    if bounds is None:
        return "WITHHELD"
    if bounds[1] < 0:
        return "LOWER_LOSS"
    if bounds[0] > 0:
        return "HIGHER_LOSS"
    return "INCONCLUSIVE"


def _uncertainty(scores: dict, seed: int) -> dict:
    pairs = scores["paired"]["logistic"]
    daily = pd.DataFrame(
        {
            ref: {pd.Timestamp(t): v["log_loss"] for t, v in pairs[ref]["daily"].items()}
            if pairs[ref]
            else {}
            for ref in REFERENCES
        },
        dtype=float,
    ).sort_index()
    missing = SCORABLE.difference(daily.index).strftime("%Y-%m-%d").tolist()
    positions = SCORABLE.get_indexer(daily.index)
    if (positions < 0).any() or not np.isfinite(daily.to_numpy()).all():
        raise ValueError("Unpaired dates or boundary crossing in evaluation")
    daily.index = positions
    intervals = (
        {ref: {str(length): None for length in LENGTHS} for ref in REFERENCES}
        if missing
        else stationary_intervals(daily, seed=seed)
    )
    return {
        "missing_dates": missing,
        "comparisons": {
            ref: {
                "log_loss": pairs[ref]["log_loss"] if pairs[ref] else None,
                "brier": pairs[ref]["brier"] if pairs[ref] else None,
                "intervals": intervals[ref],
                "decision": verdict(intervals[ref]["20"]),
                "offsets": offsets(daily[ref]) if len(daily) else [],
            }
            for ref in REFERENCES
        },
    }


def _summarize(ledger: pd.DataFrame, market: pd.Series, seed: int) -> dict:
    ready = ledger.loc[ledger.eligibility.eq("READY")]
    scored = ready.loc[ready.reason.eq("USED")]
    if (
        ledger.reason.isna().any()
        or not ledger.reason.eq("USED").eq(ledger.target.notna()).all()
        or len(scored) != ledger.target.count()
    ):
        raise ValueError("Scoring mask differs from target availability")
    scores = _section(ready, MODELS)
    trail = regimes(market)
    dates = scored.index.get_level_values("date")
    partitions = {
        "symbol": (scored.index.get_level_values("symbol"), SYMBOLS),
        "confidence": (confidence(scored.logistic), ("LOW", "MID", "HIGH")),
        "regime": (trail.reindex(dates).to_numpy(), ("DOWN", "SIDEWAYS", "UP")),
    }
    groups = {
        axis: {k: _group(scored.loc[values == k], "logistic") for k in levels}
        for axis, (values, levels) in partitions.items()
    }
    return {
        "scheduled": len(ledger),
        "dispositions": ledger.reason.value_counts().to_dict(),
        "eligibility": ledger.eligibility.value_counts().to_dict(),
        "scores": scores,
        "slices": groups,
        **_uncertainty(scores, seed),
    }


def study(panel: Panel, seed: int, save: Save) -> dict:
    """Publish the fit and forecasts before constructing the evaluation outcomes."""
    model = _train(panel, save)
    forecasts = _forecast(panel, model, save)
    y = _outcomes(panel, forecasts.index, 244)
    y["reason"] = y.reason.where(forecasts.eligibility.eq("READY"), forecasts.eligibility)
    for column in ("target", "forward_return", "mature_at"):
        y[column] = y[column].where(y.reason.eq("USED"))
    save("outcomes", {"rows": _records(y)})
    return _summarize(forecasts.join(y), panel.market, seed)
