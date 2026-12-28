"""Expanding chronological development folds for the synthetic 2023 pilot."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from horizon_five.data.calendar import (
    CALENDAR_ID,
    IST,
    fifth_session,
    forecast_cutoff,
    session_close,
    sessions,
)
from horizon_five.data.universe import POLICY_ID, WINDOW
from horizon_five.features import FEATURES, SCHEMA, FeatureBatch
from horizon_five.targets import _keys, training_mask

SEAL = (date(2024, 1, 1), date(2025, 12, 31))
_DAYS = tuple(sessions(date(2023, 1, 1), date(2023, 12, 31)).date)
_META = dict(
    schema=SCHEMA,
    calendar=CALENDAR_ID,
    policy=POLICY_ID,
    lookback=WINDOW,
    role="features",
    is_synthetic=True,
)


@dataclass(frozen=True, slots=True)
class Fold:
    """Half-open ranges, all four dates taken from the independent session clock."""

    start: date
    calibration: date
    evaluation: date
    stop: date

    def __post_init__(self) -> None:
        edges = (self.start, self.calibration, self.evaluation, self.stop)
        if any(type(d) is not date or d >= SEAL[0] or d not in _DAYS for d in edges):
            raise ValueError("Only synthetic 2023 session boundaries are supported")
        positions = [_DAYS.index(d) for d in edges]
        if any(b - a <= 5 for a, b in zip(positions[:-1], positions[1:], strict=True)):
            raise ValueError("Each consecutive block must exceed the five-session horizon")


def expanding_plan(
    start: date, *, initial: int, calibration: int, evaluation: int, folds: int
) -> tuple[Fold, ...]:
    """Expand fit by one evaluation block and roll calibration forward each time."""
    widths = (initial, calibration, evaluation)
    if any(type(n) is not int or n <= 5 for n in widths) or type(folds) is not int or folds < 1:
        raise ValueError("Invalid session counts")
    if type(start) is not date or start not in _DAYS:
        raise ValueError("Unknown first session")
    first = _DAYS.index(start)
    if first + initial + calibration + evaluation * folds >= len(_DAYS):
        raise ValueError("Plan exceeds pilot calendar including exclusive stop")
    edges = range(first + initial, first + initial + evaluation * folds, evaluation)
    return tuple(
        Fold(start, _DAYS[i], _DAYS[i + calibration], _DAYS[i + calibration + evaluation])
        for i in edges
    )


def _schema(x: pd.DataFrame) -> None:
    _keys(x.index)
    if (
        tuple(x.columns) != FEATURES
        or not x.index.is_monotonic_increasing
        or any(x.attrs.get(key) != value for key, value in _META.items())
        or x.attrs.get("is_synthetic") is not True
        or any(dtype.kind != "f" for dtype in x.dtypes)
        or not np.isfinite(x.to_numpy(dtype=float)).all()
    ):
        raise ValueError("Require sorted, finite Phase 8 synthetic features only")


def stack_features(batches: Iterable[FeatureBatch]) -> pd.DataFrame:
    """Check each point-in-time batch before concatenation discards its cutoff."""
    frames = []
    clock = []
    for batch in batches:
        x, audit = batch.values, batch.audit
        _schema(x)
        _keys(audit.index)
        days = audit.index.get_level_values("date").unique()
        if (
            len(days) != 1
            or audit.isna().any()
            or not audit.index[audit.eq("READY")].equals(x.index)
        ):
            raise ValueError("Batch must represent one session and exactly its ready keys")
        day = days[0].date()
        expected_cutoff = forecast_cutoff(day).isoformat()
        if (clock and day <= clock[-1]) or x.attrs.get("cutoff") != expected_cutoff:
            raise ValueError("Out-of-order batch or incorrect forecast cutoff")
        clock.append(day)
        frames.append(x)
    if not frames:
        raise ValueError("No feature batches")
    panel = pd.concat(frames)
    panel.attrs = dict(_META, session_dates=tuple(clock))
    return panel


def _check_labels(y: pd.DataFrame) -> None:
    """Verify end dates independently, including a forged early endpoint."""
    if (
        y.attrs.get("role") != "outcomes"
        or y.attrs.get("is_synthetic") is not True
        or y.attrs.get("horizon") != 5
        or y.attrs.get("calendar") != CALENDAR_ID
        or y.attrs.get("basis") != "price_only"
        or not isinstance(y.mature_at.dtype, pd.DatetimeTZDtype)
        or not pd.api.types.is_datetime64_dtype(y.label_end.dtype)
    ):
        raise ValueError("Require Phase 7 synthetic outcomes")
    end = pd.DatetimeIndex([fifth_session(t.date()) for t in y.index.get_level_values("date")])
    if not end.equals(pd.DatetimeIndex(y.label_end)):
        raise ValueError("Label endpoint disagrees with the exchange calendar")
    scored = y.status.eq("SCORED")
    if y.status.isna().any() or any(
        not y[col].notna().eq(scored).all() for col in ("target", "mature_at", "forward_return")
    ):
        raise ValueError("Outcome availability mismatch")
    ready = y.loc[scored]
    as_of = pd.Timestamp(y.attrs.get("as_of"))
    if (
        pd.isna(as_of)
        or as_of.tzinfo is None
        or ready.mature_at.gt(as_of).any()
        or ready.label_end.isna().any()
        or not np.isfinite(ready.forward_return.to_numpy(dtype=float)).all()
        or not ready.target.eq(ready.forward_return.gt(0).astype(int)).all()
        or any(
            maturity < session_close(t.date())
            for t, maturity in zip(ready.label_end, ready.mature_at, strict=True)
        )
    ):
        raise ValueError("Inconsistent target or premature label")


@dataclass(frozen=True, slots=True)
class Block:
    """Unscaled inputs and aligned labels. Evaluation retains unscored predictions."""

    x: pd.DataFrame
    y: pd.Series


@dataclass(frozen=True, slots=True)
class PreparedFold:
    """A fold-local scaler, raw model inputs and exclusion reasons by key."""

    plan: Fold
    fit: Block
    calibration: Block
    evaluation: Block
    scaler: StandardScaler
    audit: pd.DataFrame

    def scaled(self, block: Block) -> pd.DataFrame:
        """Transform with this fold's fitted statistics without refitting."""
        return self.scaler.transform(block.x)


def prepare_fold(x: pd.DataFrame, outcomes: pd.DataFrame, plan: Fold) -> PreparedFold:
    """Purge labels at both learning boundaries and censor evaluation outcomes."""
    _schema(x)
    if not x.index.equals(outcomes.index):
        raise ValueError("Feature and target keys must match in order")
    expected = _DAYS[_DAYS.index(plan.start) : _DAYS.index(plan.stop)]
    if not set(expected).issubset(x.attrs.get("session_dates", ())):
        raise ValueError("Missing daily feature audit within fold")
    dates = x.index.get_level_values("date")
    inside = (dates >= pd.Timestamp(plan.start)) & (dates < pd.Timestamp(plan.stop))
    y = outcomes.loc[inside]
    _check_labels(y)
    frames = []
    blocks = []
    for role, a, b in (
        ("fit", plan.start, plan.calibration),
        ("calibration", plan.calibration, plan.evaluation),
        ("evaluation", plan.evaluation, plan.stop),
    ):
        dates = y.index.get_level_values("date")
        part = y.loc[(dates >= pd.Timestamp(a)) & (dates < pd.Timestamp(b))]
        deadline = datetime.combine(b, time(8, 30), IST)
        allowed = training_mask(part, boundary=b, fit_at=deadline)
        crossing = part.label_end.isna() | part.label_end.ge(pd.Timestamp(b))
        reason = part.status.where(part.status.ne("SCORED"), "LATE")
        reason = reason.mask(crossing, "OVERLAP").mask(allowed, "USED")
        frames.append(
            pd.DataFrame(
                {
                    "block": role,
                    "deadline": deadline,
                    "reason": reason,
                    "outcome_status": part.status,
                }
            )
        )
        labels = part.target.where(allowed)
        if role != "evaluation":
            labels = labels.loc[allowed]
        if labels.empty:
            raise ValueError(f"No usable {role} rows")
        blocks.append(Block(x.loc[labels.index].copy(), labels.copy()))
    fit, calibration, evaluation = blocks
    scaler = StandardScaler().set_output(transform="pandas").fit(fit.x)
    if not np.isfinite(scaler.mean_).all() or not np.isfinite(scaler.scale_).all():
        raise ValueError("Unsafe training statistics")
    return PreparedFold(plan, fit, calibration, evaluation, scaler, pd.concat(frames))
