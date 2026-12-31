"""A fixed logistic model and one frozen sigmoid per chronological synthetic fold."""

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from horizon_five.baselines import LOGISTIC, _rate, logistic_pipeline
from horizon_five.calibration import Sigmoid, _fit_aligned
from horizon_five.data.controls import HORIZON
from horizon_five.expansion.clock import FIRST, Block, grid
from horizon_five.expansion.ledger import coverage, decisions, learning_rows, record_evaluation
from horizon_five.expansion.matrix import build_matrix
from horizon_five.expansion.panel import Panel
from horizon_five.expansion.protocol import CLOCK, ENGINEERING_SEED
from horizon_five.expansion.recalibration_plan import STUDY_SEEDS, boundaries
from horizon_five.expansion.selection import _prefix, _targets
from horizon_five.features import FEATURES
from horizon_five.trees import _positive

Save = Callable[[str, pd.DataFrame], None]
LABELS = ["target", "mature_at", "outcome_status", "reason"]


def _base(x: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Fit once. A failed base fit is never a calibration fallback."""
    if y.nunique() != 2:
        raise ValueError("Base fit requires both classes")
    model = logistic_pipeline(LOGISTIC["C"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x.loc[y.index], y.to_numpy(dtype=int))
    return model


def _raw(model: Pipeline, x: pd.DataFrame, block: Block) -> pd.Series:
    """Score all requested keys, including the final unscored five sessions."""
    keys = grid(block.start, block.stop)
    return pd.Series(_positive(model, x.loc[keys]), index=keys, name="raw")


def _learn(raw: pd.Series, rows: pd.DataFrame, block: Block) -> Sigmoid:
    """Accept exactly the mature prefix of the calibration block, with no imputation."""
    keys = grid(block.start, block.stop)
    end = block.stop - HORIZON
    mature = grid(block.start, end)
    n = len(mature)
    if (
        block.role != "calibration"
        or not raw.index.identical(keys)
        or not rows.index.identical(keys)
        or raw.isna().any()
        or not raw.between(0, 1).all()
        or rows[["fold", "role", "label_end", "deadline", "reason", "eligibility"]]
        .isna()
        .any()
        .any()
        or not rows.fold.eq(block.fold).all()
        or not rows.role.eq("calibration").all()
        or not rows.eligibility.eq("READY").all()
        or not rows.deadline.eq(CLOCK.cutoffs[block.stop - 1]).all()
        or not rows.label_end.eq(keys.get_level_values("position") + HORIZON).all()
        or not rows.target.dropna().index.equals(mature)
        or not rows.reason.iloc[:n].eq("USED").all()
        or not rows.reason.iloc[n:].eq("OVERLAP").all()
        or rows.mature_at.iloc[n:].notna().any()
        or not rows.mature_at.iloc[:n].le(rows.deadline.iloc[:n]).all()
    ):
        raise ValueError("Incomplete or misaligned calibration evidence")
    return _fit_aligned(raw.loc[mature], rows.target.loc[mature])


def run_fold(panel: Panel, fold: int, *, save: Save) -> Sigmoid:
    """Record each label-free grid before looking up its outcomes. Return the frozen map."""
    train, cal, test = boundaries(fold)
    if (
        panel.clock != CLOCK
        or type(panel.seed) is not int
        or panel.seed not in (ENGINEERING_SEED, *STUDY_SEEDS)
    ):
        raise ValueError("Unregistered synthetic clock or seed")
    history = _prefix(panel, test.stop)
    batch = build_matrix(history)
    x = batch.values
    if (
        not batch.audit.eq("READY").all()
        or not x.index.identical(grid(FIRST, test.stop))
        or tuple(x) != FEATURES
        or not np.isfinite(x.to_numpy()).all()
    ):
        raise ValueError("Incomplete features for recalibration")
    y = _targets(history, train)
    base = _base(x, y)
    frequency = _rate(y)

    def snapshot(rows: pd.DataFrame, raw: pd.Series) -> pd.DataFrame:
        data = rows[["fold", "as_of_at", "deadline", "label_end", "eligibility"]].copy()
        data["last_fit_signal"] = train.scorable[-1]
        data["training_cutoff"] = train.stop - 1
        data["frequency"] = frequency
        data["raw"] = raw
        return data

    cal_raw = _raw(base, x, cal)
    save("calibration_forecasts", snapshot(decisions(history, cal), cal_raw))
    calibration = learning_rows(history, cal)
    mapping = _learn(cal_raw, calibration, cal)
    save("calibration_outcomes", calibration[LABELS].copy())

    # Score the next block with the unchanged scaler, weights and mapping.
    raw = _raw(base, x, test)
    policy = mapping._apply(raw)
    if (
        not policy.index.identical(grid(test.start, test.stop))
        or policy.isna().any()
        or not policy.between(0, 1).all()
    ):
        raise ValueError("Incomplete policy forecasts")

    def record(rows: pd.DataFrame) -> None:
        data = snapshot(rows, raw)
        data["last_calibration_signal"] = cal.scorable[-1]
        data["calibration_cutoff"] = cal.stop - 1
        data["mapping"] = mapping.status
        data["intercept"] = mapping.intercept
        data["slope"] = mapping.slope
        data["policy"] = policy
        save("evaluation_forecasts", data)

    ledger = record_evaluation(history, test, policy, model_id="sigmoid_policy", save=record)
    save("evaluation_outcomes", ledger[LABELS].copy())
    if not coverage(ledger, test)["complete"]:
        raise ValueError("Incomplete evaluation evidence")
    return mapping
