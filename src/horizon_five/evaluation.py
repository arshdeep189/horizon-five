"""Paired out-of-sample evaluation for synthetic development runs."""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from horizon_five.baselines import MODELS
from horizon_five.experiments import EPSILON, Run, _digest, daily_scores
from horizon_five.targets import _keys

THRESHOLD = 0.50
EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
REFERENCES = ("frequency", "momentum")


def _reliability(y: np.ndarray, p: np.ndarray, dates: pd.Index) -> list[dict]:
    """Fixed left-closed bins. Include exactly 1 in the final bin."""
    group = np.searchsorted(EDGES[1:-1], p, side="right")
    bins = []
    for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:], strict=True)):
        mask = group == i
        n = int(mask.sum())
        bins.append(
            {
                "low": lo,
                "high": hi,
                "n": n,
                "dates": dates[mask].nunique(),
                "mean_p": float(p[mask].mean()) if n else None,
                "positive_rate": float(y[mask].mean()) if n else None,
            }
        )
    return bins


def _calibration_line(y: np.ndarray, p: np.ndarray) -> dict:
    """Estimate joint intercept and slope for diagnosis only. Never change predictions."""
    if np.any((p == 0) | (p == 1)):
        return {"status": "ENDPOINT"}
    if np.ptp(p) == 0:
        return {"status": "CONSTANT"}
    negative, positive = p[y == 0], p[y == 1]
    if negative.max() <= positive.min() or positive.max() <= negative.min():
        return {"status": "SEPARATION"}
    logits = np.log(p) - np.log1p(-p)
    estimator = LogisticRegression(penalty=None, solver="lbfgs", tol=1e-9, max_iter=1000)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            estimator.fit(logits[:, None], y)
    except ConvergenceWarning:
        return {"status": "NOT_CONVERGED"}
    return {
        "status": "OK",
        "intercept": float(estimator.intercept_[0]),
        "slope": float(estimator.coef_[0, 0]),
    }


def _diagnostics(target: pd.Series, probability: pd.Series) -> dict:
    y = target.to_numpy(dtype=int)
    p = probability.to_numpy(dtype=float)
    predicted = p >= THRESHOLD
    tp = int((predicted & (y == 1)).sum())
    fp = int((predicted & (y == 0)).sum())
    fn = int((~predicted & (y == 1)).sum())
    tn = len(y) - tp - fp - fn
    result = {
        "confusion": [[tn, fp], [fn, tp]],
        "accuracy": (tn + tp) / len(y),
        "balanced_accuracy": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "roc_auc": None,
        "average_precision": None,
        "pr_auc": None,
        "pr_curve": [],
        "reliability": _reliability(y, p, target.index.get_level_values("date")),
    }
    if y.min() == y.max():
        return {**result, "status": "SINGLE_CLASS", "calibration_line": {"status": "SINGLE_CLASS"}}

    precision, recall, _ = precision_recall_curve(y, p)
    return {
        **result,
        "status": "OK",
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "pr_auc": float(auc(recall, precision)),
        "pr_curve": np.column_stack((recall, precision)).tolist(),
        "calibration_line": _calibration_line(y, p),
    }


def _section(frame: pd.DataFrame, models: tuple[str, ...]) -> dict:
    scored = frame.loc[frame.target.notna()]
    daily = {}
    metrics = {}
    for name in models:
        n = int(frame[name].count())
        if scored.empty or n != len(frame):
            metrics[name] = {
                "available": n,
                "status": "NO_OUTCOMES" if scored.empty else "INCOMPLETE",
            }
            continue
        daily[name] = daily_scores(scored.target, scored[name])
        metrics[name] = {
            "available": n,
            **daily[name].mean().to_dict(),
            **_diagnostics(scored.target, scored[name]),
        }

    # All complete models share the same ledger and outcome mask. Pair before averaging.
    paired = {}
    for name in models:
        paired[name] = {}
        for ref in REFERENCES:
            if ref == name:
                continue
            if name not in daily or ref not in daily:
                paired[name][ref] = None
                continue
            delta = daily[name] - daily[ref]
            paired[name][ref] = {
                **delta.mean().to_dict(),
                "daily": {t.date().isoformat(): row for t, row in delta.to_dict("index").items()},
            }
    return {
        "forecasts": len(frame),
        "scored": len(scored),
        "dates": scored.index.get_level_values("date").nunique(),
        "positives": int(scored.target.sum()),
        "reasons": frame.reason.value_counts().to_dict(),
        "models": metrics,
        "paired": paired,
    }


def evaluate(run: Run, models: tuple[str, ...] = MODELS) -> dict:
    """Score the recorded evaluation ledger. The reserved calibration table is never read."""
    frame, meta = run.evaluation, run.manifest
    _keys(frame.index)
    if meta.get("is_synthetic") is not True or _digest(frame) != meta["hashes"]["evaluation"]:
        raise ValueError("Require the unchanged synthetic evaluation ledger")
    if (
        len(set(models)) != len(models)
        or not set(REFERENCES).issubset(models)
        or not frame.columns.is_unique
        or not set(models).issubset(frame.columns)
        or set(models).intersection({"target", "reason", "fold", "label_end"})
    ):
        raise ValueError("Expected distinct forecasts including both reference models")
    if (
        not frame.index.is_monotonic_increasing
        or frame.fold.isna().any()
        or frame.fold.dtype.kind not in "iu"
        or frame.fold.lt(1).any()
        or not frame.fold.is_monotonic_increasing
        or frame.groupby(level="date").fold.nunique().gt(1).any()
        or frame.reason.isna().any()
        or not frame.reason.eq("USED").eq(frame.target.notna()).all()
        or not frame.target.dropna().isin([0, 1]).all()
    ):
        raise ValueError("Inconsistent folds or outcome availability")
    for name in models:
        p = frame[name]
        if p.dtype.kind not in "fiu" or not p.dropna().between(0, 1).all():
            raise ValueError("Invalid probability, including on unscored rows")
    return {
        "schema": "horizon-five/evaluation/v1",
        "is_synthetic": True,
        "evaluation_sha256": meta["hashes"]["evaluation"],
        "threshold": THRESHOLD,
        "log_loss_clip": EPSILON,
        "overall": _section(frame, models),
        "folds": {str(k): _section(group, models) for k, group in frame.groupby("fold")},
    }
