"""Finite CPU-only experiment space for the Phase 12 synthetic study."""

import warnings
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from xgboost.core import XGBoostError

from horizon_five.baselines import LOGISTIC, logistic_pipeline
from horizon_five.data.calendar import fifth_session
from horizon_five.experiments import date_scores
from horizon_five.walk_forward import Block, _schema

FAMILIES = ("logistic", "forest", "boosting")
DEFAULTS = ("lr_1", "rf_2", "xgb_1")
TOLERANCE = 0.0001


@dataclass(frozen=True, slots=True)
class Recipe:
    """A row of the frozen search table. Only one control varies per family."""

    name: str
    family: str
    value: float | int

    def parameters(self) -> dict:
        """Return fresh model settings for the manifest and estimator."""
        if self.family == "logistic":
            return {**LOGISTIC, "C": self.value}
        shared = dict(random_state=42, n_jobs=1, max_depth=self.value)
        if self.family == "forest":
            return dict(
                **shared,
                n_estimators=128,
                criterion="gini",
                bootstrap=True,
                max_features="sqrt",
                min_samples_leaf=5,
                oob_score=False,
            )
        if self.family != "boosting":
            raise ValueError("Unknown model family")
        return dict(
            **shared,
            n_estimators=60,
            learning_rate=0.05,
            min_child_weight=2,
            objective="binary:logistic",
            eval_metric="logloss",
            device="cpu",
            tree_method="hist",
            reg_lambda=1.0,
            reg_alpha=0.0,
            subsample=1.0,
            colsample_bytree=1.0,
        )

    def build(self) -> Pipeline | RandomForestClassifier | XGBClassifier:
        """Build an unfitted model. Trees use the raw, ordered feature columns."""
        params = self.parameters()
        if self.family == "logistic":
            return logistic_pipeline(params["C"])
        if self.family == "forest":
            return RandomForestClassifier(**params)
        return XGBClassifier(**params)


# Order also defines the simplicity preference for near ties.
RECIPES = (
    *(Recipe(f"lr_{c}", "logistic", c) for c in (0.1, 1, 10)),
    *(Recipe(f"rf_{depth}", "forest", depth) for depth in (2, 4, 6)),
    *(Recipe(f"xgb_{depth}", "boosting", depth) for depth in (1, 2, 3)),
)


def _positive(model, x: pd.DataFrame) -> np.ndarray:
    """Validate class order, shape and probability range before scoring."""
    probs = np.asarray(model.predict_proba(x), dtype=float)
    if (
        not np.array_equal(model.classes_, [0, 1])
        or probs.shape != (len(x), 2)
        or not np.isfinite(probs).all()
        or (probs < 0).any()
        or (probs > 1).any()
        or not np.allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1e-6)
    ):
        raise ValueError("Invalid class probabilities")
    return probs[:, 1]


def trial(recipe: Recipe, fit: Block, future: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Fit once and forecast unlabeled rows. Failures remain visible in the audit."""
    _schema(fit.x)
    _schema(future)
    if (
        fit.x.empty
        or future.empty
        or not fit.x.index.equals(fit.y.index)
        or not fit.y.isin([0, 1]).all()
    ):
        raise ValueError("Require training labels aligned with the purged feature rows")
    last_end = fifth_session(fit.x.index[-1][0].date())
    if last_end is None or last_end >= future.index[0][0].date():
        raise ValueError("Training labels overlap the forecast window")
    meta = {"fit_seconds": None, "predict_seconds": None, "train_log_loss": None}
    empty = np.full(len(future), np.nan)
    if fit.y.nunique() != 2:
        return empty, {**meta, "status": "SINGLE_CLASS"}
    try:
        model = recipe.build()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            start = perf_counter()
            model.fit(fit.x, fit.y.to_numpy(dtype=int))
            meta["fit_seconds"] = perf_counter() - start
        start = perf_counter()
        probabilities = _positive(model, future)
        meta["predict_seconds"] = perf_counter() - start
        fitted = pd.Series(_positive(model, fit.x), index=fit.x.index)
        meta["train_log_loss"] = date_scores(fit.y, fitted)["log_loss"]
    except (ConvergenceWarning, XGBoostError, ValueError, FloatingPointError) as exc:
        return empty, {
            **meta,
            "status": "FAILED",
            "error": type(exc).__name__,
            "message": str(exc)[:240],
        }
    return probabilities, {**meta, "status": "OK"}
