"""Fit-only probability benchmarks. Inputs are raw, eligible Phase 8 feature rows."""

import warnings
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from horizon_five.walk_forward import Block, _schema

MODELS = ("frequency", "momentum", "logistic")
DIAGNOSTIC = "stock_frequency"
LOGISTIC = MappingProxyType(
    dict(
        C=1.0,
        solver="lbfgs",
        penalty="l2",
        max_iter=1000,
        tol=1e-8,
        random_state=42,
        class_weight=None,
    )
)


def _rate(y: pd.Series) -> float:
    """Laplace smoothing adds one positive and one negative pseudo-observation."""
    return (int(y.sum()) + 1) / (len(y) + 2)


@dataclass(frozen=True, slots=True)
class Baselines:
    """Pooled, momentum and per-stock rates plus a self-contained logistic pipeline."""

    pooled: float
    momentum: dict[bool, float]
    by_stock: dict[str, float]
    pipeline: Pipeline | None
    logistic_status: str

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        """Forecast without labels. Unknown groups use the pooled training probability."""
        _schema(x)
        if x.empty:
            raise ValueError("No forecast rows")
        up = x["log_return_5"].gt(0)
        frame = pd.DataFrame(index=x.index)
        frame["frequency"] = self.pooled
        frame["momentum"] = [self.momentum.get(v, self.pooled) for v in up]
        if self.pipeline is None:
            frame["logistic"] = np.nan
        else:
            probs = self.pipeline.predict_proba(x)[:, 1]
            if not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
                raise ValueError("Invalid logistic probability")
            frame["logistic"] = probs
        frame[DIAGNOSTIC] = [
            self.by_stock.get(s, self.pooled) for s in x.index.get_level_values("symbol")
        ]
        return frame


def logistic_pipeline(c: float) -> Pipeline:
    """Return a fresh training-only standardizer and L2 logistic model."""
    params = {**LOGISTIC, "C": c}
    return Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(**params))])


def fit_baselines(fit: Block, *, rates_only: bool = False) -> Baselines:
    """Use only the purged fitting block, never calibration or evaluation labels."""
    x, y = fit.x, fit.y
    _schema(x)
    if x.empty or not x.index.equals(y.index) or not y.isin([0, 1]).all():
        raise ValueError("Expected aligned, mature binary training labels")
    pooled = _rate(y)
    momentum = {bool(k): _rate(v) for k, v in y.groupby(x["log_return_5"].gt(0))}
    by_stock = {s: _rate(v) for s, v in y.groupby(level="symbol", observed=True)}
    if rates_only:
        return Baselines(pooled, momentum, by_stock, None, "RATES_ONLY")
    if y.nunique() != 2:
        return Baselines(pooled, momentum, by_stock, None, "SINGLE_CLASS")

    # Fit on unscaled rows once. Keep this scaler with the estimator for inference.
    pipe = logistic_pipeline(LOGISTIC["C"])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipe.fit(x, y.to_numpy(dtype=int))
    except ConvergenceWarning:
        return Baselines(pooled, momentum, by_stock, None, "NOT_CONVERGED")
    return Baselines(pooled, momentum, by_stock, pipe, "OK")
