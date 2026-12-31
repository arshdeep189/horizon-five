"""One monotone sigmoid per chronological calibration block, with explicit identity fallbacks."""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from horizon_five.targets import _keys

CLIP = 1e-6
SETTINGS = dict(C=1.0, penalty="l2", solver="lbfgs", tol=1e-9, max_iter=1000, random_state=42)


FALLBACKS = ("SINGLE_CLASS", "CONSTANT", "NONPOSITIVE_SLOPE", "NOT_CONVERGED")


def _logit(p: pd.Series) -> np.ndarray:
    """The caller validates keys against its own calendar before using this kernel."""
    if p.empty or p.dtype.kind not in "fiu" or p.isna().any() or not p.between(0, 1).all():
        raise ValueError("Require complete probabilities in [0, 1]")
    safe = np.clip(p.to_numpy(dtype=float), CLIP, 1 - CLIP)
    return np.log(safe) - np.log1p(-safe)


@dataclass(frozen=True, slots=True)
class Sigmoid:
    """A positive slope preserves ranking. A fallback passes the original values through."""

    status: str
    intercept: float | None = None
    slope: float | None = None

    def transform(self, p: pd.Series) -> pd.Series:
        """Apply a frozen mapping without reading any evaluation outcomes."""
        _keys(p.index)
        return self._apply(p)

    def _apply(self, p: pd.Series) -> pd.Series:
        """Apply to probabilities on an already validated session grid."""
        values = _logit(p)
        if self.status in FALLBACKS:
            return p.copy()
        if (
            self.status != "FITTED"
            or self.slope is None
            or self.slope <= 0
            or self.intercept is None
            or not np.isfinite([self.slope, self.intercept]).all()
        ):
            raise ValueError("Invalid fitted sigmoid")
        score = self.intercept + self.slope * values
        return pd.Series(np.exp(-np.logaddexp(0.0, -score)), index=p.index, name=p.name)


def fit_sigmoid(p: pd.Series, y: pd.Series) -> Sigmoid:
    """Fit on a single purged calibration block. No threshold or model search."""
    _keys(p.index)
    return _fit_aligned(p, y)


def _fit_aligned(p: pd.Series, y: pd.Series) -> Sigmoid:
    """Shared numerical fit after the caller has validated the session grid."""
    logits = _logit(p)
    if not p.index.equals(y.index) or not y.isin([0, 1]).all():
        raise ValueError("Require aligned mature calibration labels")
    if y.nunique() != 2:
        return Sigmoid("SINGLE_CLASS")
    if np.ptp(logits) == 0:
        return Sigmoid("CONSTANT")
    estimator = LogisticRegression(**SETTINGS)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            estimator.fit(logits[:, None], y.to_numpy(dtype=int))
    except ConvergenceWarning:
        return Sigmoid("NOT_CONVERGED")
    slope = float(estimator.coef_[0, 0])
    intercept = float(estimator.intercept_[0])
    if not np.isfinite([slope, intercept]).all():
        raise ValueError("Nonfinite calibration parameters")
    if slope <= 0:
        return Sigmoid("NONPOSITIVE_SLOPE")
    return Sigmoid("FITTED", intercept, slope)
