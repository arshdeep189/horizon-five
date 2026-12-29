"""Reproducible development forecasts and equal-date scores for synthetic baselines."""

import json
import platform
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from horizon_five.baselines import DIAGNOSTIC, LOGISTIC, MODELS, fit_baselines
from horizon_five.data.calendar import CALENDAR_ID
from horizon_five.data.storage import _publish
from horizon_five.data.universe import POLICY_ID
from horizon_five.features import FEATURES, SCHEMA
from horizon_five.targets import _keys
from horizon_five.walk_forward import Fold, prepare_fold

EPSILON = 1e-15


def daily_scores(target: pd.Series, probability: pd.Series) -> pd.DataFrame:
    """Compute equal-stock losses per date before any time aggregation."""
    _keys(target.index)
    if target.empty or not target.index.equals(probability.index) or not target.isin([0, 1]).all():
        raise ValueError("Expected paired binary outcomes and probabilities")
    y = target.to_numpy(dtype=float)
    p = probability.to_numpy(dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected finite probabilities in [0, 1]")
    clipped = np.clip(p, EPSILON, 1 - EPSILON)
    losses = pd.DataFrame(
        {
            "log_loss": -np.where(y == 1, np.log(clipped), np.log1p(-clipped)),
            "brier": (p - y) ** 2,
        },
        index=target.index,
    )
    return losses.groupby(level="date").mean()


def date_scores(target: pd.Series, probability: pd.Series) -> dict[str, float]:
    """Equal-weight stocks within each date, then equal-weight the dates."""
    return daily_scores(target, probability).mean().to_dict()


def _scores(frame: pd.DataFrame) -> dict:
    observed = frame.loc[frame.target.notna()]
    return {
        name: None
        if observed.empty or frame[name].isna().any()
        else date_scores(observed.target, observed[name])
        for name in (*MODELS, DIAGNOSTIC)
    }


def _digest(frame: pd.DataFrame) -> str:
    data = frame.to_csv(lineterminator="\n", float_format="%.17g", na_rep="NA")
    return sha256(data.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Run:
    """Probability ledgers, kept separate by role. No serialized estimators."""

    evaluation: pd.DataFrame
    calibration: pd.DataFrame
    manifest: dict

    def save(self, root: Path) -> Path:
        """Write one immutable, self-contained JSON file in a trusted local directory."""
        if root.is_symlink() or root.is_junction():
            raise ValueError("Use a regular run directory")
        payload = {"manifest": self.manifest}
        for role, frame in (("evaluation", self.evaluation), ("calibration", self.calibration)):
            if _digest(frame) != self.manifest["hashes"][role]:
                raise ValueError("Forecast ledger changed since scoring")
            records = frame.reset_index()
            records["date"] = records["date"].dt.strftime("%Y-%m-%d")
            payload[role] = records.astype(object).where(records.notna(), None).to_dict("records")
        data = json.dumps(payload, sort_keys=True, allow_nan=False, indent=2).encode()
        key = sha256(data).hexdigest()
        root.mkdir(parents=True, exist_ok=True)
        prefix = {
            "horizon-five/trees/v1": "trees",
            "horizon-five/calibration/v1": "calibration",
            "horizon-five/uncertainty/v1": "uncertainty",
        }.get(self.manifest.get("experiment"), "baselines")
        path = root / f"{prefix}-{key}.json"
        _publish(path, data, key)
        return path


def validate_plans(plans: tuple[Fold, ...]) -> None:
    """Require a common fit origin and strictly expanding, disjoint evaluation blocks."""
    if not plans or any(
        a.stop > b.evaluation or a.start != b.start or a.calibration >= b.calibration
        for a, b in zip(plans[:-1], plans[1:], strict=True)
    ):
        raise ValueError("Require expanding folds with non-overlapping evaluation dates")


def run_baselines(x: pd.DataFrame, outcomes: pd.DataFrame, plans: tuple[Fold, ...]) -> Run:
    """Fit fresh benchmarks for each fold, then attach labels only after prediction."""
    validate_plans(plans)
    calibration = []
    evaluation = []
    reports = []
    for number, plan in enumerate(plans, 1):
        fold = prepare_fold(x, outcomes, plan)
        fitted = fit_baselines(fold.fit)
        for block, ledger in ((fold.calibration, calibration), (fold.evaluation, evaluation)):
            frame = fitted.predict(block.x)
            frame.insert(0, "fold", number)
            frame["target"] = block.y
            frame["reason"] = fold.audit.loc[block.x.index, "reason"]
            frame["label_end"] = outcomes.loc[block.x.index, "label_end"].dt.strftime("%Y-%m-%d")
            ledger.append(frame)
        labels = outcomes.loc[fold.fit.x.index]
        reports.append(
            {
                "fold": number,
                "boundaries": {k: v.isoformat() for k, v in asdict(plan).items()},
                "fit_rows": len(labels),
                "fit_positives": int(labels.target.sum()),
                "last_fit_endpoint": labels.label_end.max().date().isoformat(),
                "last_fit_maturity": labels.mature_at.max().isoformat(),
                "calibration_rows": len(fold.calibration.x),
                "predictions": len(fold.evaluation.x),
                "scored": int(fold.evaluation.y.count()),
                "frequency": fitted.pooled,
                "momentum_rates": {
                    "positive": fitted.momentum.get(True, fitted.pooled),
                    "nonpositive": fitted.momentum.get(False, fitted.pooled),
                },
                "logistic_status": fitted.logistic_status,
                "metrics": _scores(evaluation[-1]),
            }
        )
    forecasts = pd.concat(evaluation, verify_integrity=True)
    # Calibration dates can recur across different fits. Fold number disambiguates them.
    reserved = pd.concat(calibration)
    manifest = {
        "experiment": "horizon-five/synthetic-baselines/v1",
        "is_synthetic": True,
        "calibrated": False,
        "calendar": CALENDAR_ID,
        "eligibility_policy": POLICY_ID,
        "feature_schema": SCHEMA,
        "features": list(FEATURES),
        "horizon": 5,
        "outcomes_as_of": pd.Timestamp(outcomes.attrs["as_of"]).isoformat(),
        "historical_prior": [1, 1],
        "logistic": dict(LOGISTIC),
        "log_loss_clip": EPSILON,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        },
        "hashes": {
            "features": _digest(x),
            "outcomes": _digest(outcomes),
            "evaluation": _digest(forecasts),
            "calibration": _digest(reserved),
        },
        "folds": reports,
        "metrics": _scores(forecasts),
        "scored": int(forecasts.target.count()),
        "predictions": len(forecasts),
        "scored_dates": forecasts.loc[forecasts.target.notna()]
        .index.get_level_values("date")
        .nunique(),
    }
    return Run(forecasts, reserved, manifest)
