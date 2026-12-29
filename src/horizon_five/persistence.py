"""Trusted, data-only snapshots of the frozen development logistic pipeline."""

import json
import math
import platform
import re
from dataclasses import dataclass
from datetime import date
from functools import cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from horizon_five.baselines import LOGISTIC, fit_baselines
from horizon_five.data.calendar import CALENDAR_ID, forecast_cutoff
from horizon_five.data.catalog import _json
from horizon_five.data.storage import _publish, _verified_bytes
from horizon_five.data.universe import POLICY_ID, WINDOW
from horizon_five.evidence import LOCK_HASH, read_lock
from horizon_five.experiments import _digest
from horizon_five.features import FEATURES, SCHEMA
from horizon_five.pilot import DAYS, PLANS, SEED, SYMBOLS, Pilot, development_pilot, receipt
from horizon_five.targets import build_targets, training_mask
from horizon_five.walk_forward import Block, _check_labels, stack_features

TARGET = "positive_5_session_close_return_split_bonus_ex_cash"
KIND = "synthetic_development_replay"
SOURCE = "phase9_synthetic_seed42"
SCALER = "StandardScaler"
BUNDLE_SCHEMA = "horizon-five/raw-logistic/v1"


def digest(data: bytes) -> str:
    """Use full content addresses for both model and prediction records."""
    return sha256(data).hexdigest()


def check_id(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a full lowercase SHA-256 identifier")


def directory(root: Path) -> Path:
    """The caller controls the trusted parent. Do not follow a redirected output folder."""
    if root.is_symlink() or root.is_junction():
        raise ValueError("Expected a regular local directory")
    return root


@cache
def _versions() -> tuple:
    names = ("horizon-five", "quantlens", "numpy", "pandas", "scipy", "scikit-learn", "pyarrow")
    return (("python", platform.python_version()), *((name, version(name)) for name in names))


@cache
def _implementation() -> str:
    """Identify the installed implementation even for an uncommitted or archived checkout."""
    root = Path(__file__).parent
    modules = (
        "pilot",
        "persistence",
        "inference",
        "baselines",
        "targets",
        "walk_forward",
        "features",
        "data/calendar",
        "data/market",
        "data/synthetic",
        "data/adjustments",
        "data/universe",
        "data/validation",
    )
    parts = {m: digest((root / f"{m}.py").read_text(encoding="utf-8").encode()) for m in modules}
    return digest(_json(parts).encode())


def fitting_days(fold_id: int) -> pd.DatetimeIndex:
    """Only the fixed development windows exist here."""
    if type(fold_id) is not int or fold_id not in range(1, len(PLANS) + 1):
        raise ValueError("Unknown development fold")
    plan = PLANS[fold_id - 1]
    return DAYS[(DAYS >= pd.Timestamp(plan.start)) & (DAYS < pd.Timestamp(plan.calibration))]


@dataclass(frozen=True, slots=True)
class Bundle:
    """A binary logistic score and its fitted preprocessing, without executable payloads."""

    fold_id: int
    training_snapshot_id: str
    source_commit: str | None
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float

    def __post_init__(self) -> None:
        fitting_days(self.fold_id)
        check_id(self.training_snapshot_id)
        if self.source_commit is not None and (
            not isinstance(self.source_commit, str)
            or not re.fullmatch("[0-9a-f]{40}", self.source_commit)
        ):
            raise ValueError("Invalid source commit")
        for values in (self.mean, self.scale, self.coefficients):
            if type(values) is not tuple or len(values) != len(FEATURES):
                raise ValueError("Incompatible parameter dimensions")
        numbers = (*self.mean, *self.scale, *self.coefficients, self.intercept)
        if (
            any(type(v) is not float or not math.isfinite(v) for v in numbers)
            or min(self.scale) <= 0
        ):
            raise ValueError("Invalid numeric model state")

    @property
    def training_cutoff(self) -> date:
        """Latest observed outcome session, strictly before the unused calibration window."""
        return fitting_days(self.fold_id)[-1].date()

    def serialize(self) -> bytes:
        """Canonical encoding. Reconstruct invariant metadata during loading."""
        fit = fitting_days(self.fold_id)
        plan = PLANS[self.fold_id - 1]
        record = {
            "schema": BUNDLE_SCHEMA,
            "scope": KIND,
            "source": SOURCE,
            "is_synthetic": True,
            "source_commit": self.source_commit,
            "implementation_sha256_lf": _implementation(),
            "versions": dict(_versions()),
            "lock_sha256_lf": LOCK_HASH,
            "seed": SEED,
            "calendar": CALENDAR_ID,
            "universe": SYMBOLS,
            "policy": POLICY_ID,
            "features": FEATURES,
            "feature_version": SCHEMA,
            "lookback": WINDOW,
            "horizon_sessions": 5,
            "target_definition": TARGET,
            "threshold": 0.5,
            "decision": "08:30 Asia/Kolkata before next session",
            "fold_id": self.fold_id,
            "training_snapshot_id": self.training_snapshot_id,
            "training_start": plan.start.isoformat(),
            "last_fit_signal": fit[-6].date().isoformat(),
            "training_cutoff": self.training_cutoff.isoformat(),
            "latest_label_available_at": receipt(self.training_cutoff).isoformat(),
            "fit_by": forecast_cutoff(self.training_cutoff).isoformat(),
            "fit_rows": (len(fit) - 5) * len(SYMBOLS),
            "calibration": None,
            "reserved_unused": [plan.calibration.isoformat(), plan.evaluation.isoformat()],
            "valid_signals": [plan.evaluation.isoformat(), plan.stop.isoformat()],
            "preprocessing": SCALER,
            "mean": self.mean,
            "scale": self.scale,
            "recipe": "lr_1",
            "parameters": dict(LOGISTIC),
            "calibration_policy": "raw",
            "classes": [0, 1],
            "coefficients": self.coefficients,
            "intercept": self.intercept,
        }
        return _json(record).encode()

    @property
    def model_version(self) -> str:
        return digest(self.serialize())

    def save(self, root: Path) -> str:
        """Return the expected digest for an independent reload."""
        directory(root).mkdir(parents=True, exist_ok=True)
        data = self.serialize()
        key = digest(data)
        _publish(root / f"{key}.json", data, key)
        return key


def load_bundle(root: Path, expected: str) -> Bundle:
    """Use an ID from a trusted record. A checksum alone cannot authenticate the producer."""
    check_id(expected)
    data = _verified_bytes(directory(root) / f"{expected}.json", expected)
    try:
        r = json.loads(data)
        model = Bundle(
            r["fold_id"],
            r["training_snapshot_id"],
            r["source_commit"],
            tuple(r["mean"]),
            tuple(r["scale"]),
            tuple(r["coefficients"]),
            r["intercept"],
        )
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("Malformed development bundle") from exc
    if model.serialize() != data:
        raise ValueError("Incompatible versions, protocol, schema or noncanonical bundle")
    return model


def _fit_fold(
    panel: Pilot, x: pd.DataFrame, fold_id: int, commit: str | None
) -> tuple[Bundle, Pipeline]:
    """Construct labels only from the fitting prefix. The last five signals cannot mature."""
    days = fitting_days(fold_id)
    cutoff = days[-1].date()
    fit_x = x.loc[days[0] : days[-1]]
    expected = pd.MultiIndex.from_product([days, SYMBOLS], names=["date", "symbol"])
    if not fit_x.index.equals(expected):
        raise ValueError("Development fitting data incomplete")
    bars = panel.bars.loc[: days[-1]]
    stamps = {d: receipt(d.date()) for d in DAYS if d <= days[-1]}
    available = pd.Series([stamps[t] for t, _ in bars.index], index=bars.index)
    outcomes = build_targets(
        bars, forecasts=expected, available_at=available, books=panel.books, as_of=receipt(cutoff)
    )
    _check_labels(outcomes)
    train = training_mask(
        outcomes, boundary=PLANS[fold_id - 1].calibration, fit_at=forecast_cutoff(cutoff)
    )
    used = outcomes.loc[train]
    if (
        not used.index.equals(expected[: -5 * len(SYMBOLS)])
        or used.label_end.max().date() != cutoff
        or used.mature_at.max() != receipt(cutoff)
    ):
        raise ValueError("Unexpected maturity or purge in development fold")
    block = Block(fit_x.loc[train], used.target)
    fit = fit_baselines(block)
    pipe = fit.pipeline
    if pipe is None:
        raise ValueError(f"Cannot persist logistic model: {fit.logistic_status}")
    scaler, classifier = pipe["scale"], pipe["model"]
    snapshot = digest(
        _json({"features": _digest(block.x), "mature_labels": _digest(used)}).encode()
    )
    model = Bundle(
        fold_id,
        snapshot,
        commit,
        tuple(scaler.mean_.tolist()),
        tuple(scaler.scale_.tolist()),
        tuple(classifier.coef_[0].tolist()),
        float(classifier.intercept_[0]),
    )
    return model, pipe


def fit_development(
    docs: Path, *, source_commit: str | None
) -> tuple[tuple[Bundle, Pipeline], ...]:
    """Fit four training-only candidates. In-memory sklearn references are for parity only."""
    read_lock(docs)
    panel = development_pilot()
    days = fitting_days(len(PLANS))
    x = stack_features(panel.history(t.date()).features() for t in days)
    return tuple(_fit_fold(panel, x, k, source_commit) for k in range(1, len(PLANS) + 1))
