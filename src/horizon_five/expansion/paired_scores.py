"""Equal-date losses, paired seed inference and exploratory diagnostics."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from horizon_five.data.controls import reference_probability
from horizon_five.expansion.archive import open_archive, read_seed
from horizon_five.expansion.clock import SYMBOLS, UNIVERSE
from horizon_five.expansion.protocol import (
    BOOTSTRAP_SEED,
    COUNT,
    DRAWS,
    MODELS,
    SCENARIOS,
    SEEDS,
    Scenario,
)
from horizon_five.experiments import EPSILON


@dataclass(frozen=True, slots=True)
class Evidence:
    """One row per requested seed, including failed seeds. Only complete studies get an interval."""

    paired: pd.DataFrame
    methods: pd.DataFrame
    slices: pd.DataFrame
    interval: tuple[float, float] | None


def paired_interval(paired: pd.DataFrame) -> tuple[float, float]:
    """Draw whole records. Differencing before resampling preserves each pair."""
    if tuple(paired.index) != SEEDS or not paired.status.eq("OK").all():
        raise ValueError("Require the complete registered seed sequence")
    changes = (paired.strong - paired.null).to_numpy(dtype=float)
    if not np.isfinite(changes).all():
        raise ValueError("Missing paired loss")
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draw = rng.integers(0, len(SEEDS), size=(DRAWS, len(SEEDS)))
    means = changes[draw].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975], method="linear")
    return float(lo), float(hi)


def _classification(y: np.ndarray, p: np.ndarray) -> dict:
    predicted = p >= 0.5
    tp = int((predicted & y).sum())
    fp = int((predicted & ~y).sum())
    fn = int((~predicted & y).sum())
    tn = len(y) - tp - fp - fn
    both = 0 < tp + fn < len(y)
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2 if both else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "average_precision": average_precision_score(y, p) if both else None,
        "roc_auc": roc_auc_score(y, p) if both else None,
    }


def _groups(rows: pd.DataFrame, model: str, p: np.ndarray, case: Scenario):
    # Grouping uses only the specified diagnostics. No group changes a forecast.
    bins = np.searchsorted([0.2, 0.4, 0.6, 0.8], p, side="right")
    for i in range(5):
        yield "reliability", str(i), bins == i, None
    if model == "count_logistic" and case.initial == case.subsequent:
        counts = rows[COUNT].to_numpy()
        for k in range(6):
            yield "count", str(k), counts == k, reference_probability(k, effect=case.initial)
    if model == "logistic":
        confidence = np.maximum(p, 1 - p)
        groups = np.searchsorted([0.6, 0.7], confidence, side="right")
        for group, label in enumerate(("LOW", "MID", "HIGH")):
            yield "confidence", label, groups == group, None
        symbols = rows.index.get_level_values("symbol")
        sectors = symbols.map(UNIVERSE.get)
        for symbol in SYMBOLS:
            yield "stock", symbol, symbols == symbol, None
        for sector in sorted(set(UNIVERSE.values())):
            yield "sector", sector, sectors == sector, None


def score_case(seed: int, case: Scenario, frame: pd.DataFrame) -> tuple[list, list]:
    """Input has passed the on-disk fold checks. No date may lose part of its cross-section."""
    rows = frame.dropna(subset=["target"])
    sizes = rows.groupby(level="position").size()
    if len(sizes) != case.folds * 195 or not sizes.eq(len(SYMBOLS)).all():
        raise ValueError("Unbalanced scoring schedule")
    y = rows.target.to_numpy(dtype=bool)
    p = rows[list(MODELS)].to_numpy(dtype=float)
    bounded = np.clip(p, EPSILON, 1 - EPSILON)
    loss = -np.where(y[:, None], np.log(bounded), np.log1p(-bounded))
    delta = loss - loss[:, :1]
    # read_seed validated position-major order and all twelve symbols.
    daily = loss.reshape(-1, len(SYMBOLS), len(MODELS)).mean(axis=1)
    diff = delta.reshape(-1, len(SYMBOLS), len(MODELS)).mean(axis=1)
    methods, slices = [], []
    for j, model in enumerate(MODELS):
        prob = p[:, j]
        key = {"seed": seed, "case": case.name, "model": model}
        methods.append(
            {
                **key,
                "rows": len(y),
                "dates": len(daily),
                "loss": daily[:, j].mean(),
                "minus_frequency": diff[:, j].mean(),
                "minus_momentum": (daily[:, j] - daily[:, 1]).mean(),
                "first_fold_loss": daily[:195, j].mean(),
                "brier": ((prob - y) ** 2).mean(),
                **_classification(y, prob),
            }
        )
        for kind, value, mask, theory in _groups(rows, model, prob, case):
            n = int(mask.sum())
            slices.append(
                {
                    **key,
                    "slice": kind,
                    "value": value,
                    "n": n,
                    "theory": theory,
                    "mean_p": prob[mask].mean() if n else None,
                    "up_rate": y[mask].mean() if n else None,
                    "accuracy": ((prob[mask] >= 0.5) == y[mask]).mean() if n else None,
                    "loss": loss[mask, j].mean() if n else None,
                    "minus_frequency": delta[mask, j].mean() if n else None,
                    "contribution": delta[mask, j].sum() / len(y),
                }
            )
    return methods, slices


def _contrasts(seed: int, methods: list[dict]) -> dict:
    lookup = {(m["case"], m["model"]): m for m in methods}
    result = {"seed": seed, "status": "OK"}
    for case in ("null", "weak", "strong"):
        primary = lookup[case, "logistic"]
        result[case] = primary["minus_frequency"]
        result[f"{case}_logistic"] = primary["loss"]
        result[f"{case}_frequency"] = lookup[case, "frequency"]["loss"]
        result[f"{case}_count"] = lookup[case, "count_logistic"]["minus_frequency"]
    result["change"] = result["strong"] - result["null"]
    for switch in ("disappearance", "reversal"):
        for model in MODELS:
            result[f"{switch}_{model}"] = (
                lookup[switch, model]["first_fold_loss"]
                - lookup["strong", model]["first_fold_loss"]
            )
    return result


def evaluate(root: Path, plan: Path, *, study: bool, receipt: str | None = None) -> Evidence:
    """Rebuild statistics only from verified saved grids. Never rerun a failed seed."""
    manifest = open_archive(root, plan, study=study, receipt=receipt)
    paired, methods, slices = [], [], []
    for entry in manifest["records"]:
        seed = entry["seed"]
        if entry["error"] is not None:
            paired.append({"seed": seed, "status": "FAILED", "error": entry["error"]})
            continue
        try:
            grids = read_seed(root, seed, entry["files"])
            seed_methods, seed_slices = [], []
            for case in SCENARIOS:
                scores, groups = score_case(seed, case, grids[case.name])
                seed_methods.extend(scores)
                seed_slices.extend(groups)
            contrast = _contrasts(seed, seed_methods)
        except Exception as exc:
            paired.append({"seed": seed, "status": "INVALID", "error": str(exc)})
            continue
        paired.append(contrast)
        methods.extend(seed_methods)
        slices.extend(seed_slices)
    records = pd.DataFrame(paired).set_index("seed")
    interval = paired_interval(records) if study and records.status.eq("OK").all() else None
    return Evidence(records, pd.DataFrame(methods), pd.DataFrame(slices), interval)
