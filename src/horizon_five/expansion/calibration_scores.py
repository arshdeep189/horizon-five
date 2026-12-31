"""Paired, equal-date losses and descriptive probability diagnostics for synthetic paths."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from horizon_five.calibration import Sigmoid
from horizon_five.evaluation import _calibration_line, _reliability
from horizon_five.expansion.calibration_archive import REGISTRATION
from horizon_five.expansion.calibration_audit import read_paths
from horizon_five.expansion.clock import SYMBOLS, grid
from horizon_five.expansion.protocol import DRAWS
from horizon_five.expansion.recalibration_plan import (
    CASES,
    FOLDS,
    PLAN_ID,
    RESAMPLE_SEED,
    STUDY_SEEDS,
    TOLERANCE,
)
from horizon_five.experiments import EPSILON

METHODS = ("raw", "policy", "frequency")
PAIRS = (("policy", "raw"), ("raw", "frequency"), ("policy", "frequency"))
DATES = sum(len(test.scorable) for _, _, test in FOLDS)


def score_path(seed: int, case: str, rows: pd.DataFrame, mappings: list[Sigmoid]) -> dict:
    """Scored rows have twelve stocks per date. Retain fallback folds in every comparison."""
    keys = [grid(b.start, b.scorable[-1] + 1) for _, _, b in FOLDS]
    if (
        len(mappings) != len(FOLDS)
        or not rows.index.equals(keys[0].append(keys[1:]))
        or not rows.target.isin([0, 1]).all()
    ):
        raise ValueError("Require every scored key and fold")
    y = rows.target.to_numpy(dtype=int)
    p = rows[list(METHODS)].to_numpy(dtype=float)
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid probabilities")
    safe = p.clip(EPSILON, 1 - EPSILON)
    loss = -np.where(y[:, None], np.log(safe), np.log1p(-safe))
    brier = (y[:, None] - p) ** 2
    result = {
        "seed": seed,
        "case": case,
        "rows": len(rows),
        "dates": DATES,
        "mappings": [dict(fold=i, **asdict(m)) for i, m in enumerate(mappings, 1)],
    }
    for name, scores in (("log_loss", loss), ("brier", brier)):
        matrix = scores.reshape(DATES, len(SYMBOLS), len(METHODS))
        means = matrix.mean(axis=1).mean(axis=0)
        path = dict(zip(METHODS, means.tolist(), strict=True))
        for a, b in PAIRS:
            diff = matrix[:, :, METHODS.index(a)] - matrix[:, :, METHODS.index(b)]
            path[f"{a}_minus_{b}"] = float(diff.mean(axis=1).mean())
        result[name] = path
    diagnostics = {}
    for j, method in enumerate(METHODS[:2]):
        prob = p[:, j]
        line = _calibration_line(y, prob) if np.ptp(y) > 0 else {"status": "SINGLE_CLASS"}
        diagnostics[method] = {
            "line": line,
            "bins": _reliability(y, prob, rows.index.get_level_values("position")),
        }
    result["diagnostics"] = diagnostics
    return result


def decision(mean: float, low: float, high: float) -> dict:
    """Distinguish the interval sign from the registered minimum mean improvement."""
    if not np.isfinite([mean, low, high]).all() or low > high:
        raise ValueError("Invalid primary estimates")
    verdict = "LOWER_LOSS" if high < 0 else "HIGHER_LOSS" if low > 0 else "INCONCLUSIVE"
    prefer = "POLICY" if high < 0 and mean < -TOLERANCE else "RAW"
    return {"mean": mean, "low": low, "high": high, "result": verdict, "preference": prefer}


def primary(paths: list[dict]) -> dict:
    """Resample only whole weak-case seed differences, after checking the full schedule."""
    expected = [(s, c.name) for s in STUDY_SEEDS for c in CASES]
    if [(r["seed"], r["case"]) for r in paths] != expected or any(
        r["dates"] != DATES
        or r["rows"] != DATES * len(SYMBOLS)
        or not np.isfinite([*r["log_loss"].values(), *r["brier"].values()]).all()
        for r in paths
    ):
        raise ValueError("Incomplete paired paths")
    delta = np.array([r["log_loss"]["policy_minus_raw"] for r in paths if r["case"] == "weak"])
    rng = np.random.Generator(np.random.PCG64(RESAMPLE_SEED))
    draw = rng.integers(0, len(delta), size=(DRAWS, len(delta)))
    lo, hi = np.quantile(delta[draw].mean(axis=1), [0.025, 0.975], method="linear")
    return decision(float(delta.mean()), float(lo), float(hi))


def evaluate(root: Path, plan: Path, receipt: str, *, study: bool) -> dict:
    """Recompute the full record from verified forecasts. Diagnostic fits never affect them."""
    paths = [score_path(*part) for part in read_paths(root, plan, receipt, study=study)]
    return {
        "registration": REGISTRATION,
        "protocol": PLAN_ID,
        "receipt": receipt,
        "primary": primary(paths) if study else None,
        "paths": paths,
    }
