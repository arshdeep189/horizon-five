"""Chronological model selection on the synthetic pilot. No final-test interface."""

import platform
from dataclasses import asdict

import numpy as np
import pandas as pd
import sklearn
import xgboost

from horizon_five.baselines import fit_baselines
from horizon_five.data.calendar import CALENDAR_ID
from horizon_five.data.universe import POLICY_ID
from horizon_five.evaluation import REFERENCES, evaluate
from horizon_five.experiments import Run, _digest, date_scores, validate_plans
from horizon_five.features import FEATURES, SCHEMA
from horizon_five.trees import DEFAULTS, FAMILIES, RECIPES, TOLERANCE, trial
from horizon_five.walk_forward import Fold, PreparedFold, prepare_fold

MODELS = (*REFERENCES, *FAMILIES)
PROTOCOL = "f86d06fd170fb6ef17b5ef0deae170136abe9912f669fec74509fb5ca6d48f6e"


def _losses(frame: pd.DataFrame) -> dict[str, float | None]:
    """Rank complete recipes by their mean date loss. Keep all dates paired."""
    observed = frame.loc[frame.target.notna()]
    return {
        r.name: None
        if observed.empty or frame[r.name].isna().any()
        else date_scores(observed.target, observed[r.name])["log_loss"]
        for r in RECIPES
    }


def nominate(losses: dict[str, float | None], family: str | None = None) -> str | None:
    """Prefer the first recipe within tolerance of the true minimum, without chaining ties."""
    valid = {
        r.name: losses[r.name]
        for r in RECIPES
        if (family is None or family == r.family) and losses.get(r.name) is not None
    }
    if not valid:
        return None
    cutoff = min(valid.values()) + TOLERANCE
    return next(name for name, loss in valid.items() if loss <= cutoff)


def _choice(prior: list[pd.DataFrame]) -> dict:
    """Only legally completed windows are passed in by the chronological driver."""
    scores = _losses(pd.concat(prior, verify_integrity=True)) if prior else {}
    chosen = {}
    defaults = []
    for family, default in zip(FAMILIES, DEFAULTS, strict=True):
        best = nominate(scores, family)
        if best is None:
            defaults.append(family)
        chosen[family] = best or default
    return {"previous_losses": scores, "defaulted": defaults, "chosen": chosen}


def _forecast(
    fold: PreparedFold, choices: dict[str, str], number: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Produce all forecasts before attaching any non-training outcomes."""
    future = pd.concat([fold.calibration.x, fold.evaluation.x], verify_integrity=True)
    rates = fit_baselines(fold.fit, rates_only=True)
    raw = rates.predict(future)[list(REFERENCES)].copy()
    records = {}
    for recipe in RECIPES:
        raw[recipe.name], records[recipe.name] = trial(recipe, fold.fit, future)
    for family in FAMILIES:
        raw[family] = raw[choices[family]]
    raw.insert(0, "fold", number)
    raw["reason"] = fold.audit.loc[raw.index, "reason"]
    calibration = raw.loc[fold.calibration.x.index].copy()
    evaluation = raw.loc[fold.evaluation.x.index].copy()
    calibration["target"] = fold.calibration.y
    evaluation["target"] = fold.evaluation.y
    for name, loss in _losses(evaluation).items():
        record = records[name]
        record["validation_log_loss"] = loss
        train = record["train_log_loss"]
        record["gap"] = None if loss is None else loss - train
    return calibration, evaluation, records


def run_search(x: pd.DataFrame, outcomes: pd.DataFrame, plans: tuple[Fold, ...]) -> Run:
    """Choose from past scores, refit on purged data and compare five forecasts."""
    validate_plans(plans)
    evaluations = []
    calibrations = []
    audit = []
    for i, plan in enumerate(plans):
        # The immediately preceding evaluation can be today's reserved calibration block.
        eligible = [j for j in range(i) if plans[j].stop <= plan.calibration]
        decision = _choice([evaluations[j] for j in eligible])
        fold = prepare_fold(x, outcomes, plan)
        cal, ev, records = _forecast(fold, decision["chosen"], i + 1)
        for frame in (cal, ev):
            frame["label_end"] = outcomes.loc[frame.index, "label_end"].dt.strftime("%Y-%m-%d")
        calibrations.append(cal)
        evaluations.append(ev)
        training = outcomes.loc[fold.fit.x.index]
        audit.append(
            {
                "fold": i + 1,
                "boundaries": {k: v.isoformat() for k, v in asdict(plan).items()},
                "fit_rows": len(training),
                "last_fit_endpoint": training.label_end.max().date().isoformat(),
                "last_fit_maturity": training.mature_at.max().isoformat(),
                "prior_folds": [j + 1 for j in eligible],
                **decision,
                "trials": records,
            }
        )

    forecasts = pd.concat(evaluations, verify_integrity=True)
    reserved = pd.concat(calibrations)
    fixed = _losses(forecasts)
    manifest = {
        "experiment": "horizon-five/trees/v1",
        "protocol_sha256_lf": PROTOCOL,
        "is_synthetic": True,
        "calibrated": False,
        "horizon": 5,
        "calendar": CALENDAR_ID,
        "eligibility_policy": POLICY_ID,
        "feature_schema": SCHEMA,
        "features": list(FEATURES),
        "outcomes_as_of": pd.Timestamp(outcomes.attrs["as_of"]).isoformat(),
        "historical_prior": [1, 1],
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "runtime": {
            "platform": platform.system(),
            "architecture": platform.machine(),
            "workers": 1,
            "clock": "perf_counter",
        },
        "hashes": {
            "features": _digest(x),
            "outcomes": _digest(outcomes),
            "calibration": _digest(reserved),
            "evaluation": _digest(forecasts),
        },
        "budget": len(RECIPES) * len(plans),
        "tie_tolerance": TOLERANCE,
        "configuration_order": [r.name for r in RECIPES],
        "configurations": {
            r.name: {"family": r.family, "parameters": r.parameters()} for r in RECIPES
        },
        "folds": audit,
        "fixed_recipe_losses": fixed,
        "development_nomination": nominate(fixed),
    }
    run = Run(forecasts, reserved, manifest)
    manifest["sequential"] = evaluate(run, MODELS)
    return run
