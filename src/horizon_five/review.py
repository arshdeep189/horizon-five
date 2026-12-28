"""Chronological calibration and exploratory explanations for the synthetic study."""

from dataclasses import asdict

import pandas as pd

from horizon_five.calibration import CLIP, SETTINGS, fit_sigmoid
from horizon_five.evaluation import evaluate
from horizon_five.experiments import Run, _digest, daily_scores
from horizon_five.explain import GROUPS, correlations, explain_family
from horizon_five.study import MODELS, run_search
from horizon_five.trees import FAMILIES, RECIPES, TOLERANCE
from horizon_five.walk_forward import Fold, PreparedFold, prepare_fold

PLAN_HASH = "a466d1ad53f88141c7a79255dcec3d75001b8434215b426d381d6a71f842d826"
ALL_MODELS = (*MODELS, *(f"{family}_policy" for family in FAMILIES))


def _paired(frame: pd.DataFrame, family: str) -> dict | None:
    """Compute daily policy-minus-raw score differences over the same stock dates."""
    known = frame.loc[frame.target.notna()]
    if known.empty:
        return None
    raw = daily_scores(known.target, known[family])
    after = daily_scores(known.target, known[f"{family}_policy"])
    delta = after - raw
    return {
        "dates": len(raw),
        "rows": len(known),
        **delta.mean().to_dict(),
        "daily": {t.date().isoformat(): row for t, row in delta.to_dict("index").items()},
    }


def _check_block(fold: PreparedFold, ev: pd.DataFrame, cal: pd.DataFrame) -> None:
    """Recheck both roles using independently reconstructed purged blocks."""
    for frame, block in ((ev, fold.evaluation), (cal, fold.calibration)):
        if not frame.index.equals(block.x.index) or not frame.target.equals(block.y):
            raise ValueError("Original and reconstructed fold roles differ")
        if frame[list(FAMILIES)].isna().any().any():
            raise ValueError("Cannot compare an incomplete base model")


def _review_fold(
    source: Run, decision: dict, fold: PreparedFold, outcomes: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    number = decision["fold"]
    ev = source.evaluation.loc[source.evaluation.fold.eq(number)].copy()
    cal = source.calibration.loc[source.calibration.fold.eq(number)]
    _check_block(fold, ev, cal)
    if not ev.target.notna().any():
        raise ValueError("No mature evaluation targets in the window")
    record = {
        "fold": number,
        "chosen": decision["chosen"],
        "boundaries": decision["boundaries"],
        "prior_folds": decision["prior_folds"],
        "last_fit_endpoint": decision["last_fit_endpoint"],
        "last_fit_maturity": decision["last_fit_maturity"],
        "calibration_rows": len(cal),
        "calibration_positives": int(cal.target.sum()),
        "last_calibration_endpoint": cal.label_end.max(),
        "last_calibration_maturity": outcomes.loc[cal.index, "mature_at"].max().isoformat(),
        "fit_correlations": correlations(fold.fit),
        "families": {},
    }
    # Generate every probability before running diagnostics that inspect this fold's outcomes.
    for family in FAMILIES:
        mapping = fit_sigmoid(cal[family], fold.calibration.y)
        ev[f"{family}_policy"] = mapping.transform(ev[family])
        record["families"][family] = {"mapping": asdict(mapping)}
    recipes = {r.name: r for r in RECIPES}
    for family in FAMILIES:
        selected = recipes[decision["chosen"][family]]
        details = explain_family(selected, fold, ev[family], cal[family])
        record["families"][family].update(details, change=_paired(ev, family))
    return ev, record


def _summary(frame: pd.DataFrame, folds: list[dict], family: str) -> dict:
    fitted = [f["fold"] for f in folds if f["families"][family]["mapping"]["status"] == "FITTED"]
    change = _paired(frame, family)
    # Each diagnostic accepts exactly ten equally weighted scored dates per fold.
    effects = {}
    for group in GROUPS:
        rows = [f["families"][family]["effects"][group] for f in folds]
        effects[group] = {
            metric: sum(r[metric] for r in rows) / len(rows) for metric in ("ablation", "exchange")
        }
    return {
        "applied_folds": fitted,
        "change": change,
        "fitted_only": _paired(frame.loc[frame.fold.isin(fitted)], family),
        "development_preference": "policy" if change["log_loss"] < -TOLERANCE else "raw",
        "effects": effects,
    }


def run_review(x: pd.DataFrame, outcomes: pd.DataFrame, plans: tuple[Fold, ...]) -> Run:
    """Reproduce Phase 12, calibrate only on reserved rows and audit all three families."""
    source = run_search(x, outcomes, plans)
    meta = source.manifest
    records = []
    frames = []
    for decision, plan in zip(meta["folds"], plans, strict=True):
        fold = prepare_fold(x, outcomes, plan)
        ev, record = _review_fold(source, decision, fold, outcomes)
        frames.append(ev)
        records.append(record)
    ledger = pd.concat(frames, verify_integrity=True)
    manifest = {
        "experiment": "horizon-five/calibration/v1",
        "protocol_sha256_lf": PLAN_HASH,
        "source_protocol": meta["protocol_sha256_lf"],
        "source_hashes": meta["hashes"],
        "hashes": {**meta["hashes"], "evaluation": _digest(ledger)},
        "is_synthetic": True,
        "horizon": 5,
        "calibration_type": "sigmoid_with_identity_fallback",
        "sigmoid_settings": dict(SETTINGS),
        "logit_clip": CLIP,
        "raw_tie_tolerance": TOLERANCE,
        "groups": {k: list(v) for k, v in GROUPS.items()},
        "folds": records,
        "summary": {k: _summary(ledger, records, k) for k in FAMILIES},
        **{
            k: meta[k]
            for k in (
                "calendar",
                "eligibility_policy",
                "feature_schema",
                "features",
                "outcomes_as_of",
                "versions",
                "configurations",
            )
        },
    }
    run = Run(ledger, source.calibration, manifest)
    manifest["scores"] = evaluate(run, ALL_MODELS)
    return run
