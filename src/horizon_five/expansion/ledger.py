"""Keep every requested decision. Attach labels only after recording evaluation forecasts."""

from collections.abc import Callable

import numpy as np
import pandas as pd

from horizon_five.data.controls import HORIZON
from horizon_five.expansion.clock import POLICY, SCHEMA, SYMBOLS, Block, grid
from horizon_five.expansion.panel import Panel


def decisions(panel: Panel, block: Block) -> pd.DataFrame:
    """Only scheduled keys, decision metadata and signal-time eligibility."""
    if block.stop > panel.clock.size:
        raise ValueError("Block exceeds the synthetic calendar")
    keys = grid(block.start, block.stop)
    flags = panel.eligibility.loc[block.start : block.stop - 1]
    if not flags.index.equals(keys) or flags.isna().any():
        raise ValueError("Incomplete decision audit")
    pos = keys.get_level_values("position")
    cutoffs = panel.clock.cutoffs
    ledger = flags.to_frame().copy()
    ledger["fold"] = block.fold
    ledger["role"] = block.role
    ledger["as_of_at"] = cutoffs.take(pos)
    ledger["label_end"] = pos + HORIZON
    ledger["deadline"] = cutoffs[block.stop - 1]
    ledger.attrs.update(
        calendar=panel.clock.identifier,
        policy=POLICY,
        schema=SCHEMA,
        is_synthetic=True,
        seed=panel.seed,
    )
    return ledger


def _grade(panel: Panel, block: Block, ledger: pd.DataFrame) -> pd.DataFrame:
    """Look up endpoints by their scheduled keys, strictly inside the block."""
    result = ledger.copy()
    keys = result.index
    begin = panel.bars.loc[keys]
    ends = grid(block.start + HORIZON, block.stop)
    # Relabel each observed endpoint with the only origin it can score.
    anchors = grid(block.start, block.stop - HORIZON)
    finish = panel.bars.loc[ends].set_axis(anchors).reindex(keys)
    start_at = panel.receipts.loc[keys]
    end_at = panel.receipts.loc[ends].set_axis(anchors).reindex(keys)
    outcome = pd.Series("OBSERVED", index=keys, dtype="string")
    outcome = outcome.mask(begin.volume.eq(0) | finish.volume.eq(0), "ZERO_VOLUME")
    outcome = outcome.mask(end_at > result.deadline, "LATE_ENDPOINT")
    outcome = outcome.mask(end_at.isna(), "MISSING_ENDPOINT")
    outcome = outcome.mask(start_at > result.as_of_at, "LATE_ANCHOR")
    outcome = outcome.mask(start_at.isna(), "MISSING_ANCHOR")
    outcome = outcome.mask(result.label_end.ge(block.stop), "OVERLAP")
    result["outcome_status"] = outcome
    reason = outcome.replace("OBSERVED", "USED")
    if block.role == "evaluation":
        reason = reason.mask(result.model_status.eq("FAILED"), "MODEL_FAILED")
    reason = reason.where(result.eligibility.eq("READY"), result.eligibility)
    result["reason"] = reason
    used = reason.eq("USED")
    # Native synthetic prices have no share actions. Compare closes directly for ties.
    result["mature_at"] = end_at.where(outcome.eq("OBSERVED"))
    result["target"] = finish.close.gt(begin.close).astype("Int8").where(used)
    return result


def learning_rows(panel: Panel, block: Block) -> pd.DataFrame:
    """Expose only mature labels for the requested fit or calibration window."""
    if block.role == "evaluation":
        raise ValueError("Record forecasts before evaluating")
    return _grade(panel, block, decisions(panel, block))


def record_evaluation(
    panel: Panel,
    block: Block,
    probabilities: pd.Series,
    *,
    model_id: str,
    save: Callable[[pd.DataFrame], None],
) -> pd.DataFrame:
    """Require exactly the ready keys. An explicit null probability marks a model failure.

    The caller must finish saving the independent forecast copy before returning.
    If saving fails, no evaluation outcomes are constructed.
    """
    if block.role != "evaluation" or not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Require evaluation role and a named forecast")
    rows = decisions(panel, block)
    ready = rows.eligibility.eq("READY")
    expected = rows.index[ready]
    if (
        not isinstance(probabilities, pd.Series)
        or not probabilities.index.equals(expected)
        or probabilities.index.names != expected.names
        or probabilities.dtype.kind != "f"
        or not probabilities.dropna().between(0, 1).all()
    ):
        raise ValueError(
            "Expected an aligned floating probability or explicit failure per ready key"
        )
    rows["model_id"] = model_id
    rows["probability_up"] = probabilities.reindex(rows.index)
    rows["forecast_available"] = rows.probability_up.notna()
    rows["model_status"] = np.select(
        [~ready.to_numpy(dtype=bool), rows.forecast_available.to_numpy(dtype=bool)],
        ["ABSTAINED", "ISSUED"],
        default="FAILED",
    )
    save(rows.copy(deep=True))
    return _grade(panel, block, rows)


def coverage(rows: pd.DataFrame, block: Block) -> dict:
    """Retain original positions of interior gaps. Tail exclusions are planned."""
    keys = grid(block.start, block.stop)
    if (
        block.role != "evaluation"
        or not rows.index.equals(keys)
        or not rows.fold.eq(block.fold).all()
        or not rows.role.eq(block.role).all()
        or not rows.label_end.equals(
            pd.Series(keys.get_level_values("position") + HORIZON, index=keys)
        )
        or rows[["reason", "model_status", "eligibility", "outcome_status"]].isna().any().any()
    ):
        raise ValueError("Inconsistent evaluation grid")

    ready = rows.eligibility.eq("READY").astype(bool)
    issued = rows.probability_up.notna()
    failed = ready & ~issued
    observed = rows.outcome_status.eq("OBSERVED").astype(bool)
    expected_reason = rows.outcome_status.mask(observed, "USED").mask(failed, "MODEL_FAILED")
    expected_reason = expected_reason.where(ready, rows.eligibility)
    if (
        not rows.target.notna().equals(issued & observed)
        or not rows.target.dropna().isin([0, 1]).all()
        or not rows.probability_up.dropna().between(0, 1).all()
        or not rows.forecast_available.equals(issued)
        or not rows.model_status.eq("ISSUED").astype(bool).equals(issued)
        or not rows.model_status.eq("ABSTAINED").astype(bool).equals(~ready)
        or not rows.model_status.eq("FAILED").astype(bool).equals(failed)
        or not rows.reason.eq(expected_reason).all()
        or not rows.mature_at.notna().equals(observed)
        or (rows.mature_at > rows.deadline).any()
    ):
        raise ValueError("Inconsistent evaluation scoring mask")
    crossing = rows.label_end.ge(block.stop)
    if not rows.outcome_status.eq("OVERLAP").astype(bool).equals(crossing):
        raise ValueError("Evaluation crosses its boundary")
    dates = rows.target.notna().groupby(level="position").sum()
    eligible_dates = dates.reindex(block.scorable)
    return {
        "scheduled": len(rows),
        "ready": int(rows.eligibility.eq("READY").sum()),
        "issued": int(rows.forecast_available.sum()),
        "failed": int(rows.model_status.eq("FAILED").sum()),
        "scored": int(rows.target.count()),
        "dates": int(eligible_dates.gt(0).sum()),
        "gaps": tuple(eligible_dates.index[eligible_dates.eq(0)]),
        "reasons": rows.reason.value_counts().to_dict(),
        "complete": bool(rows.forecast_available.all() and eligible_dates.eq(len(SYMBOLS)).all()),
    }
