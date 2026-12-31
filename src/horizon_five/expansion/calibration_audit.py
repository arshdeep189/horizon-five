"""Verify saved calibration forecasts on the registered clock before scoring them."""

import json
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from horizon_five.calibration import CLIP, FALLBACKS, Sigmoid
from horizon_five.data.controls import HORIZON, generate_control_market
from horizon_five.expansion.archive import _digest, _timing
from horizon_five.expansion.calibration_archive import REGISTRATION, STAGES, schedule
from horizon_five.expansion.clock import SYMBOLS, UNIVERSE, Block, grid
from horizon_five.expansion.protocol import CLOCK
from horizon_five.expansion.recalibration import LABELS
from horizon_five.expansion.recalibration_plan import FOLDS, PLAN_ID, verify_plan

BASE = (
    "fold",
    "as_of_at",
    "deadline",
    "label_end",
    "eligibility",
    "last_fit_signal",
    "training_cutoff",
    "frequency",
    "raw",
)
MAPPED = (
    *BASE,
    "last_calibration_signal",
    "calibration_cutoff",
    "mapping",
    "intercept",
    "slope",
    "policy",
)


def _read(folder: Path, hashes: dict) -> dict[str, pd.DataFrame]:
    if set(hashes) != set(STAGES):
        raise ValueError("Incomplete stage manifest")
    frames = {}
    for name in STAGES:
        raw = (folder / f"{name}.parquet").read_bytes()
        if _digest(raw) != hashes[name]:
            raise ValueError(f"Calibration checksum mismatch for {name}")
        frames[name] = pd.read_parquet(BytesIO(raw), engine="pyarrow").set_index(
            ["position", "symbol"]
        )
    return frames


def _check_block(
    frame: pd.DataFrame, obs: pd.DataFrame, train: Block, block: Block, signs: np.ndarray
) -> None:
    """Recreate native targets and training prevalence independently of the stored labels."""
    keys = grid(block.start, block.stop)
    origins, mature, deadline = _timing(block)
    train_labels = signs[train.start : train.stop - HORIZON]
    freq = (int(train_labels.sum()) + 1) / (train_labels.size + 2)
    truth = signs[block.start : block.stop - HORIZON].ravel()
    n = len(truth)
    columns = BASE if block.role == "calibration" else MAPPED
    if (
        tuple(frame) != columns
        or list(obs) != LABELS
        or not frame.index.equals(keys)
        or not obs.index.equals(keys)
        or frame[list(BASE)].isna().any().any()
        or not frame.fold.eq(block.fold).all()
        or not frame.as_of_at.eq(origins).all()
        or not frame.deadline.eq(deadline).all()
        or not frame.label_end.eq(keys.get_level_values("position") + HORIZON).all()
        or not frame.eligibility.eq("READY").all()
        or not frame.last_fit_signal.eq(train.scorable[-1]).all()
        or not frame.training_cutoff.eq(train.stop - 1).all()
        or not frame.frequency.eq(freq).all()
        or not frame.raw.between(0, 1).all()
    ):
        raise ValueError("Invalid calibration forecast grid, probability or chronology")
    if (
        obs[["reason", "outcome_status"]].isna().any().any()
        or not obs.reason.iloc[:n].eq("USED").all()
        or not obs.outcome_status.iloc[:n].eq("OBSERVED").all()
        or not obs.reason.iloc[n:].eq("OVERLAP").all()
        or not obs.outcome_status.iloc[n:].eq("OVERLAP").all()
        or obs.target.iloc[:n].isna().any()
        or not np.array_equal(obs.target.iloc[:n].to_numpy(), truth)
        or not obs.mature_at.iloc[:n].eq(mature).all()
        or obs.iloc[n:][["target", "mature_at"]].notna().any().any()
    ):
        raise ValueError("Invalid targets, maturity or exclusions")


def _mapping(frames: dict, cal: Block) -> Sigmoid:
    """Reapply the stored coefficients. The raw fallback must match even on unscored dates."""
    pred = frames["evaluation_forecasts"]
    fields = ["last_calibration_signal", "calibration_cutoff", "mapping", "policy"]
    if (
        pred[fields].isna().any().any()
        or not pred.last_calibration_signal.eq(cal.scorable[-1]).all()
        or not pred.calibration_cutoff.eq(cal.stop - 1).all()
        or pred.mapping.nunique() != 1
        or not pred.policy.between(0, 1).all()
    ):
        raise ValueError("Invalid calibration metadata or policy probability")
    status = str(pred.mapping.iloc[0])
    params = pred[["intercept", "slope"]]
    if status == "FITTED":
        if params.isna().any().any() or not params.nunique().eq(1).all():
            raise ValueError("Missing or changing sigmoid parameters")
        mapping = Sigmoid(status, float(pred.intercept.iloc[0]), float(pred.slope.iloc[0]))
        expected = mapping._apply(pred.raw)
        if not np.allclose(expected, pred.policy, atol=1e-12, rtol=0):
            raise ValueError("Policy differs from the recorded sigmoid")
        return mapping
    if status not in FALLBACKS or params.notna().any().any() or not pred.raw.equals(pred.policy):
        raise ValueError("Invalid identity fallback")
    y = frames["calibration_outcomes"].target.dropna().to_numpy(dtype=float)
    p = frames["calibration_forecasts"].raw.iloc[: len(y)].to_numpy().clip(CLIP, 1 - CLIP)
    # With an intercept, the sign of the logit/outcome covariance determines slope direction.
    z = np.log(p) - np.log1p(-p)
    if (
        (status == "SINGLE_CLASS") != (np.ptp(y) == 0)
        or (status != "SINGLE_CLASS" and (status == "CONSTANT") != (np.ptp(z) == 0))
        or (status == "NONPOSITIVE_SLOPE" and np.mean((y - y.mean()) * z) > 1e-8)
    ):
        raise ValueError("Unsupported fallback reason")
    return Sigmoid(status)


def read_paths(
    root: Path, plan: Path, receipt: str, *, study: bool
) -> Iterator[tuple[int, str, pd.DataFrame, list[Sigmoid]]]:
    """Load only known files in scheduled order. Any error blocks the complete report."""
    verify_plan(plan)
    seeds, cases = schedule(study)
    raw = (root / "manifest.json").read_bytes()
    if _digest(raw) != receipt:
        raise ValueError("Manifest receipt mismatch")
    doc = json.loads(raw)
    keys = {f"{s}/{c.name}/{b.fold}" for s in seeds for c in cases for b, _, _ in FOLDS}
    expected = {"manifest.json"} | {f"{key}/{name}.parquet" for key in keys for name in STAGES}
    if (
        doc["protocol"] != PLAN_ID
        or doc["registration"] != REGISTRATION
        or doc["study"] is not study
        or set(doc["files"]) != keys
        or {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} != expected
    ):
        raise ValueError("Incomplete or unregistered calibration archive")

    for seed in seeds:
        for case in cases:
            market = generate_control_market(
                CLOCK.size, seed=seed, effect=case.initial, universe=UNIVERSE
            )
            closes = market.bars.close.to_numpy().reshape(-1, len(SYMBOLS))
            signs = closes[HORIZON:] > closes[:-HORIZON]
            mappings, parts = [], []
            for train, cal, test in FOLDS:
                key = f"{seed}/{case.name}/{train.fold}"
                frames = _read(root / key, doc["files"][key])
                for block in (cal, test):
                    _check_block(
                        frames[f"{block.role}_forecasts"],
                        frames[f"{block.role}_outcomes"],
                        train,
                        block,
                        signs,
                    )
                mappings.append(_mapping(frames, cal))
                scores = frames["evaluation_forecasts"][["frequency", "raw", "policy"]].copy()
                scores["target"] = frames["evaluation_outcomes"].target
                parts.append(scores.loc[test.scorable[0] : test.scorable[-1]])
            yield seed, case.name, pd.concat(parts, verify_integrity=True), mappings
