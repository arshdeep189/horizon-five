"""Read saved synthetic forecasts without fitting. Reconstruct labels from native closes."""

import json
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from horizon_five.data.controls import HORIZON, generate_control_market
from horizon_five.expansion.archive import _digest, _timing
from horizon_five.expansion.clock import FIRST, SYMBOLS, UNIVERSE, Block
from horizon_five.expansion.nested import (
    METHODS,
    OUTCOMES,
    REGISTRATION,
    schedule,
    validate_grid,
)
from horizon_five.expansion.protocol import CLOCK, DRAWS
from horizon_five.expansion.selection import nominate
from horizon_five.expansion.selection_plan import (
    CASES,
    DEVELOPMENT_SEEDS,
    NAMES,
    SELECTION_ID,
    SELECTION_RNG,
    inner_windows,
    outer_training,
    verify_selection,
)
from horizon_five.experiments import EPSILON

FILES = ("inner-1.parquet", "inner-2.parquet", "choice.json", "outer.parquet", "outcomes.parquet")


def _read(folder: Path, hashes: dict) -> tuple[dict, dict]:
    """Read only known paths. Verify the exact bytes before deserializing them."""
    if set(hashes) != set(FILES):
        raise ValueError("Missing or extra decision file")
    data = {}
    for name in FILES:
        raw = (folder / name).read_bytes()
        if _digest(raw) != hashes[name]:
            raise ValueError(f"Evidence checksum mismatch in {folder.name}/{name}")
        data[name] = raw
    choice = json.loads(data.pop("choice.json"))
    frames = {
        name: pd.read_parquet(BytesIO(buf), engine="pyarrow").set_index(["position", "symbol"])
        for name, buf in data.items()
    }
    return choice, frames


def _check_forecasts(
    frame: pd.DataFrame, block: Block, signs: np.ndarray, *, outer: bool
) -> np.ndarray:
    """Check the clock and the expanding frequency using only pre-boundary labels."""
    validate_grid(frame, block, outer=outer)
    origins, _, deadline = _timing(block)
    stop = outer_training(block.fold).stop if outer else block.start
    fit = signs[FIRST : stop - HORIZON]
    if (
        not frame.fold.eq(block.fold).all()
        or not frame.eligibility.eq("READY").all()
        or not frame.label_end.eq(frame.index.get_level_values("position") + HORIZON).all()
        or not frame.as_of_at.eq(origins).all()
        or not frame.deadline.eq(deadline).all()
        or not frame.frequency.eq((int(fit.sum()) + 1) / (fit.size + 2)).all()
    ):
        raise ValueError("Forecast chronology or frequency mismatch")
    return signs[block.start : block.stop - HORIZON].reshape(-1, 1)


def _log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    bounded = np.clip(p, EPSILON, 1 - EPSILON)
    return -np.where(y, np.log(bounded), np.log1p(-bounded))


def _compare(saved: dict, scores: dict) -> None:
    if set(saved) != set(scores) or any(
        not np.isclose(saved[k], v, atol=1e-12, rtol=0) for k, v in scores.items()
    ):
        raise ValueError("Inner loss mismatch")


def _replay(choice: dict, frames: dict, fold: int, signs: np.ndarray) -> str:
    """Recompute the nomination before consulting the saved outer predictions."""
    windows = inner_windows(fold)
    if (
        choice["fold"] != fold
        or choice["cutoff"] != outer_training(fold).stop
        or len(choice["windows"]) != len(windows)
    ):
        raise ValueError("Invalid training boundary or inner window count")
    losses = []
    for i, block in enumerate(windows, 1):
        saved = choice["windows"][i - 1]
        if (
            saved["block"] != asdict(block)
            or saved["last_fit_signal"] != block.start - HORIZON - 1
            or saved["last_fit_endpoint"] != block.start - 1
            or saved["scored_dates"] != len(block.scorable)
        ):
            raise ValueError("Invalid inner chronology")
        frame = frames[f"inner-{i}.parquet"]
        y = _check_forecasts(frame, block, signs, outer=False)
        p = frame[list(NAMES)].iloc[: len(y)].to_numpy(dtype=float)
        loss = _log_loss(y, p).reshape(-1, len(SYMBOLS), len(NAMES)).mean(axis=1)
        _compare(saved["losses"], dict(zip(NAMES, loss.mean(axis=0), strict=True)))
        losses.append(loss)
    scores = dict(zip(NAMES, np.concatenate(losses).mean(axis=0), strict=True))
    _compare(choice["losses"], scores)
    name = nominate(scores)
    if choice["selected"] != name or nominate(choice["losses"]) != name:
        raise ValueError("Incorrect selection")
    return name


def _outer(
    frames: dict, block: Block, signs: np.ndarray, name: str
) -> tuple[np.ndarray, np.ndarray]:
    pred, obs = frames["outer.parquet"], frames["outcomes.parquet"]
    y = _check_forecasts(pred, block, signs, outer=True)
    _, mature, _ = _timing(block)
    n = len(y)
    if (
        not pred.selected.equals(pred[name])
        or tuple(obs) != OUTCOMES
        or not obs.index.equals(pred.index)
        or obs[["reason", "outcome_status"]].isna().any().any()
        or not obs.reason.iloc[:n].eq("USED").all()
        or not obs.outcome_status.iloc[:n].eq("OBSERVED").all()
        or not obs.reason.iloc[n:].eq("OVERLAP").all()
        or not obs.outcome_status.iloc[n:].eq("OVERLAP").all()
        or obs.target.iloc[:n].isna().any()
        or not np.array_equal(obs.target.iloc[:n].to_numpy(), y.ravel())
        or not obs.mature_at.iloc[:n].eq(mature).all()
        or obs.iloc[n:][["target", "mature_at"]].notna().any().any()
    ):
        raise ValueError("Invalid selected forecast, target or maturity mask")
    p = pred[list(METHODS)].iloc[:n].to_numpy(dtype=float)
    return _log_loss(y, p), (y - p) ** 2


def audit(root: Path, plan: Path, receipt: str, *, study: bool) -> pd.DataFrame:
    """Return one record per complete paired path and case. Never skip a failed seed."""
    verify_selection(plan)
    raw = (root / "manifest.json").read_bytes()
    if _digest(raw) != receipt:
        raise ValueError("Manifest receipt mismatch")
    record = json.loads(raw)
    seeds, cases, blocks = schedule(study)
    keys = {f"{s}/{c.name}/{b.fold}" for s in seeds for c in cases for b in blocks}
    if (
        record["protocol"] != SELECTION_ID
        or record["registration"] != REGISTRATION
        or record["study"] is not study
        or set(record["files"]) != keys
        or {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        != {"manifest.json"} | {f"{key}/{f}" for key in keys for f in FILES}
    ):
        raise ValueError("Invalid registration or incomplete archive")
    rows = []
    for seed in seeds:
        for case in cases:
            path = generate_control_market(
                CLOCK.size, seed=seed, effect=case.initial, universe=UNIVERSE
            )
            closes = path.bars.close.to_numpy().reshape(CLOCK.size, len(SYMBOLS))
            signs = closes[HORIZON:] > closes[:-HORIZON]
            row = {"seed": seed, "case": case.name}
            losses, briers = [], []
            for block in blocks:
                key = f"{seed}/{case.name}/{block.fold}"
                choice, frames = _read(root / key, record["files"][key])
                name = _replay(choice, frames, block.fold, signs)
                row[f"fold_{block.fold}"] = name
                loss, brier = _outer(frames, block, signs, name)
                losses.append(loss)
                briers.append(brier)
            for metric, parts in (("loss", losses), ("brier", briers)):
                values = np.concatenate(parts).reshape(-1, len(SYMBOLS), len(METHODS))
                means = values.mean(axis=1).mean(axis=0)
                for j, method in enumerate(METHODS):
                    row[f"{metric}_{method}"] = means[j]
                    diff = values[:, :, j] - values[:, :, 0]
                    row[f"{metric}_{method}_vs_reference"] = diff.mean(axis=1).mean()
                paired = values[:, :, -1] - values[:, :, -2]
                row[f"{metric}_selected_vs_frequency"] = paired.mean(axis=1).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def primary(records: pd.DataFrame) -> tuple[float, float, float]:
    """Weak selected minus reference. Resample whole seed differences in protocol order."""
    expected = [(s, c.name) for s in DEVELOPMENT_SEEDS for c in CASES]
    if list(zip(records.seed, records.case, strict=True)) != expected:
        raise ValueError("Require the full ordered selection study")
    weak = records.loc[records.case.eq("weak"), "loss_selected_vs_reference"].to_numpy(dtype=float)
    if not np.isfinite(weak).all():
        raise ValueError("Nonfinite paired loss")
    rng = np.random.Generator(np.random.PCG64(SELECTION_RNG))
    draws = rng.integers(0, len(weak), size=(DRAWS, len(weak)))
    means = weak[draws].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975], method="linear")
    return float(weak.mean()), float(lo), float(hi)
