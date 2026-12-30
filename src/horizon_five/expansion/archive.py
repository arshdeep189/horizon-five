"""Local, write-once development archives. Recheck the planned grid on every read."""

import hashlib
import json
import platform
from collections.abc import Callable
from datetime import UTC, datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import sklearn

from horizon_five.data.controls import HORIZON
from horizon_five.expansion.clock import SYMBOLS, Block, grid
from horizon_five.expansion.protocol import (
    CLOCK,
    COUNT,
    ENGINEERING_SEED,
    MODELS,
    PROTOCOL_ID,
    SCENARIOS,
    SEEDS,
    SWITCH,
    verify_protocol,
)
from horizon_five.expansion.trial import PAIRS, file_key, simulate, validate_probabilities

REGISTRATION = "68856b1d5f01a886cbf53c1f089f77ee1633490d"
KEYS = ["position", "symbol"]


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _exclusive(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)
    if path.read_bytes() != data:
        raise OSError("Saved bytes differ from original")
    return _digest(data)


def _expected(seed: int) -> set[str]:
    return {
        file_key(seed, case.name, fold, kind)
        for case in SCENARIOS
        for fold in range(1, case.folds + 1)
        for kind in ("forecasts", "outcomes")
    }


@lru_cache(maxsize=5)
def _timing(block: Block) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex, pd.Timestamp]:
    dates = CLOCK.cutoffs
    origins = dates[block.start : block.stop].repeat(len(SYMBOLS))
    endpoints = CLOCK.closes[block.start + HORIZON : block.stop] + pd.Timedelta(minutes=15)
    return origins, endpoints.repeat(len(SYMBOLS)), dates[block.stop - 1]


def validate_fold(pred: pd.DataFrame, outcomes: pd.DataFrame, train: Block, block: Block) -> None:
    """Check exact position, timing and outcome masks independently of the simulator."""
    keys = grid(block.start, block.stop)
    start, mature, deadline = _timing(block)
    n = len(mature)
    if (
        not pred.index.equals(keys)
        or not outcomes.index.equals(keys)
        or pred.isna().any().any()
        or not pred.model_status.eq("ISSUED").all()
        or not pred.eligibility.eq("READY").all()
        or not pred.half.eq(0.5).all()
        or pred.frequency.nunique() != 1
        or pred.momentum.nunique() > 2
        or not pred[COUNT].isin(range(HORIZON + 1)).all()
        or not pred.fit_rows.eq(len(train.scorable) * len(SYMBOLS)).all()
        or not pred.last_training_signal.eq(train.scorable[-1]).all()
        or not pred.training_cutoff.eq(train.stop - 1).all()
        or pred.training_id.nunique() != 1
        or not pred.training_id.str.fullmatch("[0-9a-f]{64}").all()
        or not pred.label_end.eq(keys.get_level_values("position") + HORIZON).all()
        or not pred.as_of_at.eq(start).all()
        or not pred.deadline.eq(deadline).all()
    ):
        raise ValueError("Invalid forecast grid or fit metadata")
    validate_probabilities(pred[list(MODELS)])
    if (
        outcomes[["reason", "outcome_status"]].isna().any().any()
        or not outcomes.reason.iloc[:n].eq("USED").all()
        or not outcomes.reason.iloc[n:].eq("OVERLAP").all()
        or not outcomes.outcome_status.iloc[:n].eq("OBSERVED").all()
        or not outcomes.outcome_status.iloc[n:].eq("OVERLAP").all()
        or not outcomes.target.iloc[:n].isin([0, 1]).all()
        or not outcomes.mature_at.iloc[:n].eq(mature).all()
        or outcomes.iloc[n:][["target", "mature_at"]].notna().any().any()
    ):
        raise ValueError("Invalid maturity mask or outcome")


def read_seed(root: Path, seed: int, hashes: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Only derive paths from the protocol. Compare file bytes before decoding."""
    if set(hashes) != _expected(seed):
        raise ValueError("Incomplete paired grid")

    def read(name: str, fold: int, kind: str) -> pd.DataFrame:
        key = file_key(seed, name, fold, kind)
        data = (root / key).read_bytes()
        if _digest(data) != hashes[key]:
            raise ValueError(f"Checksum mismatch for {key}")
        rows = pd.read_parquet(BytesIO(data), engine="pyarrow").set_index(KEYS)
        if (
            not rows.index.is_unique
            or rows[["seed", "scenario", "fold"]].isna().any().any()
            or not (rows.seed.eq(seed) & rows.scenario.eq(name) & rows.fold.eq(fold)).all()
        ):
            raise ValueError("Invalid seed, case or fold identity")
        return rows

    results = {}
    for case in SCENARIOS:
        chunks = []
        for train, block in PAIRS[: case.folds]:
            pred = read(case.name, block.fold, "forecasts")
            outcomes = read(case.name, block.fold, "outcomes")
            validate_fold(pred, outcomes, train, block)
            chunk = pred[["fold", "training_id", COUNT, *MODELS]].copy()
            chunk["target"] = outcomes.target
            if case.fit_source != case.name:
                source = results[case.fit_source]
                cols = ["training_id", *MODELS]
                pd.testing.assert_frame_equal(
                    chunk.loc[SWITCH - 1, cols], source.loc[SWITCH - 1, cols], check_exact=True
                )
            chunks.append(chunk)
        results[case.name] = pd.concat(chunks, verify_integrity=True)
    return results


def _create_seed(root: Path, seed: int) -> dict:
    hashes = {}

    def save(key: str, data: bytes) -> None:
        hashes[key] = _exclusive(root / key, data)

    try:
        simulate(seed, save)
        read_seed(root, seed, hashes)
    except Exception as exc:
        # One broken seed suppresses inference. Retain all other scheduled records.
        return {"seed": seed, "files": hashes, "error": f"{type(exc).__name__}: {exc}"}
    return {"seed": seed, "files": hashes, "error": None}


def create_archive(
    root: Path, plan: Path, *, study: bool, progress: Callable[[str], None] = print
) -> str:
    """Run either the whole registered sequence or the isolated engineering fixture."""
    verify_protocol(plan)
    root.mkdir(parents=True, exist_ok=False)
    seeds = SEEDS if study else (ENGINEERING_SEED,)
    records = []
    manifest = {
        "revision": REGISTRATION,
        "protocol": PROTOCOL_ID,
        "mode": "study" if study else "rehearsal",
        "started": datetime.now(UTC).isoformat(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "records": records,
    }
    for i, seed in enumerate(seeds, 1):
        result = _create_seed(root, seed)
        records.append(result)
        state = result["error"] or "verified"
        progress(f"{i}/{len(seeds)} | {seed} | {state}")
    manifest["finished"] = datetime.now(UTC).isoformat()
    manifest["complete"] = all(r["error"] is None for r in records)
    receipt = _exclusive(root / "manifest.json", json.dumps(manifest, indent=2).encode())
    _exclusive(root / "receipt.txt", receipt.encode())
    return receipt


def open_archive(root: Path, plan: Path, *, study: bool, receipt: str | None = None) -> dict:
    """Validate the local receipt and, when available, an independently retained copy."""
    verify_protocol(plan)
    data = (root / "manifest.json").read_bytes()
    actual = _digest(data)
    if (root / "receipt.txt").read_text() != actual or (receipt is not None and receipt != actual):
        raise ValueError("Manifest receipt mismatch")
    manifest = json.loads(data)
    seeds = SEEDS if study else (ENGINEERING_SEED,)
    if (
        manifest["protocol"] != PROTOCOL_ID
        or manifest["revision"] != REGISTRATION
        or manifest["mode"] != ("study" if study else "rehearsal")
        or tuple(r["seed"] for r in manifest["records"]) != seeds
        or manifest["complete"] != all(r["error"] is None for r in manifest["records"])
    ):
        raise ValueError("Inconsistent manifest, mode or seed order")
    return manifest
