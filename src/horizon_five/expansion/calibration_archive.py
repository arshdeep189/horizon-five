"""Write-once forecast evidence for the registered synthetic calibration comparison."""

import json
import platform
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import sklearn

from horizon_five.data.controls import generate_control_market
from horizon_five.expansion.archive import _exclusive
from horizon_five.expansion.clock import UNIVERSE
from horizon_five.expansion.nested import _save
from horizon_five.expansion.panel import Panel, prepare_panel
from horizon_five.expansion.protocol import CLOCK, ENGINEERING_SEED
from horizon_five.expansion.recalibration import run_fold
from horizon_five.expansion.recalibration_plan import (
    CASES,
    FOLDS,
    PLAN_ID,
    STUDY_SEEDS,
    verify_plan,
)
from horizon_five.expansion.scenarios import check_gaps

REGISTRATION = "f46a96815df46fb1435cb0c2533c8f1be929deaa"
STAGES = (
    "calibration_forecasts",
    "calibration_outcomes",
    "evaluation_forecasts",
    "evaluation_outcomes",
)


def schedule(study: bool) -> tuple:
    """Rehearsal exercises all five weak engineering folds, including raw fallbacks."""
    if type(study) is not bool:
        raise ValueError("Choose study or rehearsal explicitly")
    if study:
        return STUDY_SEEDS, CASES
    return (ENGINEERING_SEED,), CASES[1:2]


def _encode(data: dict) -> bytes:
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _write_fold(folder: Path, panel: Panel, fold: int) -> dict[str, str]:
    hashes = {}

    def save(stage: str, frame: pd.DataFrame) -> None:
        if len(hashes) >= len(STAGES) or stage != STAGES[len(hashes)]:
            raise ValueError("Unexpected calibration write order")
        hashes[stage] = _exclusive(folder / f"{stage}.parquet", _save(frame))

    run_fold(panel, fold, save=save)
    if tuple(hashes) != STAGES:
        raise ValueError("Missing calibration evidence")
    return hashes


def create(root: Path, plan: Path, *, study: bool, progress: Callable[[int], None] = print) -> str:
    """Preserve any failed attempt and never substitute seeds or overwrite a previous run."""
    verify_plan(plan)
    seeds, cases = schedule(study)
    root.mkdir(parents=True, exist_ok=False)
    files = {}
    started = datetime.now(UTC).isoformat()
    for seed in seeds:
        key = str(seed)
        try:
            base = generate_control_market(CLOCK.size, seed=seed, universe=UNIVERSE)
            for case in cases:
                key = f"{seed}/{case.name}"
                path = generate_control_market(
                    CLOCK.size, seed=seed, effect=case.initial, universe=UNIVERSE
                )
                check_gaps(base, path, case)
                panel = prepare_panel(CLOCK, path)
                for train, _, _ in FOLDS:
                    key = f"{seed}/{case.name}/{train.fold}"
                    files[key] = _write_fold(root / key, panel, train.fold)
        except Exception as exc:
            error = {"at": key, "error": f"{type(exc).__name__}: {exc}"}
            _exclusive(root / "failure.json", _encode(error))
            raise ValueError(f"Incomplete calibration run at {key}") from exc
        progress(seed)
    manifest = {
        "registration": REGISTRATION,
        "protocol": PLAN_ID,
        "study": study,
        "started": started,
        "completed": datetime.now(UTC).isoformat(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "sklearn": sklearn.__version__,
        },
        "files": files,
    }
    return _exclusive(root / "manifest.json", _encode(manifest))
