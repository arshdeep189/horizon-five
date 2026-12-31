"""Run the registered synthetic selection grid and persist forecasts before scoring."""

import json
import platform
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import sklearn
import xgboost

from horizon_five.data.controls import generate_control_market
from horizon_five.expansion.archive import _exclusive
from horizon_five.expansion.clock import UNIVERSE, Block, grid
from horizon_five.expansion.ledger import coverage, record_evaluation
from horizon_five.expansion.matrix import build_matrix
from horizon_five.expansion.panel import Panel, prepare_panel
from horizon_five.expansion.protocol import CLOCK, ENGINEERING_SEED
from horizon_five.expansion.scenarios import check_gaps
from horizon_five.expansion.selection import choose, forecast_menu
from horizon_five.expansion.selection_plan import (
    CASES,
    DEVELOPMENT_SEEDS,
    NAMES,
    SELECTION_ID,
    inner_windows,
    outer_training,
    verify_selection,
)

REGISTRATION = "44c03fc976ef12a6e655d2bf79c7d260de65cc56"
META = ("fold", "as_of_at", "label_end", "deadline", "eligibility")
METHODS = (*NAMES, "frequency", "selected")
OUTCOMES = ("target", "reason", "outcome_status", "mature_at")
EVALUATIONS = CLOCK.blocks()[2::3]


def schedule(study: bool) -> tuple:
    """Only the weak first fold on the engineering path is available in rehearsal."""
    if study:
        return DEVELOPMENT_SEEDS, CASES, EVALUATIONS
    return (ENGINEERING_SEED,), CASES[1:2], EVALUATIONS[:1]


def _encode(record: dict) -> bytes:
    return (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def validate_grid(data: pd.DataFrame, block: Block, *, outer: bool) -> None:
    """Keep labels out of forecast files and require all probabilities, including the tail."""
    methods = METHODS if outer else METHODS[:-1]
    if tuple(data) != (*META, *methods) or not data.index.equals(grid(block.start, block.stop)):
        raise ValueError("Unexpected forecast schema or keys")
    values = data[list(methods)].to_numpy(dtype=float)
    if data.isna().any().any() or not ((0 <= values) & (values <= 1)).all():
        raise ValueError("Missing or invalid forecast")


def _save(frame: pd.DataFrame) -> bytes:
    clean = frame.reset_index()
    clean.attrs.clear()
    return clean.to_parquet(
        index=False,
        engine="pyarrow",
        compression="zstd",
        use_dictionary=False,
        use_byte_stream_split=list(frame.select_dtypes(include="float").columns),
    )


def _decision(folder: Path, panel: Panel, x: pd.DataFrame, block: Block) -> dict[str, str]:
    """Close the two inner windows and save the nomination before refitting the menu."""
    hashes = {}
    windows = inner_windows(block.fold)

    def write(name: str, data: bytes) -> None:
        hashes[name] = _exclusive(folder / name, data)

    def inner(window: Block, data: pd.DataFrame) -> None:
        validate_grid(data, window, outer=False)
        write(f"inner-{windows.index(window) + 1}.parquet", _save(data))

    choice = choose(panel, block.fold, save=inner)
    write("choice.json", _encode(asdict(choice)))
    fit = outer_training(block.fold)
    forecasts = forecast_menu(panel, x, fit, block)
    forecasts["selected"] = forecasts[choice.selected]

    def outer(rows: pd.DataFrame) -> None:
        data = rows[list(META)].join(forecasts, validate="one_to_one")
        validate_grid(data, block, outer=True)
        write("outer.parquet", _save(data))

    rows = record_evaluation(panel, block, forecasts.selected, model_id=choice.selected, save=outer)
    write("outcomes.parquet", _save(rows[list(OUTCOMES)]))
    if not coverage(rows, block)["complete"]:
        raise ValueError("Incomplete outer evaluation grid")
    return hashes


def _run_seed(root: Path, seed: int, study: bool) -> dict[str, dict]:
    seeds, cases, evaluations = schedule(study)
    if seed not in seeds:
        raise ValueError("Seed outside selection plan")
    base = generate_control_market(CLOCK.size, seed=seed, universe=UNIVERSE)
    result = {}
    for case in cases:
        path = generate_control_market(
            CLOCK.size, seed=seed, effect=case.initial, universe=UNIVERSE
        )
        check_gaps(base, path, case)
        panel = prepare_panel(CLOCK, path)
        batch = build_matrix(panel)
        if not batch.audit.eq("READY").all():
            raise ValueError("Incomplete outer features")
        for block in evaluations:
            key = f"{seed}/{case.name}/{block.fold}"
            result[key] = _decision(root / key, panel, batch.values, block)
    return result


def run_grid(
    root: Path,
    plan: Path,
    *,
    study: bool,
    workers: int = 1,
    progress: Callable[[int], None] = print,
) -> str:
    """Parallelize independent seeds only. A failure leaves evidence without a receipt."""
    verify_selection(plan)
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("Use 1 to 8 independent workers")
    seeds, _, _ = schedule(study)
    root.mkdir(parents=True, exist_ok=False)
    start = datetime.now(UTC).isoformat()
    files = {}
    failures = {}
    with ProcessPoolExecutor(
        max_workers=min(workers, len(seeds)), mp_context=get_context("spawn")
    ) as pool:
        jobs = {seed: pool.submit(_run_seed, root, seed, study) for seed in seeds}
        for seed, job in jobs.items():
            try:
                files.update(job.result())
            except Exception as exc:
                failures[str(seed)] = f"{type(exc).__name__}: {exc}"
                _exclusive(root / f"failure-{seed}.json", _encode({str(seed): failures[str(seed)]}))
            else:
                progress(seed)
    if failures:
        raise ValueError(f"Incomplete study. Review failed seeds {list(failures)}")
    manifest = {
        "protocol": SELECTION_ID,
        "registration": REGISTRATION,
        "study": study,
        "started": start,
        "completed": datetime.now(UTC).isoformat(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "files": files,
    }
    return _exclusive(root / "manifest.json", _encode(manifest))
