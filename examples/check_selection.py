"""Offline nested-selection rehearsal. Only the engineering seed is available."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from horizon_five.data.controls import HORIZON, generate_control_market
from horizon_five.expansion.clock import SYMBOLS, UNIVERSE, Block, Clock, grid
from horizon_five.expansion.panel import prepare_panel
from horizon_five.expansion.selection import choose
from horizon_five.expansion.selection_plan import (
    CASES,
    DEVELOPMENT_SEEDS,
    ENGINEERING_SEED,
    MENU,
    NAMES,
    OUTER,
    TOLERANCE,
    inner_windows,
    outer_training,
    verify_selection,
)
from horizon_five.experiments import EPSILON

PLAN = Path(__file__).resolve().parents[1] / "docs" / "selection-protocol.json"


def rehearse(fold: int) -> None:
    """Generate only a prefix. Reconstruct validation labels from raw closes independently."""
    stop = outer_training(fold).stop
    clock = Clock(stop)
    weak = next(c for c in CASES if c.name == "weak")
    path = generate_control_market(
        stop, seed=ENGINEERING_SEED, effect=weak.initial, universe=UNIVERSE
    )
    panel = prepare_panel(clock, path)
    snapshots = {}

    def save(block: Block, frame: pd.DataFrame) -> None:
        if block in snapshots or {"target", "outcome_status", "reason"}.intersection(frame):
            raise ValueError("Duplicate or labeled validation forecasts")
        pd.testing.assert_index_equal(frame.index, grid(block.start, block.stop))
        snapshots[block] = frame.copy(deep=True)

    start = perf_counter()
    result = choose(panel, fold, save=save)
    elapsed = perf_counter() - start
    if tuple(snapshots) != inner_windows(fold) or result.cutoff != stop:
        raise ValueError("Selection history mismatch")
    closes = path.bars.close.to_numpy().reshape(stop, len(SYMBOLS))
    losses = []
    for report in result.windows:
        b = report.block
        part = closes[b.start : b.stop]
        truth = (part[HORIZON:] > part[:-HORIZON]).ravel()
        predictions = snapshots[b].iloc[: len(truth)]
        np.testing.assert_array_equal(
            predictions.label_end.to_numpy(),
            np.repeat(np.arange(b.start + HORIZON, b.stop), len(SYMBOLS)),
        )
        if report.last_fit_endpoint >= b.start or predictions.label_end.max() >= stop:
            raise ValueError("Unsafe label boundary")
        check = [
            log_loss(
                truth, np.clip(predictions[name].to_numpy(), EPSILON, 1 - EPSILON), labels=[0, 1]
            )
            for name in NAMES
        ]
        np.testing.assert_allclose(check, list(report.losses.values()), atol=1e-12, rtol=0)
        losses.append(check)
    mean = np.mean(losses, axis=0)
    np.testing.assert_allclose(mean, list(result.losses.values()), atol=1e-12, rtol=0)
    winner = np.flatnonzero(mean <= mean.min() + TOLERANCE)[0]
    if NAMES[winner] != result.selected:
        raise ValueError("Selection differs from the independent loss check")
    dates = sum(w.scored_dates for w in result.windows)
    print(
        f"PASS | Fold {fold} | History through {stop - 1} | Dates {dates}"
        f" | Scored per candidate {dates * len(SYMBOLS)} | Choice {result.selected}"
        f" | {elapsed:.2f} s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-folds", action="store_true", help="Check all five training prefixes")
    args = parser.parse_args()
    print(f"PROTOCOL | {verify_selection(PLAN)}")
    decisions = len(DEVELOPMENT_SEEDS) * len(CASES) * len(OUTER)
    print(
        f"PLAN | {len(MENU)} candidates | {decisions} decisions | {decisions * 3 * len(MENU)} fits"
    )
    print("REHEARSAL | Synthetic seed 42 | Weak signal | Inner validation only", flush=True)
    for block in OUTER if args.all_folds else OUTER[:1]:
        rehearse(block.fold)
    print("PASS | Losses and choices verified | No study seeds or outer scores")


if __name__ == "__main__":
    main()
