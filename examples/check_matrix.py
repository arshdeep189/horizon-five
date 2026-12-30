"""Offline engineering benchmark. Use --full-reference for every QuantLens window."""

import argparse
import tracemalloc
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from horizon_five.baselines import logistic_pipeline
from horizon_five.data.controls import HORIZON
from horizon_five.data.market import generate_market
from horizon_five.expansion.clock import FIRST, SYMBOLS, UNIVERSE, Block, Clock, grid
from horizon_five.expansion.ledger import coverage, learning_rows, record_evaluation
from horizon_five.expansion.matrix import build_matrix
from horizon_five.expansion.panel import Panel, prepare_panel
from horizon_five.features import FEATURES, FeatureBatch

TOLERANCE = 1e-12


@contextmanager
def measure(name: str, rows: int, trace: bool) -> Iterator[None]:
    """Separate elapsed time from the cost of tracking allocations."""
    if trace:
        tracemalloc.start()
    try:
        start = perf_counter()
        yield
        elapsed = perf_counter() - start
        if trace:
            peak = tracemalloc.get_traced_memory()[1]
            print(f"MEMORY | {name} | Peak traced {peak / 2**20:.2f} MiB")
        else:
            print(f"TIME | {name} | Rows {rows} | {elapsed:.4f} s | {rows / elapsed:,.0f} rows/s")
    finally:
        if trace:
            tracemalloc.stop()


def check_labels(panel: Panel, block: Block, ledger: pd.DataFrame) -> None:
    """Independent direct-slice oracle for this complete native-price fixture."""
    keys = grid(block.start, block.stop)
    pd.testing.assert_index_equal(ledger.index, keys)
    raw = panel.bars.close.to_numpy().reshape(panel.clock.size, len(SYMBOLS))
    closes = raw[block.start : block.stop]
    signs = (closes[HORIZON:] > closes[:-HORIZON]).ravel()
    np.testing.assert_array_equal(ledger.reason.iloc[: len(signs)], ["USED"] * len(signs))
    tail = ledger.iloc[len(signs) :]
    if not tail.reason.eq("OVERLAP").all() or tail.target.notna().any():
        raise RuntimeError("Unexpected label across a block boundary")
    np.testing.assert_array_equal(ledger.target.iloc[: len(signs)].to_numpy(dtype=int), signs)


def fit_models(panel: Panel, x: pd.DataFrame, blocks: tuple[Block, ...]) -> dict[int, Pipeline]:
    fits = {}
    for block in blocks:
        rows = learning_rows(panel, block)
        check_labels(panel, block, rows)
        y = rows.target.dropna()
        train = x.loc[y.index]
        model = logistic_pipeline(1.0).fit(train, y.to_numpy(dtype=int))
        np.testing.assert_allclose(model["scale"].mean_, train.mean(), atol=TOLERANCE, rtol=0)
        fits[block.fold] = model
    return fits


def score_models(
    panel: Panel, x: pd.DataFrame, blocks: tuple[Block, ...], fits: dict[int, Pipeline]
) -> pd.DataFrame:
    results = []
    for block in blocks:
        inputs = x.loc[block.start : block.stop - 1]
        p = pd.Series(fits[block.fold].predict_proba(inputs)[:, 1], index=inputs.index)
        saved = []
        rows = record_evaluation(
            panel, block, p, model_id="engineering-logistic", save=saved.append
        )
        if len(saved) != 1 or "target" in saved[0] or not coverage(rows, block)["complete"]:
            raise RuntimeError("Incomplete engineering forecast ledger")
        pd.testing.assert_series_equal(saved[0].probability_up, p, check_names=False)
        check_labels(panel, block, rows)
        results.append(rows[["fold", "probability_up", "reason", "target"]])
    return pd.concat(results, verify_integrity=True)


def exercise(*, trace: bool) -> tuple[Panel, FeatureBatch, pd.DataFrame]:
    clock = Clock()
    n = len(SYMBOLS)
    plan = clock.blocks()
    fit = tuple(b for b in plan if b.role == "fit")
    evaluate = tuple(b for b in plan if b.role == "evaluation")
    with measure("generation + validation", clock.size * n, trace):
        panel = prepare_panel(clock, generate_market(clock.size, seed=42, universe=UNIVERSE))
    with measure("features", (clock.size - FIRST) * n, trace):
        batch = build_matrix(panel)
    x = batch.values
    pd.testing.assert_index_equal(x.index, grid(FIRST, clock.size))
    if tuple(x.columns) != FEATURES or not batch.audit.eq("READY").all():
        raise RuntimeError("Incomplete engineering matrix")
    with measure("fit + training audit", sum(len(b.scorable) * n for b in fit), trace):
        models = fit_models(panel, x, fit)
    with measure("predict + scoring audit", sum((b.stop - b.start) * n for b in evaluate), trace):
        predictions = score_models(panel, x, evaluate, models)
    if len(predictions) != 12000 or predictions.target.count() != 11700:
        raise RuntimeError("Unexpected evaluation coverage")
    return panel, batch, predictions


def compare_forecasts(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    key = "probability_up"
    pd.testing.assert_frame_equal(actual.drop(columns=key), expected.drop(columns=key))
    np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=TOLERANCE)
    np.testing.assert_array_equal(actual[key].ge(0.5), expected[key].ge(0.5))


def compare_reference(
    panel: Panel, batch: FeatureBatch, predictions: pd.DataFrame, *, full: bool
) -> None:
    """Default to adjacent windows and split boundaries. Full mode refits both paths."""
    plan = panel.clock.blocks()
    positions = {FIRST, FIRST + 1}
    for b in plan:
        positions.update((b.start, b.stop - HORIZON - 1, b.stop - HORIZON, b.stop - 1))
    dates = range(FIRST, panel.clock.size) if full else sorted(positions)
    print(f"REFERENCE | Checking {len(dates)} dates against QuantLens", flush=True)
    start = perf_counter()
    slow = []
    for count, position in enumerate(dates, start=1):
        slow.append(panel.reference(position))
        if full and count % 500 == 0:
            print(f"REFERENCE | {count}/{len(dates)} dates", flush=True)
    expected = pd.concat([r.values for r in slow], verify_integrity=True)
    audit = pd.concat([r.audit for r in slow], verify_integrity=True)
    elapsed = perf_counter() - start
    got = batch.values if full else batch.values.loc[expected.index]
    flags = batch.audit if full else batch.audit.loc[audit.index]
    pd.testing.assert_series_equal(flags, audit)
    pd.testing.assert_frame_equal(got, expected, rtol=0, atol=TOLERANCE, check_exact=False)
    error = np.abs(got.to_numpy() - expected.to_numpy()).max()
    print(f"PASS | Reference {elapsed:.3f} s | Values {got.size} | Max absolute error {error:.3g}")
    if full:
        fit = tuple(b for b in plan if b.role == "fit")
        evaluate = tuple(b for b in plan if b.role == "evaluation")
        models = fit_models(panel, expected, fit)
        reference = score_models(panel, expected, evaluate, models)
        compare_forecasts(predictions, reference)
        print("PASS | 12000 reference forecasts | 0 class changes | Targets and reasons match")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-reference", action="store_true", help="Check all 2441 dates")
    args = parser.parse_args()
    print("SYNTHETIC | Engineering seed 42 | Fixed logistic C=1 | No model selection")
    panel, batch, predictions = exercise(trace=False)
    print(f"PASS | {len(panel.bars)} bars | {len(batch.values)} rows | {batch.values.size} values")
    print("PASS | 5 folds | 12000 forecasts | 11700 scored | 300 boundary exclusions")
    _, replay, again = exercise(trace=True)
    pd.testing.assert_frame_equal(batch.values, replay.values, check_exact=True)
    compare_forecasts(predictions, again)
    compare_reference(panel, batch, predictions, full=args.full_reference)
    print("PASS | No private data, reserved evaluation or study seeds accessed")


if __name__ == "__main__":
    main()
