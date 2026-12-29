"""Dependence-aware summaries of *paired, date-level* differences in forecast loss."""

from itertools import product

import numpy as np
import pandas as pd

REPLICATES = 5000
LENGTHS = (20, 10, 40)
BATCH = 125


def _indices(rng: np.random.Generator, n: int, length: int, size: int) -> np.ndarray:
    """One row per replicate. A restart can pick any date, including the next one."""
    clock = np.arange(n)
    restart = rng.random((size, n)) < 1 / length
    restart[:, 0] = True
    starts = rng.integers(n, size=(size, n))
    # For each position, continue from its most recent uniform start. Wrap at n.
    last = np.maximum.accumulate(np.where(restart, clock, 0), axis=1)
    return (np.take_along_axis(starts, last, axis=1) + clock - last) % n


def _range(draws: np.ndarray) -> list[float]:
    return np.quantile(draws, [0.025, 0.975], method="linear").tolist()


def offsets(delta: pd.Series) -> list[dict]:
    """Keep original session numbers, including any intervening unscored dates."""
    pos = delta.index
    if (
        delta.empty
        or pos.dtype.kind not in "iu"
        or not pos.is_unique
        or not pos.is_monotonic_increasing
        or pos.min() < 0
        or not np.isfinite(delta.to_numpy(dtype=float)).all()
    ):
        raise ValueError("Require finite paired differences on ordered session numbers")
    result = []
    for offset in range(5):
        group = delta.loc[pos % 5 == offset]
        result.append(
            {
                "offset": offset,
                "dates": len(group),
                "delta": float(group.mean()) if len(group) else None,
            }
        )
    return result


def stationary_intervals(daily: pd.DataFrame, *, seed: int) -> dict:
    """Resample entire time steps together. Inputs are consecutive session ordinals.

    Each column is a paired daily loss difference. Never reset the index to hide
    missing dates. All columns share the same draws for each block length.
    """
    if (
        type(seed) is not int
        or seed < 0
        or daily.empty
        or not daily.columns.is_unique
        or daily.index.dtype.kind not in "iu"
        or not daily.index.equals(pd.RangeIndex(len(daily)))
        or not np.isfinite(daily.to_numpy(dtype=float)).all()
    ):
        raise ValueError("Require a seed and complete, consecutive zero-based daily losses")
    values = daily.to_numpy(dtype=float)
    results = {key: {} for key in daily}
    n = len(daily)
    for length in LENGTHS:
        if n < 2 * length:
            for key in results:
                results[key][str(length)] = None
            continue
        sequence = np.random.SeedSequence([14000, seed, length])
        rng = np.random.Generator(np.random.PCG64(sequence))
        draws = np.empty((REPLICATES, len(results)))
        for start in range(0, REPLICATES, BATCH):
            section = draws[start : start + BATCH]
            ids = _indices(rng, n, length, len(section))
            for j, column in enumerate(values.T):
                section[:, j] = column[ids].mean(axis=1)
        for key, draw in zip(results, draws.T, strict=True):
            results[key][str(length)] = _range(draw)
    return results


def fold_sensitivity(delta: pd.Series) -> dict:
    """Enumerate resamples of four complete pilot folds without bridging their gaps."""
    expected = np.concatenate([np.arange(i, i + 10) for i in (0, 15, 30, 45)])
    if not delta.index.equals(pd.Index(expected)):
        raise ValueError("Expected four separated ten-date pilot windows")
    groups = offsets(delta)
    means = delta.to_numpy(dtype=float).reshape(4, 10).mean(axis=1)
    choices = np.array(list(product(range(4), repeat=4)))
    draws = means[choices].mean(axis=1)
    return {
        "dates": len(delta),
        "delta": float(delta.mean()),
        "fold_means": means.tolist(),
        "leave_one_out": [float(np.delete(means, i).mean()) for i in range(4)],
        "offsets": groups,
        "resamples": len(draws),
        "central_95": _range(draws),
        "status": "DEVELOPMENT_SENSITIVITY_ONLY",
    }
