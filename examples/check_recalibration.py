"""Rehearse every registered fold using synthetic engineering seed 42 only."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from horizon_five.baselines import LOGISTIC
from horizon_five.calibration import CLIP, SETTINGS
from horizon_five.data.controls import HORIZON
from horizon_five.expansion.clock import SYMBOLS, Block, grid
from horizon_five.expansion.matrix import build_matrix
from horizon_five.expansion.panel import Panel, prepare_panel
from horizon_five.expansion.protocol import CLOCK, ENGINEERING_SEED
from horizon_five.expansion.recalibration import run_fold
from horizon_five.expansion.recalibration_plan import (
    CASES,
    FOLDS,
    STUDY_SEEDS,
    boundaries,
    verify_plan,
)
from horizon_five.expansion.scenarios import check_gaps, engineering_markets

PLAN = Path(__file__).resolve().parents[1] / "docs" / "recalibration-protocol.json"


def _truth(close: np.ndarray, block: Block) -> np.ndarray:
    part = close[block.start : block.stop]
    return (part[HORIZON:] > part[:-HORIZON]).astype(int).ravel()


def _reference(raw: pd.Series) -> np.ndarray:
    p = raw.to_numpy(dtype=float).clip(CLIP, 1 - CLIP)
    return np.log(p / (1 - p)).reshape(-1, 1)


def check(panel: Panel, x: pd.DataFrame, fold: int) -> str:
    """Rebuild both fits from direct close comparisons and verify every forecast."""
    if panel.seed != ENGINEERING_SEED:
        raise ValueError("Rehearsal only")
    train, cal, test = boundaries(fold)
    saved = {}

    def save(name: str, frame: pd.DataFrame) -> None:
        if name in saved or (name.endswith("_forecasts") and "target" in frame):
            raise ValueError("Duplicate or labeled forecast grid")
        saved[name] = frame.copy(deep=True)

    mapping = run_fold(panel, fold, save=save)
    close = panel.bars.close.to_numpy().reshape(-1, len(SYMBOLS))
    y = _truth(close, train)
    history = x.loc[train.start : train.stop - HORIZON - 1]
    scaler = StandardScaler().fit(history)
    base = LogisticRegression(**LOGISTIC).fit(scaler.transform(history), y)
    for block in (cal, test):
        pred = saved[f"{block.role}_forecasts"]
        obs = saved[f"{block.role}_outcomes"]
        keys = grid(block.start, block.stop)
        pd.testing.assert_index_equal(pred.index, keys)
        pd.testing.assert_index_equal(obs.index, keys)
        truth = _truth(close, block)
        np.testing.assert_array_equal(obs.target.dropna().to_numpy(dtype=int), truth)
        np.testing.assert_array_equal(obs.target.notna(), np.arange(len(obs)) < len(truth))
        raw = base.predict_proba(scaler.transform(x.loc[keys]))[:, 1]
        np.testing.assert_allclose(pred.raw, raw, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(pred.frequency, (int(y.sum()) + 1) / (len(y) + 2))

    first = saved["calibration_forecasts"]
    later = saved["evaluation_forecasts"]
    truth = _truth(close, cal)
    # Engineering paths have two classes and nonconstant predictions.
    fit = LogisticRegression(**SETTINGS).fit(_reference(first.raw.iloc[: len(truth)]), truth)
    if fit.coef_[0, 0] > 0:
        if mapping.status != "FITTED":
            raise ValueError("Expected a fitted sigmoid")
        np.testing.assert_allclose(
            [mapping.intercept, mapping.slope],
            [fit.intercept_[0], fit.coef_[0, 0]],
            atol=1e-8,
            rtol=0,
        )
        expected = fit.predict_proba(_reference(later.raw))[:, 1]
        np.testing.assert_allclose(later.policy, expected, atol=1e-9, rtol=0)
    else:
        if mapping.status != "NONPOSITIVE_SLOPE":
            raise ValueError("Expected the nonpositive slope fallback")
        np.testing.assert_array_equal(later.policy, later.raw)
    return mapping.status


def main() -> None:
    print(f"PROTOCOL | {verify_plan(PLAN)}")
    n = len(STUDY_SEEDS) * len(CASES) * len(FOLDS)
    print(f"PLAN | {len(STUDY_SEEDS)} paired seeds | {n} base fits | {n} calibration attempts")
    print(f"REHEARSAL | Synthetic seed {ENGINEERING_SEED} only | Fixed 11-feature logistic")
    paths = engineering_markets()
    for case in CASES:
        market = paths[case.name]
        check_gaps(paths["null"], market, case)
        panel = prepare_panel(CLOCK, market)
        x = build_matrix(panel).values
        counts = Counter(check(panel, x, i) for i in range(1, len(FOLDS) + 1))
        print(f"PASS | {case.name} | {len(FOLDS)} folds | {dict(counts)}")
    n = len(CASES) * len(FOLDS) * len(SYMBOLS)
    issued = n * len(range(FOLDS[0][2].start, FOLDS[0][2].stop))
    scored = n * len(FOLDS[0][2].scorable)
    print(
        f"PASS | Evaluation forecasts per method {issued} | Scored {scored} | "
        f"Boundary exclusions {issued - scored}"
    )
    print("PASS | Both fits and forecast grids verified | No study seeds or locked data")


if __name__ == "__main__":
    main()
