"""Verify the paired study design and five engineering paths without running the study."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from horizon_five.data.controls import HORIZON, REFERENCE_VOLUME, reference_probability
from horizon_five.data.market import SyntheticMarket
from horizon_five.expansion.clock import FIRST, SYMBOLS
from horizon_five.expansion.matrix import build_matrix
from horizon_five.expansion.panel import prepare_panel
from horizon_five.expansion.protocol import (
    CLOCK,
    COUNT,
    ENGINEERING_SEED,
    MODELS,
    SCENARIOS,
    SEEDS,
    SWITCH,
    Scenario,
    verify_protocol,
)
from horizon_five.expansion.scenarios import count_feature, engineering_markets
from horizon_five.features import FEATURES

PLAN = Path(__file__).resolve().parents[1] / "docs" / "paired-protocol.json"
TOL = 1e-12


def check_gaps(base: SyntheticMarket, path: SyntheticMarket, case: Scenario) -> None:
    """Recover the imposed gap from actual opening prices and prior closes."""
    pd.testing.assert_series_equal(path.benchmark, base.benchmark, check_exact=True)
    pd.testing.assert_series_equal(path.bars.volume, base.bars.volume, check_exact=True)
    width = len(SYMBOLS)

    def gaps(market: SyntheticMarket) -> np.ndarray:
        opens = market.bars.open.to_numpy().reshape(-1, width)
        closes = market.bars.close.to_numpy().reshape(-1, width)
        return np.log(opens[1:] / closes[:-1])

    positions = np.arange(1, CLOCK.size)
    expected = np.zeros((len(positions), width))
    t = positions[positions >= HORIZON]
    volume = base.bars.volume.to_numpy().reshape(-1, width)
    signs = np.where(volume[t - HORIZON] > REFERENCE_VOLUME, 1, -1)
    delta = np.where(t < SWITCH, case.initial, case.subsequent)
    expected[t - 1] = signs * delta[:, None]
    np.testing.assert_allclose(gaps(path) - gaps(base), expected, atol=TOL, rtol=0)
    for name in ("high", "low", "close"):
        np.testing.assert_allclose(
            path.bars[name] / path.bars.open, base.bars[name] / base.bars.open, atol=TOL, rtol=0
        )


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    fingerprint = verify_protocol(PLAN)
    print(f"PROTOCOL | {fingerprint}")
    blocks = len(SEEDS) * sum(case.folds for case in SCENARIOS)
    print(f"PLAN | {len(SEEDS)} seeds | {blocks} scenario-folds | {len(MODELS)} methods")
    paths = engineering_markets()
    base = paths["null"]
    native = base.bars.volume.to_numpy().reshape(-1, len(SYMBOLS))
    windows = sliding_window_view(native, HORIZON, axis=0)[FIRST + 1 - HORIZON :]
    expected = (windows > REFERENCE_VOLUME).sum(axis=-1).ravel()
    scaled = (windows * 30 > REFERENCE_VOLUME * 30).sum(axis=-1).ravel()
    np.testing.assert_array_equal(scaled, expected)
    np.testing.assert_array_equal(np.unique(expected), np.arange(HORIZON + 1))
    print(f"ENGINEERING | Seed {ENGINEERING_SEED} | High-volume counts 0..5 | Units verified")
    matrices = {}
    for case in SCENARIOS:
        path = paths[case.name]
        panel = prepare_panel(CLOCK, path)
        check_gaps(base, path, case)
        x = build_matrix(panel).values
        count = count_feature(panel)
        pd.testing.assert_index_equal(x.index, count.index)
        np.testing.assert_array_equal(count[COUNT], expected)
        if panel.seed != ENGINEERING_SEED or tuple(x.columns) != FEATURES:
            raise RuntimeError("Unexpected seed or change to the primary predictors")
        matrices[case.name] = x
        if case.initial != case.subsequent:
            end = SWITCH * len(SYMBOLS)
            pd.testing.assert_frame_equal(
                path.bars.iloc[:end], paths["strong"].bars.iloc[:end], check_exact=True
            )
            pd.testing.assert_frame_equal(
                x.loc[: SWITCH - 1], matrices["strong"].loc[: SWITCH - 1], check_exact=True
            )
        print(f"PASS | {case.name} | {len(x)} rows | Opening gaps and inputs verified")
    print(
        f"PASS | Strong and both switches agree through {SWITCH - 1} | First changed open {SWITCH}"
    )
    for case in SCENARIOS:
        if case.initial == case.subsequent:
            p = reference_probability(4, effect=case.initial)
            print(f"THEORY | {case.name} | 4 high days of 5 | P(up) {p:.2%}")
    print("PASS | No model fit, study seed generation, private data or locked evaluation")


if __name__ == "__main__":
    main()
