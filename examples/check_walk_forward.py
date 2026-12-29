"""Offline temporal validation exercise using the synthetic Phase 6–8 pipeline."""

import numpy as np
import pandas as pd

from horizon_five.data.universe import WINDOW
from horizon_five.pilot import DAYS, PLANS, development_pilot, receipt
from horizon_five.targets import build_targets
from horizon_five.walk_forward import prepare_fold, stack_features


def experiment_with_market():
    """Use 59 warm-up dates and 105 signal dates without inspecting market outcomes."""
    panel = development_pilot()
    x = stack_features(panel.history(t.date()).features() for t in DAYS[WINDOW - 1 :])
    stamps = {t: receipt(t.date()) for t in DAYS}
    received = pd.Series([stamps[t] for t, _ in panel.bars.index], index=panel.bars.index)
    y = build_targets(
        panel.bars,
        forecasts=x.index,
        available_at=received,
        books=panel.books,
        as_of=stamps[DAYS[-1]],
    )
    return x, y, PLANS, panel.benchmark


def experiment():
    """Preserve the original three-part interface."""
    return experiment_with_market()[:3]


def main() -> None:
    x, y, plans = experiment()
    for i, plan in enumerate(plans, 1):
        fold = prepare_fold(x, y, plan)
        sizes = (
            len(fold.fit.x),
            len(fold.calibration.x),
            len(fold.evaluation.x),
            fold.evaluation.y.count(),
        )
        if sizes != (50 + 30 * (i - 1), 20, 30, 20):
            raise RuntimeError("Unexpected fold counts")
        print(
            f"PASS | Fold {i} | Fit {sizes[0]} | Calibrate {sizes[1]} | "
            f"Evaluate {sizes[2]} | Scorable {sizes[3]}"
        )
    first = prepare_fold(x, y, plans[0])
    changed = x.copy()
    changed.loc[pd.Timestamp(plans[0].calibration) :, :] += 1000.0
    replay = prepare_fold(changed, y, plans[0])
    np.testing.assert_array_equal(replay.scaler.mean_, first.scaler.mean_)
    np.testing.assert_array_equal(replay.scaler.scale_, first.scaler.scale_)
    print("PASS | Future features changed | Training scaler unchanged")
    print("SYNTHETIC | 2023 only | Final test sealed")


if __name__ == "__main__":
    main()
