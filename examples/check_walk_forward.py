"""Offline temporal validation exercise using the synthetic Phase 6–8 pipeline."""

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from horizon_five.data.adjustments import Book
from horizon_five.data.calendar import IST, session_close, sessions
from horizon_five.data.market import generate_market
from horizon_five.data.universe import WINDOW
from horizon_five.features import build_features
from horizon_five.targets import build_targets
from horizon_five.walk_forward import expanding_plan, prepare_fold, stack_features


def experiment_with_market():
    """Use 59 warm-up dates and 105 signal dates without inspecting market outcomes."""
    days = sessions(date(2023, 1, 1), date(2023, 12, 31))[: WINDOW - 1 + 105]
    universe = {"ALPHA": "ONE", "BETA": "TWO"}
    market = generate_market(len(days), seed=42, universe=universe)
    stocks = market.bars
    # Relabel synthetic steps with actual session dates. Keep the generated stock order.
    stocks.index = stocks.index.set_levels(days, level="date")
    stocks["volume"] *= 30  # fixed fictional share units for the liquidity test
    stocks.attrs.update(price_basis="raw", volume_basis="raw")
    market.benchmark.index = days
    known = datetime(2023, 1, 1, 12, tzinfo=IST)
    books = {
        s: Book("walk-demo", (s,), days[0].date(), days[-1].date(), known, (), True)
        for s in universe
    }
    ids = {s: pd.Series(f"fixture-{s}", index=days, name=s) for s in universe}
    stamps = {t: session_close(t.date()) + timedelta(minutes=15) for t in days}
    batches = (
        build_features(
            stocks,
            market.benchmark,
            day=t.date(),
            symbols=tuple(universe),
            identities=ids,
            books=books,
            available_at=stamps[t],
            benchmark_at=stamps[t],
        )
        for t in days[WINDOW - 1 :]
    )
    x = stack_features(batches)
    received = pd.Series([stamps[t] for t, _ in stocks.index], index=stocks.index)
    y = build_targets(
        stocks, forecasts=x.index, available_at=received, books=books, as_of=stamps[days[-1]]
    )
    plans = expanding_plan(
        days[WINDOW - 1].date(), initial=30, calibration=15, evaluation=15, folds=4
    )
    return x, y, plans, market.benchmark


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
