"""Reproduce Phase 16C checks on the 164-session development fixture only."""

from dataclasses import replace
from math import fsum, log
from statistics import mean, stdev

import numpy as np
import pandas as pd

from horizon_five.data.controls import high_volume_counts
from horizon_five.evaluation import evaluate
from horizon_five.experiments import run_baselines
from horizon_five.pilot import DAYS, PLANS, SYMBOLS, development_pilot, receipt
from horizon_five.targets import build_targets
from horizon_five.walk_forward import stack_features


def _smooth(values: list[float]) -> float:
    level = mean(values[:14])
    for value in values[14:]:
        level = (13 * level + value) / 14
    return level


def _reference(stock: pd.DataFrame, index: pd.Series) -> list[float]:
    """Scalar cross-check on complete, fluctuating data with no share-unit changes."""
    c = stock.close.to_list()
    d = [b - a for a, b in zip(c[:-1], c[1:], strict=True)]
    gain = _smooth([max(x, 0) for x in d])
    loss = _smooth([max(-x, 0) for x in d])
    tr = [
        max(h, prev) - min(low, prev)
        for h, low, prev in zip(stock.high.iloc[1:], stock.low.iloc[1:], c[:-1], strict=True)
    ]
    r = [log(b) - log(a) for a, b in zip(c[:-1], c[1:], strict=True)]
    m = index.to_list()
    return [
        r[-1],
        fsum(r[-5:]),
        fsum(r[-20:]),
        r[-2],
        c[-1] / mean(c[-20:]) - 1,
        (gain - loss) / (gain + loss),
        stdev(r[-20:]),
        _smooth(tr) / c[-1],
        stock.volume.iloc[-1] / mean(stock.volume.iloc[-21:-1].to_list()),
        log(m[-1] / m[-6]),
        log(m[-1] / m[-21]),
    ]


def main() -> None:
    panel = development_pilot()
    print("DEVELOPMENT | Synthetic seed 42 | No reserved data")
    for units, multiplier in (("native", 1), ("scaled", 30)):
        counts = high_volume_counts(panel.bars.volume // 30 * multiplier).stack().dropna()
        print(
            f"VOLUME | {units} | Windows {len(counts)}"
            f" | Range {int(counts.min())}..{int(counts.max())}"
        )
    batches = []
    reference = []
    for t in DAYS[59:]:
        history = panel.history(t.date())
        batch = history.features()
        batches.append(batch)
        for _, name in batch.values.index:
            reference.append(_reference(history.bars.xs(name, level="symbol"), history.benchmark))
    values = stack_features(batches).to_numpy()
    np.testing.assert_allclose(values, reference, atol=1e-12, rtol=0)
    print(
        f"FEATURES | {values.size} values"
        f" | Max absolute error {np.max(np.abs(values - reference)):.3g}"
    )
    stamps = {t: receipt(t.date()) for t in DAYS}
    received = pd.Series([stamps[t] for t, _ in panel.bars.index], index=panel.bars.index)
    first = PLANS[0].evaluation
    where = DAYS.get_loc(pd.Timestamp(first)) - 59
    scheduled = sum(
        sum(plan.evaluation <= t.date() < plan.stop for t in DAYS) for plan in PLANS
    ) * len(SYMBOLS)
    for k in range(3):
        history = panel.history(first)
        keep = {s: b for s, b in history.books.items() if s not in SYMBOLS[:k]}
        sample = batches.copy()
        sample[where] = replace(history, books=keep).features()
        missing = int(sample[where].audit.eq("MISSING_EVIDENCE").sum())
        x = stack_features(sample)
        y = build_targets(
            panel.bars,
            forecasts=x.index,
            available_at=received,
            books=panel.books,
            as_of=stamps[DAYS[-1]],
        )
        run = run_baselines(x, y, PLANS)
        scores = evaluate(run)["overall"]
        if not k:
            for name, result in scores["models"].items():
                print(f"REFERENCE | {name} | Log loss {result['log_loss']:.6f}")
        print(
            f"OUTAGE | Initial flags {missing} | Scheduled {scheduled}"
            f" | Forecasts {scores['forecasts']} | Scored {scores['scored']}"
            f" | Dates {scores['dates']} | Reported reasons {scores['reasons']}"
        )


if __name__ == "__main__":
    main()
