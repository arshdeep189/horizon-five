"""Offline Phase 17E check of the reviewed equity panel and isolated fault cases."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from horizon_five.pilot import development_pilot, receipt
from horizon_five.quality import CASES, DAYS, _copy_with_case, inspect, load_release
from horizon_five.targets import build_targets

DOCS = Path(__file__).resolve().parents[1] / "docs"


def main() -> None:
    source = load_release(DOCS)
    original = development_pilot()
    pd.testing.assert_index_equal(source.bars.index, original.bars.index)
    pd.testing.assert_index_equal(
        source.benchmark.index, original.benchmark.index, check_names=False
    )
    np.testing.assert_array_equal(source.bars.volume, original.bars.volume)
    np.testing.assert_allclose(
        source.bars.drop(columns="volume"),
        original.bars.drop(columns="volume"),
        rtol=0,
        atol=1e-10,
    )
    np.testing.assert_allclose(source.benchmark, original.benchmark, rtol=0, atol=1e-10)
    print("PASS | Seed 42 | 164 sessions | 328 equity bars | 164 benchmark closes")

    signals = [s for records in source.signals.values() for s in records]
    if len(signals) != 120 or sum(s.excluded for s in signals) != 40:
        raise ValueError("Unexpected evaluation schedule")
    print("PASS | 120 issued | 80 scored | 40 fold exclusions")

    statuses = ("Passed", "Rejected", "Rejected", "Rejected", "Rejected", "Review")
    anchor = date(2023, 6, 14)
    end = pd.Timestamp(2023, 6, 21)
    keys = pd.MultiIndex.from_product(
        [[pd.Timestamp(anchor)], ["ALPHA", "BETA"]], names=["date", "symbol"]
    )
    # These are separate, gap-aware label checks on disposable data. A duplicate
    # or impossible candle already fails the input contract and must never reach scoring.
    expected = {
        "Original data": ["SCORED", "SCORED"],
        "Missing stock bar": ["MISSING_ENDPOINT", "SCORED"],
        "Missing equity session": ["MISSING_ENDPOINT", "MISSING_ENDPOINT"],
        "Zero volume": ["ZERO_VOLUME", "SCORED"],
    }
    for case, status in zip(CASES, statuses, strict=True):
        test = inspect(source, "ALPHA", anchor, case)
        if test.status != status or test.signal.endpoint != end.date():
            raise ValueError("Unexpected panel status or endpoint")
        if case in expected:
            bars = _copy_with_case(original.bars, "ALPHA", end, case)
            stamps = pd.Series([receipt(t.date()) for t, _ in bars.index], index=bars.index)
            targets = build_targets(
                bars,
                forecasts=keys,
                available_at=stamps,
                books=original.books,
                as_of=receipt(DAYS[-1].date()),
            )
            if (
                targets.status.tolist() != expected[case]
                or not targets.label_end.eq(end).all()
                or not targets.target.isna().eq(targets.status.ne("SCORED")).all()
            ):
                raise ValueError("Incorrect outcome availability")
        print(f"PASS | {case} | {status} | Rows {test.rows} | Distinct {test.distinct}")
    print("PASS | Scheduled endpoints preserved | No provider, private archive or locked run")


if __name__ == "__main__":
    main()
