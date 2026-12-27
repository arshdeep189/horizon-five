"""Replay a stock correction and a separate index correction using invented data."""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from check_catalog import SPEC, SYMBOLS, correction_case

from horizon_five.data.snapshots import SnapshotSpec, load_snapshot, save_snapshot


def main() -> None:
    days, original, revised = correction_case()
    benchmark = pd.DataFrame(
        {"open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0}, index=days
    )
    benchmark.loc[days[-1], "close"] = 101.0
    new_index = benchmark.copy()
    new_index.loc[days[-1], "close"] = 99.5
    spec = SnapshotSpec(
        panel=SPEC,
        benchmark_key="FICTIONAL_MARKET",
        benchmark_basis="fictional-price-v1",
        query_start=days[0].date(),
        query_end=days[-1].date(),
        terms_ref="original-synthetic-v1",
        terms_reviewed_on=date(2023, 1, 1),
    )
    print("SYNTHETIC | 2 stocks + 1 price index | 6 sessions")
    with TemporaryDirectory() as folder:
        root = Path(folder)
        parent = None
        ids = []
        for i, (stocks, index) in enumerate(
            (
                (original, benchmark),
                (original, benchmark),
                (revised, benchmark),
                (revised, new_index),
            )
        ):
            parent = save_snapshot(
                root,
                stocks,
                index,
                spec=spec,
                sessions=days,
                symbols=SYMBOLS,
                observed_at=datetime(2023, 2, 1, 12, tzinfo=UTC) + timedelta(days=i),
                parent_id=parent,
            )
            ids.append(parent)
        first, repeat, second, third = ids
        if first != repeat or len(set(ids)) != 3 or len(list(root.glob("*.parquet"))) != 4:
            raise RuntimeError("Unexpected snapshot or object count")
        print("PASS | 4 reads | 3 snapshots | 4 Parquet files")

        # Replay receives only the archive root and a full snapshot ID.
        for label, key, prev, expected in (
            ("A", first, None, (99.75, 101.0)),
            ("B", second, first, (100.25, 101.0)),
            ("C", third, second, (100.25, 99.5)),
        ):
            replay = load_snapshot(root, key)
            stock = replay.equities.xs("ALPHA", level="symbol")["close"]
            market = replay.benchmark["close"]
            if (stock.iloc[-1], market.iloc[-1]) != expected or replay.manifest[
                "parent_id"
            ] != prev:
                raise RuntimeError("Replay mismatch")
            relative = 100 * (stock.iloc[-1] / stock.iloc[0] - market.iloc[-1] / market.iloc[0])
            print(
                f"{label} | ALPHA {stock.iloc[-1]:.2f} | Index {market.iloc[-1]:.2f} | "
                f"Relative {relative:+.2f} pp"
            )
        print("PASS | Offline replay and parent links verified")
    print("PASS | Temporary archive removed")


if __name__ == "__main__":
    main()
