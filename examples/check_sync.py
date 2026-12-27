"""Finish Phase 5 with a deterministic, offline correction and replay drill."""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from horizon_five.data.audit import AuditReport, audit_archive
from horizon_five.data.catalog import PanelSpec
from horizon_five.data.snapshots import SnapshotSpec, load_snapshot
from horizon_five.data.sync import Window, sync_snapshot
from horizon_five.data.synthetic import synthetic_sessions

DAYS = synthetic_sessions(25)
SYMBOLS = ("ALPHA", "BETA")
PANEL = PanelSpec("correction-lab", True, "weekdays-v1", "pair-v1", "none", "fictional", "shares")
TARGET = (DAYS[19], "ALPHA")


class FictionalFeed:
    """A changing source with two known revisions and no access to the archive."""

    def __init__(self) -> None:
        keys = pd.MultiIndex.from_product([DAYS, SYMBOLS], names=["date", "symbol"])
        prices = {"open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0}
        self.stocks = pd.DataFrame({**prices, "volume": 1200}, index=keys)
        self.index = pd.DataFrame(prices, index=DAYS)
        self.stocks.attrs.update(source=PANEL.source, is_synthetic=True)
        self.index.attrs.update(source=PANEL.source, is_synthetic=True, instrument_key="MARKET")
        self.stocks.loc[TARGET, "close"] = 99.75
        self.calls = []

    def fetch_range(self, *, symbols: tuple[str, ...], start: date, end: date) -> Window:
        self.calls.append((start, end))
        first, last = pd.Timestamp(start), pd.Timestamp(end)
        prices = self.stocks.loc[(slice(first, last), list(symbols)), :].copy()
        return Window(prices, self.index.loc[first:last].copy(), retries=0)


def main() -> None:
    print("SYNTHETIC | 2 equities + index | Offline Phase 5 audit")
    feed = FictionalFeed()
    with TemporaryDirectory() as folder:
        root = Path(folder) / "archive"
        root.mkdir()

        def update(step: int, size: int, base: str | None, *, full: bool = False):
            days = DAYS[:size]
            spec = SnapshotSpec(
                PANEL,
                "MARKET",
                "fictional",
                days[0].date(),
                days[-1].date(),
                "original-synthetic",
                date(2023, 1, 1),
            )
            return sync_snapshot(
                root,
                feed,
                spec=spec,
                sessions=days,
                symbols=SYMBOLS,
                base_id=base,
                overlap=3,
                reconcile=full,
                observed_at=datetime(2023, 2, 1, tzinfo=UTC) + timedelta(days=step),
            )

        first = update(0, 20, None)
        print(f"Initial | {first.added_sessions} sessions")
        feed.stocks.loc[TARGET, "close"] = 100.25
        second = update(1, 25, first.snapshot_id)
        print(
            f"Extend | {second.requests[0].sessions} fetched | {second.added_sessions} new"
            f" | {second.revised_equities} equity row revised"
        )

        # This change is deliberately outside the three most recent cached sessions.
        feed.index.loc[DAYS[3], "close"] = 99.50
        repeat = update(2, 25, second.snapshot_id)
        if repeat.snapshot_id != second.snapshot_id:
            raise RuntimeError("Unexpected change inside the short window")
        print("Refresh | 3 recent sessions unchanged | Same snapshot")
        final = update(3, 25, repeat.snapshot_id, full=True)
        if final.revised_benchmark != 1 or feed.calls != [
            (DAYS[i].date(), DAYS[j].date()) for i, j in ((0, 19), (17, 24), (22, 24), (0, 24))
        ]:
            raise RuntimeError("Unexpected request plan or corrections")
        print("Full check | 25 sessions | 1 older index row revised")

        # Move the archive and reconstruct every state with no provider argument.
        moved = root.rename(Path(folder) / "offline replay")
        for key, close, index_close in (
            (first.snapshot_id, 99.75, 100.0),
            (second.snapshot_id, 100.25, 100.0),
            (final.snapshot_id, 100.25, 99.50),
        ):
            state = load_snapshot(moved, key)
            if (
                state.equities.loc[TARGET, "close"] != close
                or state.benchmark.loc[DAYS[3], "close"] != index_close
            ):
                raise RuntimeError("Historical values changed")
        if (
            state.equities.to_dict() != feed.stocks.to_dict()
            or state.benchmark.to_dict() != feed.index.to_dict()
        ):
            raise RuntimeError("Reconciliation differs from the full fictional source")
        print("PASS | Original 99.75 and correction 100.25 replayed")
        report = audit_archive(moved)
        if report != AuditReport(3, 4, 4, 2, 3, 0):
            raise RuntimeError("Unexpected archive counts")
        print("PASS | 4 batches | 3 snapshots | 5 Parquet files | 0 unreferenced")
    print("PASS | Temporary archive removed")


if __name__ == "__main__":
    main()
