"""Optional private January pilot. No action without an explicit mode."""

import sqlite3
import sys
from contextlib import closing
from datetime import date
from pathlib import Path

from check_data_boundary import main as check_paths
from check_upstox import _prompt
from quantlens.data.upstox import NIFTY_INDEX

from horizon_five.data.audit import audit_archive
from horizon_five.data.catalog import PanelSpec
from horizon_five.data.history import (
    END,
    PILOT_CALENDAR,
    START,
    PilotRangeProvider,
    january_sessions,
)
from horizon_five.data.snapshots import SnapshotSpec
from horizon_five.data.sync import sync_snapshot
from horizon_five.data.upstox import PILOT_SYMBOLS, fetch_pilot

ROOT = Path(__file__).resolve().parents[1] / "private" / "january-pilot"
SPEC = SnapshotSpec(
    panel=PanelSpec(
        source="upstox.v3.historical-candle",
        is_synthetic=False,
        calendar=PILOT_CALENDAR,
        universe="nse-eq-january-pilot-v1",
        actions="unverified",
        price_basis="unverified",
        volume_basis="unverified",
    ),
    benchmark_key=NIFTY_INDEX,
    benchmark_basis="unverified",
    query_start=START,
    query_end=END,
    terms_ref="upstox-api-usage-policy",
    terms_reviewed_on=date(2026, 12, 27),
)


def _base() -> str | None:
    catalog = ROOT / "catalog.sqlite"
    if not catalog.exists():
        if any(ROOT.iterdir()):
            raise ValueError("Missing catalog in a nonempty pilot archive")
        return None
    audit_archive(ROOT)
    with closing(sqlite3.connect(catalog.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT snapshot_id FROM snapshots AS s WHERE NOT EXISTS
            (SELECT 1 FROM snapshots AS c WHERE c.parent_id=s.snapshot_id)
        """).fetchall()
    if len(rows) != 1:
        raise ValueError("No unique pilot head")
    return rows[0][0]


def main() -> int:
    args = sys.argv[1:]
    if args not in (["--private"], ["--private", "--full"], ["--audit"]):
        print("Use --audit, --private or --private --full. Never pass credentials here.")
        return 2
    try:
        if check_paths() != 0 or any(
            p.is_symlink() or p.is_junction() for p in (ROOT.parent, ROOT)
        ):
            print("STOP | Check private storage paths.")
            return 1
        if args != ["--audit"]:
            ROOT.mkdir(parents=True, exist_ok=True)
            base = _base()
            source = PilotRangeProvider(fetch_pilot(), _prompt)
            print("PRIVATE | Saving local January 2023 data under private/january-pilot")
            result = sync_snapshot(
                ROOT,
                source,
                spec=SPEC,
                sessions=january_sessions(),
                symbols=PILOT_SYMBOLS,
                base_id=base,
                reconcile="--full" in args,
            )
            if result.revised_equities or result.revised_benchmark:
                print(
                    "REVIEW | Historical revision detected. Check the full range and adjustments."
                )
            else:
                print("PASS | Private sync complete")
        report = audit_archive(ROOT)
        if report.unreferenced_files:
            print("REVIEW | Unreferenced files. Investigate locally.")
            return 1
        print("PASS | Offline archive checks")
        print("HOLD | Price and volume basis unverified | No training")
    except (KeyboardInterrupt, EOFError):
        print("STOP | Cancelled.")
        return 1
    except Exception:
        print("FAIL | Check local archive, access and connection. No provider details printed.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
