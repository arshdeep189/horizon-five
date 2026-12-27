"""Run a synthetic correction drill in a disposable SQLite catalog."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from horizon_five.data.catalog import PanelSpec, register_panel
from horizon_five.data.synthetic import synthetic_sessions

SYMBOLS = ("ALPHA", "BETA")
SPEC = PanelSpec(
    source="horizon-five.correction-demo-v1",
    is_synthetic=True,
    calendar="fictional-weekdays-v1",
    universe="alpha-beta-v1",
    actions="none-v1",
    price_basis="fictional-price-v1",
    volume_basis="fictional-shares-v1",
)


def correction_case() -> tuple[pd.DatetimeIndex, pd.DataFrame, pd.DataFrame]:
    """The same six fictional sessions for the catalog and storage checks."""
    sessions = synthetic_sessions(6)
    keys = pd.MultiIndex.from_product([sessions, SYMBOLS], names=["date", "symbol"])
    bars = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1200},
        index=keys,
    )
    bars.attrs.update(source=SPEC.source, is_synthetic=True)
    endpoint = (sessions[-1], "ALPHA")
    bars.loc[endpoint, "close"] = 99.75
    revised = bars.copy()
    revised.loc[endpoint, "close"] = 100.25
    return sessions, bars, revised


def main() -> None:
    sessions, bars, revised = correction_case()
    first_read = datetime(2023, 2, 1, 12, tzinfo=UTC)

    print("SYNTHETIC | 2 stocks x 6 sessions | Temporary SQLite catalog")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "demo.sqlite"
        ids = []
        for i, frame in enumerate((bars, bars.copy(), revised)):
            receipt = register_panel(
                path,
                frame,
                spec=SPEC,
                sessions=sessions,
                symbols=SYMBOLS,
                observed_at=first_read + timedelta(days=i),
            )
            ids.append(receipt.version_id)
            status = "NEW" if receipt.new_version else "REUSED"
            print(f"Read {i + 1} | {status} | {receipt.version_id[:12]}")

        with closing(sqlite3.connect(path)) as db:
            versions = db.execute("SELECT COUNT(*) FROM panel_versions").fetchone()[0]
            reads = db.execute("SELECT COUNT(*) FROM panel_observations").fetchone()[0]
        if ids[0] != ids[1] or ids[0] == ids[2] or (versions, reads) != (2, 3):
            raise RuntimeError("Unexpected catalog state")
        print(f"PASS | {reads} observations | {versions} versions | Original ID preserved")
    print("PASS | Temporary catalog removed")


if __name__ == "__main__":
    main()
