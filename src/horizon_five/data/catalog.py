"""Logical versions of complete equity panels and a local SQLite observation log."""

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from numbers import Integral
from pathlib import Path

import pandas as pd

from horizon_five.data.validation import validate_panel

_FORMAT = "horizon-five/equity-ohlcv/v1"
_APPLICATION_ID = 0x48463531  # HF51


@dataclass(frozen=True, slots=True)
class PanelSpec:
    """Stable declarations about the rows. Use versioned identifiers, never credentials."""

    source: str
    is_synthetic: bool
    calendar: str
    universe: str
    actions: str
    price_basis: str
    volume_basis: str

    def __post_init__(self) -> None:
        if type(self.is_synthetic) is not bool:
            raise ValueError("Specify whether this panel is synthetic")
        for name, value in asdict(self).items():
            if name != "is_synthetic" and (
                not isinstance(value, str) or not value or value.strip() != value
            ):
                raise ValueError(f"Expected a nonempty, trimmed identifier for {name}")


@dataclass(frozen=True, slots=True)
class Receipt:
    """One registration, with separate outcomes for the version and its observation."""

    version_id: str
    new_version: bool
    new_observation: bool


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _version_id(bars: pd.DataFrame, header: str) -> str:
    """Hash canonical, validated rows without rounding prices or casting volume to float."""
    digest = sha256((header + "\n").encode("ascii"))
    for (day, symbol), *prices, volume in bars.itertuples(index=True, name=None):
        # Exact ratios give 100 and 100.0 the same representation without rounding 100.01.
        ratios = [
            (int(price), 1) if isinstance(price, Integral) else price.as_integer_ratio()
            for price in prices
        ]
        row = [day.date().isoformat(), symbol, *ratios, int(volume)]
        digest.update((_json(row) + "\n").encode("ascii"))
    return digest.hexdigest()


def _ensure_schema(db: sqlite3.Connection) -> None:
    """Initialize an empty database or require our application and schema version."""
    app = db.execute("PRAGMA application_id").fetchone()[0]
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if (app, version) == (_APPLICATION_ID, 1):
        return
    if app or version or db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
        raise ValueError("Expected an empty database or a Horizon Five v1 catalog")

    db.execute("""
        CREATE TABLE panel_versions (
            version_id TEXT PRIMARY KEY NOT NULL CHECK(length(version_id) = 64),
            spec_json TEXT NOT NULL,
            first_session TEXT NOT NULL,
            last_session TEXT NOT NULL,
            sessions INTEGER NOT NULL CHECK(sessions > 0),
            symbols INTEGER NOT NULL CHECK(symbols > 0),
            row_count INTEGER NOT NULL CHECK(row_count = sessions * symbols),
            zero_volume_rows INTEGER NOT NULL CHECK(zero_volume_rows BETWEEN 0 AND row_count)
        )
    """)
    db.execute("""
        CREATE TABLE panel_observations (
            version_id TEXT NOT NULL REFERENCES panel_versions(version_id),
            observed_at_utc TEXT NOT NULL,
            PRIMARY KEY (version_id, observed_at_utc)
        )
    """)
    db.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
    db.execute("PRAGMA user_version = 1")


def register_panel(
    path: Path,
    bars: pd.DataFrame,
    *,
    spec: PanelSpec,
    sessions: pd.DatetimeIndex,
    symbols: Sequence[str],
    observed_at: datetime,
) -> Receipt:
    """Record metadata atomically. Replaying one version at the same instant is a no-op.

    Supply an external calendar and universe, an aware receipt time and a dedicated
    local database path. The caller owns the directory. No OHLCV rows are stored.
    """
    with _registration(
        path, bars, spec=spec, sessions=sessions, symbols=symbols, observed_at=observed_at
    ) as (_, receipt, _):
        return receipt


@contextmanager
def _registration(
    path: Path,
    bars: pd.DataFrame,
    *,
    spec: PanelSpec,
    sessions: pd.DatetimeIndex,
    symbols: Sequence[str],
    observed_at: datetime,
) -> Iterator[tuple[sqlite3.Connection, Receipt, str]]:
    """Keep the transaction open until any associated file checks have passed."""
    if type(observed_at) is not datetime or observed_at.utcoffset() is None:
        raise ValueError("Expected a timezone-aware datetime for observed_at")
    stamp = observed_at.astimezone(UTC).isoformat(timespec="microseconds")
    quality = validate_panel(bars, sessions=sessions, symbols=symbols)
    for key in ("source", "is_synthetic", "price_basis", "volume_basis"):
        if key in bars.attrs and bars.attrs[key] != getattr(spec, key):
            raise ValueError(f"Declared {key} disagrees with panel metadata")

    header = _json({"format": _FORMAT, **asdict(spec)})
    version_id = _version_id(bars, header)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("BEGIN IMMEDIATE")
        _ensure_schema(db)
        version = db.execute(
            """INSERT INTO panel_versions
               (version_id, spec_json, first_session, last_session, sessions,
                symbols, row_count, zero_volume_rows)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(version_id) DO NOTHING""",
            (
                version_id,
                header,
                sessions[0].date().isoformat(),
                sessions[-1].date().isoformat(),
                quality.sessions,
                quality.symbols,
                quality.rows,
                quality.zero_volume_rows,
            ),
        )
        observation = db.execute(
            """INSERT INTO panel_observations (version_id, observed_at_utc)
               VALUES (?, ?) ON CONFLICT(version_id, observed_at_utc) DO NOTHING""",
            (version_id, stamp),
        )
        yield db, Receipt(version_id, version.rowcount == 1, observation.rowcount == 1), header
