"""Immutable local Parquet objects for validated daily equity panels."""

import json
import os
import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from horizon_five.data.catalog import PanelSpec, Receipt, _registration, _version_id
from horizon_five.data.validation import OHLCV, validate_panel

_SCHEMA = pa.schema(
    [
        ("date", pa.date32()),
        ("symbol", pa.string()),
        *((name, pa.float64()) for name in OHLCV[:-1]),
        ("volume", pa.int64()),
    ]
)


class StorageError(RuntimeError):
    """An existing object or its catalog record could not be verified."""


def _encode(bars: pd.DataFrame) -> bytes:
    # Construct only the declared fields. Never serialize arbitrary DataFrame attributes.
    columns = [bars.index.get_level_values(name) for name in ("date", "symbol")]
    columns.extend(bars[name] for name in OHLCV)
    return _encode_table(columns, _SCHEMA)


def _encode_table(columns: Sequence, schema: pa.Schema) -> bytes:
    arrays = [
        pa.array(values, type=f.type, safe=True) for f, values in zip(schema, columns, strict=True)
    ]
    table = pa.Table.from_arrays(arrays, schema=schema)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def _decode(data: bytes, header: str, version_id: str) -> pd.DataFrame:
    table = pq.ParquetFile(pa.BufferReader(data)).read()
    if not table.schema.equals(_SCHEMA, check_metadata=True):
        raise StorageError("Unexpected Parquet schema")
    bars = table.to_pandas(date_as_object=False).set_index(["date", "symbol"])
    if _version_id(bars, header) != version_id:
        raise StorageError("Logical version mismatch")
    bars.attrs = json.loads(header)
    return bars


def _verified_bytes(path: Path, checksum: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise StorageError("Expected a regular Parquet file")
    data = path.read_bytes()
    if sha256(data).hexdigest() != checksum:
        raise StorageError("File checksum mismatch")
    return data


def _publish(path: Path, data: bytes, checksum: str) -> None:
    """Publish a complete local file without replacing an existing path."""
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete_on_close=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.close()
        _verified_bytes(Path(tmp.name), checksum)
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            # Recovery after a crash between publication and SQLite commit.
            # Only adopt an orphan if every byte matches this validated write.
            _verified_bytes(path, checksum)


def save_panel(
    root: Path,
    bars: pd.DataFrame,
    *,
    spec: PanelSpec,
    sessions: pd.DatetimeIndex,
    symbols: Sequence[str],
    observed_at: datetime,
) -> Receipt:
    """Save a whole equity panel under an existing, trusted local directory."""
    with _panel_transaction(
        root, bars, spec=spec, sessions=sessions, symbols=symbols, observed_at=observed_at
    ) as (_, receipt, _):
        return receipt


@contextmanager
def _panel_transaction(
    root: Path,
    bars: pd.DataFrame,
    *,
    spec: PanelSpec,
    sessions: pd.DatetimeIndex,
    symbols: Sequence[str],
    observed_at: datetime,
) -> Iterator[tuple[sqlite3.Connection, Receipt, str]]:
    """Allow a snapshot to register its other objects in this same transaction."""
    with _registration(
        root / "catalog.sqlite",
        bars,
        spec=spec,
        sessions=sessions,
        symbols=symbols,
        observed_at=observed_at,
    ) as (db, receipt, header):
        db.execute("""
            CREATE TABLE IF NOT EXISTS panel_files (
                version_id TEXT PRIMARY KEY NOT NULL REFERENCES panel_versions(version_id),
                file_sha256 TEXT NOT NULL CHECK(length(file_sha256) = 64)
            )
        """)
        key = receipt.version_id
        if db.execute(
            "SELECT spec_json FROM panel_versions WHERE version_id = ?", (key,)
        ).fetchone() != (header,):
            raise StorageError("Catalog specification mismatch")
        path = root / f"{key}.parquet"
        existing = db.execute(
            "SELECT file_sha256 FROM panel_files WHERE version_id = ?", (key,)
        ).fetchone()
        if existing:
            checksum = existing[0]
            _decode(_verified_bytes(path, checksum), header, key)
        else:
            data = _encode(bars)
            _decode(data, header, key)  # Reject any lossy type conversion before publication.
            checksum = sha256(data).hexdigest()
            db.execute("INSERT INTO panel_files VALUES (?, ?)", (key, checksum))
            _publish(path, data, checksum)
        yield db, receipt, checksum


def load_panel(
    root: Path,
    version_id: str,
    *,
    sessions: pd.DatetimeIndex,
    symbols: Sequence[str],
    expected_checksum: str | None = None,
) -> pd.DataFrame:
    """Open a registered object by its full ID and check it against the supplied schedule."""
    if not re.fullmatch("[0-9a-f]{64}", version_id):
        raise ValueError("Expected the full lowercase version ID")
    uri = (root / "catalog.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='panel_files'").fetchone():
            raise StorageError("Catalog contains no file records")
        row = db.execute(
            """SELECT spec_json, file_sha256 FROM panel_versions JOIN panel_files
               USING (version_id) WHERE version_id = ?""",
            (version_id,),
        ).fetchone()
    if row is None:
        raise StorageError("No file registered for this version")
    header, checksum = row
    if expected_checksum is not None and checksum != expected_checksum:
        raise StorageError("Equity checksum disagrees with the snapshot")
    data = _verified_bytes(root / f"{version_id}.parquet", checksum)
    bars = _decode(data, header, version_id)
    validate_panel(bars, sessions=sessions, symbols=symbols)
    return bars
