"""Separate, date-indexed OHLC price benchmark for an equity snapshot."""

import sqlite3
from hashlib import sha256
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pandas.api.types import is_float_dtype, is_integer_dtype

from horizon_five.data.catalog import _json
from horizon_five.data.storage import StorageError, _encode_table, _publish, _verified_bytes
from horizon_five.data.validation import OHLCV

_PRICES = OHLCV[:-1]
_SCHEMA = pa.schema([("date", pa.date32()), *((c, pa.float64()) for c in _PRICES)])


def validate_benchmark(frame: pd.DataFrame, sessions: pd.DatetimeIndex) -> None:
    """Require the exact independent calendar, positive prices and consistent ranges."""
    if not isinstance(frame, pd.DataFrame) or tuple(frame.columns) != _PRICES:
        raise ValueError("Expected benchmark OHLC without volume")
    if not isinstance(frame.index, pd.DatetimeIndex) or not frame.index.equals(sessions):
        raise ValueError("Benchmark calendar mismatch")
    for column in _PRICES:
        values = frame[column]
        if not (is_float_dtype(values.dtype) or is_integer_dtype(values.dtype)):
            raise ValueError("Expected numeric benchmark prices")
        if values.isna().any() or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Invalid benchmark price")
    for column in ("open", "close"):
        if not frame[column].between(frame["low"], frame["high"]).all():
            raise ValueError("Benchmark price outside daily range")


def _identity(frame: pd.DataFrame, spec: dict) -> str:
    # Use the same exact price representation as the equity catalog, with no dummy volume.
    digest = sha256((_json(spec) + "\n").encode("ascii"))
    for day, *values in frame.itertuples(name=None):
        ratios = [(int(x), 1) if isinstance(x, Integral) else x.as_integer_ratio() for x in values]
        digest.update((_json([day.date().isoformat(), *ratios]) + "\n").encode("ascii"))
    return digest.hexdigest()


def _decode(data: bytes, key: str, spec: dict) -> pd.DataFrame:
    table = pq.ParquetFile(pa.BufferReader(data)).read()
    if not table.schema.equals(_SCHEMA, check_metadata=True):
        raise StorageError("Unexpected benchmark schema")
    frame = table.to_pandas(date_as_object=False).set_index("date")
    if _identity(frame, spec) != key:
        raise StorageError("Benchmark version mismatch")
    frame.attrs = dict(spec)
    return frame


def store_benchmark(db: sqlite3.Connection, root: Path, frame: pd.DataFrame, spec: dict) -> dict:
    """Publish a validated benchmark under the snapshot writer's transaction."""
    key = _identity(frame, spec)
    path = root / f"index-{key}.parquet"
    existing = db.execute(
        "SELECT file_sha256 FROM benchmark_files WHERE version_id = ?", (key,)
    ).fetchone()
    if existing:
        checksum = existing[0]
        _decode(_verified_bytes(path, checksum), key, spec)
    else:
        data = _encode_table([frame.index, *(frame[c] for c in _PRICES)], _SCHEMA)
        _decode(data, key, spec)
        checksum = sha256(data).hexdigest()
        db.execute("INSERT INTO benchmark_files VALUES (?, ?)", (key, checksum))
        _publish(path, data, checksum)
    return {"version_id": key, "file_sha256": checksum, "spec": spec, "rows": len(frame)}


def read_benchmark(root: Path, record: dict, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Use the pinned checksum even if a newer object now exists."""
    key = record["version_id"]
    data = _verified_bytes(root / f"index-{key}.parquet", record["file_sha256"])
    frame = _decode(data, key, record["spec"])
    validate_benchmark(frame, sessions)
    return frame
