"""Versioned synthetic P4 interchange. Only an explicit development reader is available."""

import csv
import io
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from horizon_five.data.calendar import IST, fifth_session, forecast_cutoff
from horizon_five.data.catalog import _json
from horizon_five.data.storage import _encode_table, _publish, _verified_bytes
from horizon_five.evidence import LOCK_HASH
from horizon_five.features import SCHEMA
from horizon_five.inference import SCHEDULE, Forecast
from horizon_five.persistence import (
    KIND,
    SOURCE,
    TARGET,
    check_id,
    digest,
    directory,
    fitting_days,
)
from horizon_five.pilot import SYMBOLS, receipt

VERSION = "horizon-five/p4/v1"
_AVAILABILITY = "synthetic_close_plus_15m"
_TEXT, _DATE, _TIME = pa.string(), pa.date32(), pa.timestamp("us", tz="UTC")
_FIELDS = {
    "schema_version": _TEXT,
    "prediction_id": _TEXT,
    "security_id": _TEXT,
    "symbol": _TEXT,
    "exchange": _TEXT,
    "prediction_date": _DATE,
    "as_of_at": _TIME,
    "generated_at": _TIME,
    "earliest_entry_at": _TIME,
    "horizon_sessions": pa.int8(),
    "target_end_session": _DATE,
    "availability_basis": _TEXT,
    "probability_up": pa.float64(),
    "predicted_class": pa.int8(),
    "threshold": pa.float64(),
    "target_definition": _TEXT,
    "prediction_kind": _TEXT,
    "model_version": _TEXT,
    "run_id": _TEXT,
    "fold_id": pa.int8(),
    "training_cutoff": _DATE,
    "calibration_cutoff": _DATE,
    "latest_label_available_at": _TIME,
    "snapshot_id": _TEXT,
    "feature_version": _TEXT,
    "source": _TEXT,
    "is_synthetic": pa.bool_(),
}
ARROW_SCHEMA = pa.schema(
    [pa.field(k, v, nullable=k == "calibration_cutoff") for k, v in _FIELDS.items()]
)


@dataclass(frozen=True, slots=True)
class Ledger:
    """Canonical run record. Every scheduled decision is either ready or an abstention."""

    generated_at: datetime
    decisions: tuple[Forecast, ...]

    def __post_init__(self) -> None:
        if (
            type(self.generated_at) is not datetime
            or self.generated_at.utcoffset() is None
            or self.generated_at < forecast_cutoff(SCHEDULE[-1][1])
            or self.generated_at > datetime.now(UTC)
        ):
            raise ValueError("Invalid actual replay timestamp")
        keys = [(i, day.isoformat(), s) for i, day in SCHEDULE for s in SYMBOLS]
        if type(self.decisions) is not tuple or len(self.decisions) != len(keys):
            raise ValueError("Incomplete development audit")
        versions = {}
        for item, key in zip(self.decisions, keys, strict=True):
            if (
                type(item.fold_id) is not int
                or (item.fold_id, item.prediction_date, item.symbol) != key
            ):
                raise ValueError("Mismatched, unsorted or duplicate forecast keys")
            check_id(item.model_version)
            if versions.setdefault(item.fold_id, item.model_version) != item.model_version:
                raise ValueError("Changing model inside a fold")
            p = item.probability_up
            if item.reason == "READY":
                check_id(item.snapshot_id)
                if type(p) is not float or not math.isfinite(p) or not 0 <= p <= 1:
                    raise ValueError("Invalid probability")
            elif (
                not isinstance(item.reason, str)
                or not re.fullmatch("[A-Z][A-Z_]*", item.reason)
                or p is not None
                or item.snapshot_id is not None
            ):
                raise ValueError("Invalid abstention")
        if len(set(versions.values())) != len(versions):
            raise ValueError("Reused model across training windows")

    def serialize(self) -> bytes:
        return _json(
            {
                "schema": VERSION,
                "kind": KIND,
                "is_synthetic": True,
                "source": SOURCE,
                "lock_sha256_lf": LOCK_HASH,
                "generated_at": self.generated_at.astimezone(UTC).isoformat(),
                "decisions": [asdict(f) for f in self.decisions],
            }
        ).encode()

    @property
    def run_id(self) -> str:
        return digest(self.serialize())

    @property
    def versions(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(f.model_version for f in self.decisions))

    def rows(self) -> list[dict]:
        """Derive times from the independent schedule. Never accept caller-supplied entry times."""
        result = []
        run_id = self.run_id
        cutoffs = {f: fitting_days(f)[-1].date() for f in range(1, len(self.versions) + 1)}
        for f in self.decisions:
            if f.reason != "READY":
                continue
            day = date.fromisoformat(f.prediction_date)
            as_of = forecast_cutoff(day)
            # All development entries are regular sessions in June through August.
            entry = datetime.combine(as_of.date(), time(9, 15), IST)
            cutoff = cutoffs[f.fold_id]
            result.append(
                {
                    "schema_version": VERSION,
                    "prediction_id": digest(_json(asdict(f)).encode()),
                    "security_id": f"fixture-{f.symbol}",
                    "symbol": f.symbol,
                    "exchange": "SYNTHETIC_NSE",
                    "prediction_date": day,
                    "as_of_at": as_of,
                    "generated_at": self.generated_at.astimezone(UTC),
                    "earliest_entry_at": entry,
                    "horizon_sessions": 5,
                    "target_end_session": fifth_session(day),
                    "availability_basis": _AVAILABILITY,
                    "probability_up": f.probability_up,
                    "predicted_class": int(f.probability_up >= 0.5),
                    "threshold": 0.5,
                    "target_definition": TARGET,
                    "prediction_kind": KIND,
                    "model_version": f.model_version,
                    "run_id": run_id,
                    "fold_id": f.fold_id,
                    "training_cutoff": cutoff,
                    "calibration_cutoff": None,
                    "latest_label_available_at": receipt(cutoff),
                    "snapshot_id": f.snapshot_id,
                    "feature_version": SCHEMA,
                    "source": SOURCE,
                    "is_synthetic": True,
                }
            )
        return result

    def save(self, root: Path) -> str:
        """Publish immutable projections first, then the audit record as the commit marker."""
        directory(root).mkdir(parents=True, exist_ok=True)
        rows = self.rows()
        key = self.run_id
        for suffix, data in (
            ("csv", _csv(rows)),
            ("parquet", _parquet(rows)),
            ("json", self.serialize()),
        ):
            _publish(root / f"{key}.{suffix}", data, digest(data))
        return key


def _csv(rows: list[dict]) -> bytes:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=ARROW_SCHEMA.names, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: v.isoformat() if isinstance(v, date) else v for k, v in row.items()})
    return buf.getvalue().encode()


def _parquet(rows: list[dict]) -> bytes:
    return _encode_table([[r[k] for r in rows] for k in ARROW_SCHEMA.names], ARROW_SCHEMA)


def _parse_csv(data: bytes) -> list[dict]:
    reader = csv.DictReader(io.StringIO(data.decode(), newline=""), strict=True)
    if reader.fieldnames != ARROW_SCHEMA.names:
        raise ValueError("Unexpected CSV fields")
    convert = {
        _TEXT: str,
        _DATE: date.fromisoformat,
        _TIME: datetime.fromisoformat,
        pa.int8(): int,
        pa.float64(): float,
        pa.bool_(): {"True": True, "False": False}.__getitem__,
    }
    return [
        {
            k: None if k == "calibration_cutoff" and v == "" else convert[_FIELDS[k]](v)
            for k, v in r.items()
        }
        for r in reader
    ]


def _from_bytes(data: bytes) -> Ledger:
    try:
        obj = json.loads(data)
        ledger = Ledger(
            datetime.fromisoformat(obj["generated_at"]),
            tuple(Forecast(**r) for r in obj["decisions"]),
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("Malformed prediction ledger") from exc
    if ledger.serialize() != data:
        raise ValueError("Incompatible ledger mode, version or protocol")
    return ledger


def read_for_p4(root: Path, run_id: str, *, purpose: str) -> Ledger:
    """Mock import. Rebuild both projections from a trusted run ID before accepting them."""
    if purpose != "synthetic_development":
        raise ValueError("Synthetic development replay cannot enter final research or trading")
    check_id(run_id)
    directory(root)
    ledger = _from_bytes(_verified_bytes(root / f"{run_id}.json", run_id))
    rows = ledger.rows()
    # Exact content checks cover extra fields, malformed types, edited timestamps and mixed modes.
    csv_data = _verified_bytes(root / f"{run_id}.csv", digest(_csv(rows)))
    pq_data = _verified_bytes(root / f"{run_id}.parquet", digest(_parquet(rows)))
    table = pq.ParquetFile(pa.BufferReader(pq_data)).read()
    if (
        not table.schema.equals(ARROW_SCHEMA, check_metadata=True)
        or table.to_pylist() != rows
        or _parse_csv(csv_data) != rows
    ):
        raise ValueError("Prediction round trip changed the ledger")
    return ledger
