"""P4 development-only contract, timing, tamper detection and separate abstentions."""

import json
import runpy
import sys
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from horizon_five import handoff
from horizon_five.data.calendar import IST, fifth_session, forecast_cutoff
from horizon_five.data.storage import StorageError
from horizon_five.handoff import ARROW_SCHEMA, Ledger, read_for_p4
from horizon_five.inference import SCHEDULE, Forecast
from horizon_five.pilot import SYMBOLS

ROOT = Path(__file__).resolve().parents[1]
PURPOSE = "synthetic_development"


@pytest.fixture(scope="module")
def ledger():
    forecasts = tuple(
        Forecast(
            day.isoformat(), s, i, str(i) * 64, "a" * 64, 0.5 if s == "ALPHA" else 0.375, "READY"
        )
        for i, day in SCHEDULE
        for s in SYMBOLS
    )
    return Ledger(datetime(2024, 1, 10, 0, 0, 0, 234567, tzinfo=UTC), forecasts)


def test_auditable_timing_and_schema(ledger):
    rows = ledger.rows()
    assert len(rows) == len({r["prediction_id"] for r in rows}) == 120
    assert {r["fold_id"] for r in rows} == {1, 2, 3, 4}
    assert [r["predicted_class"] for r in rows[:2]] == [1, 0]
    assert not set(ARROW_SCHEMA.names) & {"target", "forward_return", "outcome", "label", "price"}
    assert len(ARROW_SCHEMA.names) == 27
    for r in rows:
        day = r["prediction_date"]
        assert r["prediction_kind"] == "synthetic_development_replay" and r["is_synthetic"] is True
        assert r["training_cutoff"] < day
        assert r["latest_label_available_at"] < r["as_of_at"] == forecast_cutoff(day)
        assert r["earliest_entry_at"] == datetime.combine(r["as_of_at"].date(), time(9, 15), IST)
        assert r["as_of_at"] < r["earliest_entry_at"] < r["generated_at"]
        assert r["target_end_session"] == fifth_session(day)
        assert r["calibration_cutoff"] is None and r["run_id"] == ledger.run_id
    holiday = next(r for r in rows if r["prediction_date"] == date(2023, 8, 14))
    assert holiday["earliest_entry_at"].date() == date(2023, 8, 16)
    assert holiday["target_end_session"] == date(2023, 8, 22)


def test_actual_generation_is_distinct_from_stable_predictions(ledger):
    other = replace(ledger, generated_at=ledger.generated_at + timedelta(seconds=1))
    assert other.run_id != ledger.run_id
    assert [r["prediction_id"] for r in other.rows()] == [r["prediction_id"] for r in ledger.rows()]
    for wrong in (
        datetime(2025, 1, 1),
        datetime(2023, 6, 6, tzinfo=UTC),
        datetime.now(UTC) + timedelta(days=1),
    ):
        with pytest.raises(ValueError, match="timestamp"):
            replace(ledger, generated_at=wrong)


def test_csv_and_parquet_round_trip(ledger, tmp_path):
    key = ledger.save(tmp_path)
    assert (
        key == ledger.save(tmp_path) == sha256((tmp_path / f"{key}.json").read_bytes()).hexdigest()
    )
    assert len(list(tmp_path.iterdir())) == 3
    restored = read_for_p4(tmp_path, key, purpose=PURPOSE)
    assert restored == ledger
    file = tmp_path / f"{key}.parquet"
    table = pq.ParquetFile(file).read()
    assert table.schema.equals(ARROW_SCHEMA, check_metadata=True)
    assert table.schema.field("as_of_at").type == pa.timestamp("us", tz="UTC")
    assert table.to_pylist() == restored.rows()
    csv = (tmp_path / f"{key}.csv").read_bytes()
    assert b"08:30:00+05:30" in csv and b"09:15:00+05:30" in csv
    assert handoff._parse_csv(csv) == restored.rows()
    with pytest.raises(ValueError, match="fields"):
        handoff._parse_csv(csv.replace(b"as_of_at", b"other"))


def test_missing_input_preserves_abstention(ledger, tmp_path):
    hold = replace(
        ledger.decisions[0], reason="PANEL_MISSING", probability_up=None, snapshot_id=None
    )
    saved = replace(ledger, decisions=(hold, *ledger.decisions[1:]))
    result = read_for_p4(tmp_path, saved.save(tmp_path), purpose=PURPOSE)
    assert result.decisions[0] == hold
    assert len(result.decisions) == 120 and len(result.rows()) == 119
    assert result.rows()[0]["symbol"] == "BETA"


@pytest.mark.parametrize(
    "purpose", ["", "prospective", "locked", "final_research", "trading", None]
)
def test_never_a_trading_export(ledger, tmp_path, purpose):
    with pytest.raises(ValueError, match="final research"):
        read_for_p4(tmp_path, ledger.run_id, purpose=purpose)


@pytest.mark.parametrize("value", [-0.001, 1.001, True, None, float("nan"), float("inf")])
def test_refuse_invalid_probabilities(ledger, value):
    with pytest.raises(ValueError, match="probability"):
        replace(
            ledger,
            decisions=(replace(ledger.decisions[0], probability_up=value), *ledger.decisions[1:]),
        )


def test_incomplete_mixed_or_duplicate_audit(ledger):
    records = ledger.decisions
    with pytest.raises(ValueError, match="Incomplete"):
        replace(ledger, decisions=records[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        replace(ledger, decisions=(records[1], *records[1:]))
    with pytest.raises(ValueError, match="Changing model"):
        replace(ledger, decisions=(replace(records[0], model_version="e" * 64), *records[1:]))
    with pytest.raises(ValueError, match="Reused model"):
        replace(ledger, decisions=tuple(replace(f, model_version="1" * 64) for f in records))
    with pytest.raises(ValueError, match="abstention"):
        replace(ledger, decisions=(replace(records[0], reason="MISSING"), *records[1:]))


@pytest.mark.parametrize(
    "field,bad",
    [
        ("prediction_kind", "prospective"),
        ("is_synthetic", False),
        ("training_cutoff", date(2023, 6, 6)),
        ("as_of_at", datetime(2023, 6, 7, 10, tzinfo=IST)),
        ("earliest_entry_at", datetime(2023, 6, 6, 9, 15, tzinfo=IST)),
        ("generated_at", datetime(2023, 6, 7, 8, 30, tzinfo=IST)),
        ("target_end_session", date(2023, 6, 14)),
        ("probability_up", 0.51),
        ("predicted_class", 0),
        ("security_id", "fixture-BETA"),
        ("model_version", "b" * 64),
        ("snapshot_id", "c" * 64),
        ("horizon_sessions", 1),
    ],
)
def test_editing_one_row_of_either_projection_fails_closed(ledger, tmp_path, field, bad):
    key = ledger.save(tmp_path)
    rows = ledger.rows()
    rows[0][field] = bad
    for ext, encode in (("csv", handoff._csv), ("parquet", handoff._parquet)):
        path = tmp_path / f"{key}.{ext}"
        original = path.read_bytes()
        path.write_bytes(encode(rows))
        with pytest.raises(StorageError, match="checksum"):
            read_for_p4(tmp_path, key, purpose=PURPOSE)
        path.write_bytes(original)


def test_untrusted_or_incompatible_manifest(ledger, tmp_path, monkeypatch):
    key = ledger.save(tmp_path)
    with pytest.raises(ValueError, match="identifier"):
        read_for_p4(tmp_path, "../exports", purpose=PURPOSE)
    with pytest.raises(ValueError, match="Malformed"):
        handoff._from_bytes(b"{}")
    mixed = ledger.serialize().replace(b"synthetic_development_replay", b"prospective")
    with pytest.raises(ValueError, match="Incompatible"):
        handoff._from_bytes(mixed)
    monkeypatch.setattr(handoff, "_parse_csv", lambda data: [])
    with pytest.raises(ValueError, match="round trip"):
        read_for_p4(tmp_path, key, purpose=PURPOSE)
    (tmp_path / f"{key}.json").write_bytes(mixed)
    with pytest.raises(StorageError, match="checksum"):
        read_for_p4(tmp_path, key, purpose=PURPOSE)


def test_cli_scope_and_no_refit_on_verify(tmp_path, monkeypatch, capsys, ledger):
    main = runpy.run_path(str(ROOT / "examples/check_inference.py"))["main"]

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected fit")

    monkeypatch.setattr(sys, "argv", ["check_inference.py", "--private"])
    main.__globals__.update(ROOT=tmp_path, fit_development=forbidden)
    assert main() == 2
    key = ledger.save(tmp_path / "exports")
    for name in (
        "tree-protocol.md",
        "calibration-protocol.md",
        "uncertainty-protocol.md",
        "synthetic-lock.json",
    ):
        (tmp_path / "docs").mkdir(exist_ok=True)
        (tmp_path / "docs" / name).write_bytes((ROOT / "docs" / name).read_bytes())
    sys.argv[1:] = ["--verify", key]
    assert main() == 1
    main.__globals__.update(
        load_bundle=lambda p, k: k, replay=lambda models: (ledger.decisions, None)
    )
    assert main() == 0
    assert "without refitting" in capsys.readouterr().out
    main.__globals__.update(replay=lambda models: ([], None))
    assert main() == 1
    assert json.loads((tmp_path / "exports" / f"{key}.json").read_bytes())["is_synthetic"]
