"""Exercise the one-attempt gate without opening a reserved simulation."""

import json
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

from horizon_five import locked
from horizon_five.data.storage import StorageError
from horizon_five.evidence import FILES

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def forbid_generation(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("No generator allowed in the controller tests")

    monkeypatch.setattr(locked, "generate_market", blocked)


@pytest.fixture
def stub(tmp_path, monkeypatch):
    """Isolate storage behavior entirely. No forecast or synthetic data is computed."""
    spec = locked._plan(ROOT / "docs")
    monkeypatch.setattr(locked, "_plan", lambda docs: dict(spec, seed=42))
    calls = []

    def generate(n, *, seed, **kwargs):
        assert n == 244 and seed == 42
        calls.append(seed)
        return object()

    def fake_study(panel, seed, save):
        assert seed == 42
        for name in ("training", "model", "forecasts", "outcomes"):
            save(name, {"dummy": True})
        return {"dummy": True}

    monkeypatch.setattr(locked, "generate_market", generate)
    monkeypatch.setattr(locked, "align", lambda raw, seed: raw)
    monkeypatch.setattr(locked, "study", fake_study)
    monkeypatch.setattr(locked, "render_card", lambda *args: "TEST DOUBLE")
    return tmp_path, calls


def test_claim_before_generation_and_no_second_open(stub, monkeypatch):
    root, calls = stub
    result = locked.open_once(root, commit="a" * 40)
    folder = root / "runs" / locked.FOLDER
    assert len(list(folder.iterdir())) == 8
    assert (folder / f"complete-{result.receipt_id}.json").is_file()
    assert result.attempt["source_commit"] == "a" * 40
    with pytest.raises(ValueError, match="already claimed"):
        locked.open_once(root)
    monkeypatch.setattr(locked, "study", lambda *a: pytest.fail("No rescore"))
    assert locked.report(root) == result
    assert calls == [42]
    with pytest.raises(ValueError, match="wrong mode"):
        locked._load(folder, False)
    monkeypatch.setattr(locked, "_plan", lambda docs: {"seed": 99})
    with pytest.raises(ValueError, match="reservation"):
        locked.report(root)


def test_concurrent_start_claims_once(stub):
    root, calls = stub
    barrier = Barrier(2)

    def start(_):
        barrier.wait(timeout=10)
        try:
            locked.open_once(root)
            return "created"
        except ValueError as error:
            assert "claimed" in str(error)
            return "blocked"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(start, range(2))) == ["blocked", "created"]
    assert calls == [42]


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_failure_leaves_attempt_and_previous_stages(stub, monkeypatch, error):
    root, calls = stub
    folder = root / "runs" / locked.FOLDER

    def fail(panel, seed, save):
        assert (folder / "attempt.json").exists()
        save("training", {"used": 2})
        raise error()

    monkeypatch.setattr(locked, "study", fail)
    with pytest.raises(error):
        locked.open_once(root)
    log = json.loads((folder / "failed.json").read_bytes())
    assert log["retry"] is False and log["error_type"] == error.__name__
    assert set(log["completed"]) == {"attempt", "training"}
    assert not list(folder.glob("complete-*.json"))
    with pytest.raises(ValueError, match="Failed attempt"):
        locked.report(root)
    with pytest.raises(ValueError, match="already claimed"):
        locked.open_once(root)
    assert calls == [42]


def test_partial_writes_and_abrupt_termination(stub, monkeypatch):
    root, calls = stub
    folder = root / "runs" / locked.FOLDER
    folder.mkdir(parents=True)
    with pytest.raises(ValueError, match="claimed"):
        locked.open_once(root)
    with pytest.raises(ValueError, match="unique completed"):
        locked.report(root)
    assert not calls

    def incomplete(panel, seed, save):
        save("training", {})
        return {}

    monkeypatch.setattr(locked, "study", incomplete)
    another = root / "isolated"
    another.mkdir()
    with pytest.raises(ValueError, match="out-of-order"):
        locked.open_once(another)
    assert (another / "runs" / locked.FOLDER / "failed.json").exists()


@pytest.mark.parametrize("name", locked.STAGES)
def test_any_edited_artifact_fails_verification(stub, name):
    root, calls = stub
    locked.open_once(root)
    locked._file(root / "runs" / locked.FOLDER, name).write_bytes(b"modified")
    with pytest.raises(StorageError, match="checksum"):
        locked.report(root)
    assert calls == [42]


def test_receipt_and_envelope_checks(stub):
    root, _ = stub
    result = locked.open_once(root)
    folder = root / "runs" / locked.FOLDER
    receipt = folder / f"complete-{result.receipt_id}.json"
    hashes = json.loads(receipt.read_bytes())["files"]
    with pytest.raises(ValueError, match="mixed"):
        locked._read_stage(folder, "summary", hashes, False)
    receipt.write_bytes(b"changed")
    with pytest.raises(StorageError, match="checksum"):
        locked.report(root)


def test_protocol_drift_precedes_claim(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    for name in FILES:
        (docs / name).write_bytes((ROOT / "docs" / name).read_bytes())
    with monkeypatch.context() as patch:
        patch.setattr(locked, "WINDOW", 61)
        with pytest.raises(ValueError, match="configuration"):
            locked.open_once(tmp_path)
    (docs / "synthetic-lock.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Frozen file"):
        locked.open_once(tmp_path)
    assert not (tmp_path / "runs").exists()


def test_cli_uses_rehearsal_by_default(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    main = runpy.run_path(str(ROOT / "examples/check_final.py"))["main"]
    calls = []

    def fake(mode):
        def action(*args, **kw):
            calls.append(mode)
            stats = {"decision": "WITHHELD", "intervals": {"20": None}, "log_loss": None}
            summary = {
                "scores": {"forecasts": 0, "scored": 0, "dates": 0},
                "dispositions": {},
                "comparisons": {"frequency": stats, "momentum": stats},
            }
            return SimpleNamespace(
                attempt={"locked": mode != "dry"},
                summary=summary,
                training={"used": 0},
                receipt_id="placeholder",
            )

        return action

    main.__globals__.update(rehearse=fake("dry"), open_once=fake("claim"), report=fake("read"))
    for args in ([], ["--rehearse"], ["--open-once"], ["--report"]):
        monkeypatch.setattr(sys, "argv", ["check_final.py", *args])
        assert main() == 0
    for args in (["--seed", "42"], ["--private"], ["--open-once", "--report"], ["--reset"]):
        monkeypatch.setattr(sys, "argv", ["check_final.py", *args])
        assert main() == 2
    assert calls == ["dry", "dry", "claim", "read"]

    def missing(root):
        raise ValueError("no receipt")

    main.__globals__.update(report=missing)
    monkeypatch.setattr(sys, "argv", ["check_final.py", "--report"])
    assert main() == 1 and "STOP" in capsys.readouterr().out
