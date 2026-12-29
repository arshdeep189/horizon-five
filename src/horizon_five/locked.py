"""Single-attempt local execution and read-only verification of the frozen study."""

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from horizon_five.baselines import LOGISTIC, MODELS
from horizon_five.data.catalog import _json
from horizon_five.data.market import generate_market
from horizon_five.data.regimes import SIDEWAYS
from horizon_five.data.storage import _publish, _verified_bytes
from horizon_five.data.universe import WINDOW
from horizon_five.evidence import FILES, LOCK_HASH, read_lock
from horizon_five.final_study import DAYS, align, study
from horizon_five.model_card import render_card
from horizon_five.persistence import _versions, digest, directory
from horizon_five.pilot import SEED, SYMBOLS

FOLDER = "phase16"
SCHEMA = "horizon-five/locked-evaluation/v1"
STAGES = ("attempt", "training", "model", "forecasts", "outcomes", "summary", "model-card")


@dataclass(frozen=True, slots=True)
class Result:
    """Verified records for reporting. No estimator or generator is needed to view them."""

    receipt_id: str
    attempt: dict
    training: dict
    model: dict
    forecasts: dict
    outcomes: dict
    summary: dict
    card: str


def _plan(docs: Path) -> dict:
    lock = read_lock(docs)
    spec = lock["reserved_simulation"]
    if (
        spec["attempts"] != 1
        or spec["open_in_phase"] != 16
        or spec["warmup"] != [0, WINDOW - 1]
        or spec["fit"] != [59, 119]
        or spec["reserved_unused"] != [119, 139]
        or spec["evaluate"] != [139, len(DAYS)]
        or spec["raw_volume_multiplier"] != 30
        or tuple(spec["universe"]) != SYMBOLS
        or lock["development"]["fixture_seed"] != SEED
        or spec["seed"] == SEED
        or lock["candidate"]["parameters"] != dict(LOGISTIC)
        or MODELS != ("frequency", "momentum", "logistic")
        or lock["candidate"]["calibration"] != "raw"
        or lock["target"]["horizon_sessions"] != 5
        or lock["real_market_training"]
        or lock["p4_trading_use"]
    ):
        raise ValueError("Frozen configuration mismatch")
    return spec


def _sources() -> str:
    package = Path(__file__).resolve().parent
    names = sorted([*package.glob("*.py"), *(package / "data").glob("*.py")])
    hashes = {
        p.relative_to(package).as_posix(): digest(p.read_text(encoding="utf-8").encode())
        for p in names
    }
    return digest(_json(hashes).encode())


def _time() -> str:
    return datetime.now(UTC).isoformat()


def _file(folder: Path, name: str) -> Path:
    return folder / (name + (".md" if name == "model-card" else ".json"))


def _write(path: Path, data: bytes) -> str:
    key = digest(data)
    _publish(path, data, key)
    return key


def _execute(folder: Path, spec: dict, *, locked: bool, commit: str | None) -> Result:
    """Claim the directory before accessing any simulation. Never reset or auto-retry."""
    seed = spec["seed"] if locked else SEED
    attempt = {
        "schema": SCHEMA,
        "locked": locked,
        "is_synthetic": True,
        "real_training": False,
        "p4_trading_use": False,
        "seed": seed,
        "started_at": _time(),
        "lock_sha256": LOCK_HASH,
        "protocol_files": FILES,
        "source_commit": commit,
        "package_sha256_lf": _sources(),
        "versions": dict(_versions()),
        "generator": "SIDEWAYS",
        "positions": {k: spec[k] for k in ("warmup", "fit", "reserved_unused", "evaluate")},
    }
    try:
        folder.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise ValueError(
            "Attempt already claimed. Use --report. Do not delete the record."
        ) from exc

    hashes = {}

    def save(name: str, record: dict) -> None:
        payload = {
            "schema": SCHEMA,
            "locked": locked,
            "is_synthetic": True,
            "lock_sha256": LOCK_HASH,
            "stage": name,
            "data": record,
        }
        hashes[name] = _write(_file(folder, name), _json(payload).encode())

    try:
        save("attempt", attempt)
        raw = generate_market(len(DAYS), seed=seed, universe=spec["universe"], regime=SIDEWAYS)
        panel = align(raw, seed)
        summary = study(panel, seed, save)
        save("summary", summary)
        training = _read_stage(folder, "training", hashes, locked)
        card = render_card(attempt, training, summary)
        hashes["model-card"] = _write(_file(folder, "model-card"), card.encode())
        if tuple(hashes) != STAGES:
            raise ValueError("Incomplete or out-of-order execution")
        receipt = _json(
            {"schema": SCHEMA, "locked": locked, "finished_at": _time(), "files": hashes}
        ).encode()
        _write(folder / f"complete-{digest(receipt)}.json", receipt)
    except BaseException as exc:
        # Even an abrupt process termination leaves the exclusive directory in place.
        failure = {
            "failed_at": _time(),
            "error_type": type(exc).__name__,
            "completed": hashes,
            "locked": locked,
            "retry": False,
        }
        _write(folder / "failed.json", _json(failure).encode())
        raise
    return _load(folder, locked)


def _read_stage(folder: Path, name: str, hashes: dict, locked: bool) -> dict:
    raw = _verified_bytes(_file(folder, name), hashes[name])
    item = json.loads(raw)
    if (
        item.get("schema") != SCHEMA
        or item.get("locked") is not locked
        or item.get("stage") != name
        or item.get("is_synthetic") is not True
        or item.get("lock_sha256") != LOCK_HASH
    ):
        raise ValueError("Incompatible stage or mixed execution modes")
    return item["data"]


def _load(folder: Path, locked: bool) -> Result:
    directory(folder)
    if (folder / "failed.json").exists():
        raise ValueError("Failed attempt preserved in failed.json. No automatic retry.")
    receipts = list(folder.glob("complete-*.json"))
    if len(receipts) != 1 or not re.fullmatch(r"complete-[a-f0-9]{64}\.json", receipts[0].name):
        raise ValueError("No unique completed receipt. Preserve any existing attempt.")
    key = receipts[0].stem.removeprefix("complete-")
    receipt = json.loads(_verified_bytes(receipts[0], key))
    if (
        receipt.get("schema") != SCHEMA
        or receipt.get("locked") is not locked
        or set(receipt.get("files", {})) != set(STAGES)
    ):
        raise ValueError("Incomplete receipt or wrong mode")
    hashes = receipt["files"]
    data = {name: _read_stage(folder, name, hashes, locked) for name in STAGES[:-1]}
    card = _verified_bytes(_file(folder, "model-card"), hashes["model-card"]).decode()
    return Result(key, card=card, **data)


def rehearse(root: Path, *, commit: str | None = None) -> Result:
    """Execute all stages with the previously observed seed 42 in temporary storage."""
    spec = _plan(root / "docs")
    with TemporaryDirectory() as work:
        return _execute(Path(work) / "rehearsal", spec, locked=False, commit=commit)


def open_once(root: Path, *, commit: str | None = None) -> Result:
    """Explicit local action. The reservation survives crashes and study failures."""
    spec = _plan(root / "docs")
    runs = directory(root / "runs")
    runs.mkdir(exist_ok=True)
    return _execute(runs / FOLDER, spec, locked=True, commit=commit)


def report(root: Path) -> Result:
    """Read the exact retained results without any generation, fitting or scoring."""
    spec = _plan(root / "docs")
    result = _load(directory(root / "runs") / FOLDER, True)
    if result.attempt["seed"] != spec["seed"] or result.attempt["locked"] is not True:
        raise ValueError("Execution does not match the reservation")
    return result
