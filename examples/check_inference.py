"""Save, reload and verify the synthetic development replay without a market connection."""

import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from horizon_five.data.storage import StorageError
from horizon_five.evidence import read_lock
from horizon_five.handoff import Ledger, read_for_p4
from horizon_five.inference import SCHEDULE, replay
from horizon_five.persistence import fit_development, load_bundle
from horizon_five.pilot import SYMBOLS

ROOT = Path(__file__).resolve().parents[1]


def _commit() -> str | None:
    """Record the checkout base when present. The bundle separately hashes installed code."""
    if not (ROOT / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            timeout=8,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _read(root: Path, run_id: str) -> Ledger:
    return read_for_p4(root / "exports", run_id, purpose="synthetic_development")


def _create(root: Path) -> Ledger:
    print("SYNTHETIC | Fitting four development folds, seed 42", flush=True)
    fits = fit_development(ROOT / "docs", source_commit=_commit())
    path = root / "models"
    restored = tuple(load_bundle(path, model.save(path)) for model, _ in fits)
    predictions, error = replay(restored, tuple(pipeline for _, pipeline in fits))
    ledger = Ledger(datetime.now(UTC), tuple(predictions))
    print(f"PASS | {len(restored)} models reloaded | Max probability error {error:.3e}")
    key = ledger.save(root / "exports")
    if _read(root, key) != ledger:
        raise ValueError("Round trip changed the saved run")
    if len(ledger.rows()) != len(SCHEDULE) * len(SYMBOLS):
        raise ValueError(f"Unexpected abstention. Inspect the development audit for {key}")
    return ledger


def _verify(root: Path, run_id: str) -> Ledger:
    print("SYNTHETIC | Read-only replay without labels or refitting", flush=True)
    read_lock(ROOT / "docs")
    ledger = _read(root, run_id)
    restored = tuple(load_bundle(root / "models", k) for k in ledger.versions)
    predictions, _ = replay(restored)
    if tuple(predictions) != ledger.decisions:
        raise ValueError("Replay does not reproduce the saved decisions")
    print("PASS | Saved models reproduced every decision without refitting")
    return ledger


def main() -> int:
    args = sys.argv[1:]
    try:
        if not args:
            with TemporaryDirectory() as tmp:
                ledger = _create(Path(tmp))
        elif args == ["--save"]:
            ledger = _create(ROOT)
            print("SAVED | models/ and exports/")
            print(f"VERIFY | python examples/check_inference.py --verify {ledger.run_id}")
        elif len(args) == 2 and args[0] == "--verify":
            ledger = _verify(ROOT, args[1])
        else:
            print("Use no arguments, --save or --verify RUN_ID. Synthetic only.")
            return 2
    except (OSError, StorageError, ValueError, ArithmeticError) as exc:
        print(f"FAIL | {exc}")
        return 1
    rows = ledger.rows()
    print(
        f"PASS | CSV + Parquet | {len(rows)} forecasts | {len(ledger.decisions) - len(rows)} holds"
    )
    if rows:
        first = rows[0]
        print(
            f"REPLAY | {first['symbol']} | {first['prediction_date']} | "
            f"Raw probability {first['probability_up']:.6f}"
        )
    print("HOLD | Synthetic development only | No live use or P4 final research")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
