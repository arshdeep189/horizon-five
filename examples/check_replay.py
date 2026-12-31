"""Rebuild the public replay offline and compare the four fits with the reviewed release."""

import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from horizon_five.handoff import Ledger
from horizon_five.inference import replay
from horizon_five.persistence import LOCK_HASH, fit_development, load_bundle
from horizon_five.pilot import DAYS, SEED, SYMBOLS, development_pilot

ROOT = Path(__file__).resolve().parents[1]
# The unchanged Phase 15 implementation in this historical checkout produced the demo.
BASE = "04b03d7271afe337e7ade0d9629f4e5576fec271"


def rebuild() -> dict:
    """Only the public seed-42 development fixture enters this projection."""
    fits = fit_development(ROOT / "docs", source_commit=BASE)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        models = [load_bundle(path, m.save(path)) for m, _ in fits]
    decisions, _ = replay(tuple(models), tuple(pipeline for _, pipeline in fits))
    ledger = Ledger(datetime.now(UTC), tuple(decisions))
    if len(ledger.rows()) != 120:
        raise ValueError("Incomplete development replay")
    manifests = [json.loads(m.serialize()) for m in models]
    fields = (
        "fold_id",
        "fit_rows",
        "training_start",
        "last_fit_signal",
        "training_cutoff",
        "valid_signals",
        "training_snapshot_id",
    )
    bars = development_pilot().bars
    return {
        "scope": "synthetic_development",
        "seed": SEED,
        "generated_at": ledger.generated_at.isoformat(),
        "source_commit": BASE,
        "protocol": LOCK_HASH,
        "versions": manifests[0]["versions"],
        "implementation": manifests[0]["implementation_sha256_lf"],
        "models": [
            {"version": m.model_version, **{k: record[k] for k in fields}}
            for m, record in zip(models, manifests, strict=True)
        ],
        "sessions": [d.isoformat() for d in DAYS.date],
        "close": {s: bars.xs(s, level="symbol").close.tolist() for s in SYMBOLS},
        "forecasts": [
            [row.prediction_date, row.symbol, row.fold_id, row.probability_up, row.snapshot_id]
            for row in decisions
        ],
    }


def main() -> None:
    """Allow environment-specific model IDs. Demand numerical and calendar agreement."""
    from horizon_five.replay import read_release

    saved = read_release(ROOT / "docs")
    fresh = rebuild()
    for name in ("scope", "seed", "protocol", "sessions", "implementation"):
        if fresh[name] != saved[name]:
            raise ValueError(f"Replay changed | {name}")
    for left, right in zip(fresh["models"], saved["models"], strict=True):
        for field in (
            "fold_id",
            "fit_rows",
            "training_start",
            "last_fit_signal",
            "training_cutoff",
            "valid_signals",
        ):
            if left[field] != right[field]:
                raise ValueError(f"Fold changed | {field}")
    for symbol in SYMBOLS:
        np.testing.assert_allclose(
            fresh["close"][symbol], saved["close"][symbol], rtol=0, atol=1e-10
        )
    peak = 0.0
    for left, right in zip(fresh["forecasts"], saved["forecasts"], strict=True):
        if left[:3] != right[:3] or (left[3] >= 0.5) != (right[3] >= 0.5):
            raise ValueError("Forecast identity or class changed")
        peak = max(peak, abs(left[3] - right[3]))
    if peak > 1e-8:
        raise ValueError(f"Probability drift | {peak:.3g}")
    print("PASS | Synthetic seed 42 | 4 restored models | 120 matching classes")
    print(f"PASS | Maximum absolute probability difference {peak:.3g}")
    print("OFFLINE | No private archive or locked evaluation | No release files changed")


if __name__ == "__main__":
    main()
