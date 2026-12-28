"""Compare five probability forecasts on the synthetic walk-forward panel."""

import sys
from hashlib import sha256
from pathlib import Path

from check_walk_forward import experiment

from horizon_five.study import MODELS, PROTOCOL, run_search
from horizon_five.trees import FAMILIES

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "tree-protocol.md"


def main() -> int:
    if sys.argv[1:] not in ([], ["--save"]):
        print("Use no arguments or --save. Synthetic experiment only.")
        return 2
    if sha256(PLAN.read_text(encoding="utf-8").encode()).hexdigest() != PROTOCOL:
        print("FAIL | Search protocol differs from the frozen version")
        return 1
    run = run_search(*experiment())
    meta = run.manifest
    meta["fixture"] = {
        "name": "phase9",
        "seed": 42,
        "symbols": ["ALPHA", "BETA"],
        "volume_multiplier": 30,
    }
    total = meta["sequential"]["overall"]
    print(
        f"SYNTHETIC | {len(meta['configurations'])} configurations | "
        f"{meta['budget']} planned fits | Uncalibrated"
    )
    print(f"{total['forecasts']} forecasts | {total['scored']} scored | {total['dates']} dates")
    failures = []
    for fold in meta["folds"]:
        choices = " ".join(fold["chosen"].values())
        print(f"Fold {fold['fold']} | Earlier windows {fold['prior_folds']} | {choices}")
        for name, record in fold["trials"].items():
            if record["status"] != "OK":
                failures.append(f"Fold {fold['fold']} | {name} | {record['status']}")
    print("Sequential comparison | Lower loss is better")
    for name in MODELS:
        metrics = total["models"][name]
        if "log_loss" not in metrics:
            print(f"{name} | {metrics['status']}")
            continue
        print(f"{name:10} | Log loss {metrics['log_loss']:.6f} | Brier {metrics['brier']:.6f}")
    print("Selected model diagnostics | Mean per fold | Timing varies by machine")
    for family in FAMILIES:
        rows = [f["trials"][f["chosen"][family]] for f in meta["folds"]]
        if all(r["gap"] is not None for r in rows):
            gap = sum(r["gap"] for r in rows) / len(rows)
            ms = 1000 * sum(r["fit_seconds"] for r in rows) / len(rows)
            print(f"{family:10} | Validation minus training loss {gap:+.6f} | Fit {ms:.1f} ms")
    print(f"Retrospective nomination only | {meta['development_nomination']}")
    if sys.argv[1:]:
        path = run.save(ROOT / "runs")
        print(f"SAVED | runs/{path.name}")
    for failure in failures:
        print(f"REVIEW | {failure}")
    if failures or not total["scored"]:
        print("FAIL | Incomplete comparison")
        return 1
    print("PASS | Paired development scores | Final test sealed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
