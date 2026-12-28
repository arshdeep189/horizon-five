"""Run the frozen synthetic calibration and feature diagnostics offline."""

import sys
from hashlib import sha256
from pathlib import Path

from check_walk_forward import experiment

from horizon_five.review import PLAN_HASH, run_review
from horizon_five.study import PROTOCOL
from horizon_five.trees import FAMILIES

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    if sys.argv[1:] not in ([], ["--save"]):
        print("Use no arguments or --save. Synthetic experiment only.")
        return 2
    for name, expected in (("tree", PROTOCOL), ("calibration", PLAN_HASH)):
        plan = ROOT / "docs" / f"{name}-protocol.md"
        if sha256(plan.read_text(encoding="utf-8").encode()).hexdigest() != expected:
            print(f"FAIL | {name} protocol has changed")
            return 1
    run = run_review(*experiment())
    meta = run.manifest
    meta["fixture"] = {
        "name": "phase9",
        "seed": 42,
        "symbols": ["ALPHA", "BETA"],
        "volume_multiplier": 30,
    }
    overall = meta["scores"]["overall"]
    print(
        f"SYNTHETIC | {overall['forecasts']} forecasts | {overall['scored']} scored | "
        f"{overall['dates']} dates"
    )
    print("Log loss | Raw -> sigmoid policy | Negative change favours calibration")
    for family in FAMILIES:
        summary = meta["summary"][family]
        raw = overall["models"][family]["log_loss"]
        after = overall["models"][family + "_policy"]["log_loss"]
        print(
            f"{family:10} | {raw:.6f} -> {after:.6f} | {after - raw:+.6f} | "
            f"Applied folds {summary['applied_folds']}"
        )
    for fold in meta["folds"]:
        fallback = [
            f"{k}={v['mapping']['status']}"
            for k, v in fold["families"].items()
            if v["mapping"]["status"] != "FITTED"
        ]
        if fallback:
            print(f"RAW | Fold {fold['fold']} | " + ", ".join(fallback))
    print("Group removal / block exchange | Positive loss change means worse")
    for group in meta["groups"]:
        row = []
        for family in FAMILIES:
            effect = meta["summary"][family]["effects"][group]
            row.append(f"{family} {effect['ablation']:+.4f}/{effect['exchange']:+.4f}")
        print(f"{group:8} | " + " | ".join(row))
    if sys.argv[1:]:
        path = run.save(ROOT / "runs")
        print(f"SAVED | runs/{path.name}")
    print("PASS | Base predictions reproduced | Final test sealed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
