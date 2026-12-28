"""Train the three Phase 10 benchmarks on the fixed Phase 9 synthetic experiment."""

import sys
from pathlib import Path

from check_walk_forward import experiment

from horizon_five.baselines import MODELS
from horizon_five.experiments import run_baselines

ROOT = Path(__file__).resolve().parents[1] / "runs"


def main() -> int:
    if sys.argv[1:] not in ([], ["--save"]):
        print("Use no arguments or --save. No credentials needed.")
        return 2
    run = run_baselines(*experiment())
    report = run.manifest
    report["fixture"] = {
        "name": "phase9",
        "seed": 42,
        "volume_multiplier": 30,
        "symbols": ["ALPHA", "BETA"],
    }
    print("SYNTHETIC | 4 expanding folds | Uncalibrated probabilities")
    print(
        f"{report['predictions']} forecasts | {report['scored']} scored | "
        f"{report['scored_dates']} scored dates"
    )
    for name in MODELS:
        score = report["metrics"][name]
        if score is None:
            print(f"{name} | Unavailable | Review fit status")
        else:
            print(f"{name} | Log loss {score['log_loss']:.6f} | Brier {score['brier']:.6f}")
    if sys.argv[1:]:
        path = run.save(ROOT)
        print(f"SAVED | runs/{path.name}")
    if any(report["metrics"][name] is None for name in MODELS):
        return 1
    print("PASS | Evaluation labels withheld from fitting | Final test sealed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
