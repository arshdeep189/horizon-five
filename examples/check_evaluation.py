"""Rebuild the Phase 10 synthetic run and audit its out-of-sample probabilities."""

import json
import sys
from hashlib import sha256
from pathlib import Path

from check_walk_forward import experiment

from horizon_five.baselines import MODELS
from horizon_five.data.storage import _publish
from horizon_five.evaluation import evaluate
from horizon_five.experiments import run_baselines

ROOT = Path(__file__).resolve().parents[1] / "runs"
TEMPLATE = Path(__file__).with_name("evaluation.html")


def save(report: dict) -> list[Path]:
    """Write immutable, standalone outputs to the ignored local runs directory."""
    if ROOT.is_symlink() or ROOT.is_junction():
        raise ValueError("Use a regular run directory")
    ROOT.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, sort_keys=True, allow_nan=False, indent=2)
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "__REPORT_JSON__", data.replace("<", r"\u003c")
    )
    paths = []
    for extension, content in (("json", data), ("html", html)):
        payload = content.encode("utf-8")
        key = sha256(payload).hexdigest()
        path = ROOT / f"evaluation-{key}.{extension}"
        _publish(path, payload, key)
        paths.append(path)
    return paths


def number(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.6f}"


def main() -> int:
    if sys.argv[1:] not in ([], ["--save"]):
        print("Use no arguments or --save. Synthetic exercise only.")
        return 2
    run = run_baselines(*experiment())
    report = evaluate(run)
    overall = report["overall"]
    print("SYNTHETIC | Uncalibrated | Reporting threshold 0.50")
    print(
        f"{overall['forecasts']} forecasts | {overall['scored']} scored | "
        f"{overall['dates']} dates | {overall['positives']} positive"
    )
    for name in MODELS:
        m = overall["models"][name]
        reference = run.manifest["metrics"][name]
        if reference is None or any(m.get(k) != v for k, v in reference.items()):
            print(f"FAIL | {name} unavailable or inconsistent with Phase 10")
            return 1
        print(
            f"{name} | Log loss {number(m['log_loss'])} | Accuracy {number(m['accuracy'])} | "
            f"ROC-AUC {number(m['roc_auc'])} | AP {number(m['average_precision'])}"
        )
    for name, delta in overall["paired"]["logistic"].items():
        print(
            f"Logistic minus {name} | Log loss {delta['log_loss']:+.6f} | "
            f"Brier {delta['brier']:+.6f}"
        )
    for fold, block in report["folds"].items():
        status = block["models"]["logistic"]["status"]
        if status != "OK":
            print(f"REVIEW | Fold {fold} | {status} | Ranking metrics unavailable")
    if sys.argv[1:]:
        for path in save(report):
            print(f"SAVED | runs/{path.name}")
    print("PASS | Phase 10 losses reproduced | Final test sealed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
