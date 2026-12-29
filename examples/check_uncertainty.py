"""Replay synthetic development evidence. No market access or final-evaluation option."""

import sys
from hashlib import sha256
from pathlib import Path

from check_walk_forward import experiment_with_market
from uncertainty_report import render

from horizon_five.data.storage import _publish
from horizon_five.evidence import read_lock, run_evidence
from horizon_five.review import run_review

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    """Check plans before generating development data and preserve failures."""
    if sys.argv[1:] not in ([], ["--save"]):
        print("Use no arguments or --save. Synthetic development only.")
        return 2
    docs = ROOT / "docs"
    try:
        read_lock(docs)
        print("SYNTHETIC | Replaying development folds and five long controls...", flush=True)
        x, y, plans, market = experiment_with_market()
        result = run_evidence(run_review(x, y, plans), market, docs)
    except (ValueError, OSError) as error:
        print(f"FAIL | {error}")
        return 1
    report = result.manifest["evidence"]
    overall = result.manifest["scores"]["overall"]
    print(
        f"LEDGER | {overall['forecasts']} forecasts | {overall['scored']} scored | "
        f"{overall['dates']} dates"
    )
    print("Mean log loss difference | Negative favours the candidate")
    print("Model             Frequency     Momentum")
    for name, refs in report["comparisons"].items():
        print(f"{name:16} {refs['frequency']['delta']:+11.6f} {refs['momentum']['delta']:+12.6f}")
    primary = report["comparisons"]["logistic"]["frequency"]
    lo, hi = primary["central_95"]
    print(f"PILOT | 256 whole-fold resamples | [{lo:+.6f}, {hi:+.6f}] | Sensitivity only")
    for axis in ("regime", "confidence"):
        for key, group in report["groups"]["logistic"][axis].items():
            warning = " | SPARSE" if group["sparse"] else ""
            print(
                f"{axis.upper()} | {key} | {group['n']} rows | {group['dates']} dates | "
                f"{group['errors']} errors{warning}"
            )
    controls = report["controls"]
    for name, row in controls["summary"].items():
        print(
            f"LAB | {name:8} | Mean {row['mean_delta']:+.6f} | "
            f"Lower loss {row['lower_loss']}/5 | Intervals including zero {row['includes_zero']}/5"
        )
    if sys.argv[1:]:
        path = result.save(ROOT / "runs")
        page = render(result.manifest, path.stem).encode("utf-8")
        digest = sha256(page).hexdigest()
        html = path.with_name(f"uncertainty-{digest}.html")
        _publish(html, page, digest)
        print(f"SAVED | runs/{path.name}\nSAVED | runs/{html.name}")
    if not controls["direction_check"]:
        print("REVIEW | Unexpected control direction. Preserve this result.")
        return 1
    print("PASS | Raw lr_1 frozen | Synthetic final run unopened | Real training blocked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
