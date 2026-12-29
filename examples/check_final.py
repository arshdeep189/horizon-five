"""Phase 16. Default to an offline rehearsal. The real-data gate stays closed."""

import sys
from pathlib import Path

from check_inference import _commit

from horizon_five.data.storage import StorageError
from horizon_five.locked import open_once, rehearse, report

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    args = sys.argv[1:]
    try:
        if args in ([], ["--rehearse"]):
            print("REHEARSAL | Development seed 42 | No reserved data", flush=True)
            result = rehearse(ROOT, commit=_commit())
        elif args == ["--open-once"]:
            print("LOCKED | One synthetic attempt | Never retry after a failure", flush=True)
            result = open_once(ROOT, commit=_commit())
        elif args == ["--report"]:
            result = report(ROOT)
        else:
            print("Use --rehearse, --open-once or --report separately.")
            return 2
    except (ValueError, OSError, StorageError, ArithmeticError) as exc:
        print(f"STOP | {exc}")
        return 1
    mode = "LOCKED" if result.attempt["locked"] else "REHEARSAL"
    summary = result.summary
    scores = summary["scores"]
    print(
        f"{mode} | Fit {result.training['used']} | Forecasts {scores['forecasts']} | "
        f"Scored {scores['scored']} | Dates {scores['dates']}"
    )
    print(f"{mode} | Dispositions {summary['dispositions']}")
    for ref in ("frequency", "momentum"):
        stats = summary["comparisons"][ref]
        diff = stats["log_loss"]
        text = "unavailable" if diff is None else f"{diff:+.6f}"
        bounds = stats["intervals"]["20"]
        band = "withheld" if bounds is None else f"[{bounds[0]:+.6f}, {bounds[1]:+.6f}]"
        print(f"{mode} | Logistic minus {ref} | {text} | 95% {band} | {stats['decision']}")
    if result.attempt["locked"]:
        print(f"RECEIPT | {result.receipt_id}")
        print("SAVED | runs/phase16/model-card.md | Read again with --report")
    else:
        print("PASS | Rehearsal verified | Reserved simulation not accessed")
    print("SYNTHETIC | No real training, trading or P4 final research")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
