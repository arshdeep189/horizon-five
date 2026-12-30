"""Offline synthetic schedule and exclusion audit. No model selection or private inputs."""

from collections import Counter

import pandas as pd

from horizon_five.data.market import generate_market
from horizon_five.expansion.clock import SYMBOLS, UNIVERSE, Block, Clock
from horizon_five.expansion.ledger import coverage, decisions, learning_rows, record_evaluation
from horizon_five.expansion.panel import Panel, prepare_panel


def audit(panel: Panel, block: Block) -> dict:
    schedule = decisions(panel, block)
    ready = schedule.index[schedule.eligibility.eq("READY")]
    saved = []
    rows = record_evaluation(
        panel, block, pd.Series(0.5, index=ready), model_id="constant-half-check", save=saved.append
    )
    if len(saved) != 1 or "target" in saved[0] or not rows.index.equals(saved[0].index):
        raise RuntimeError("Forecast history differs from the original schedule")
    return coverage(rows, block)


def main() -> None:
    clock = Clock()
    path = generate_market(clock.size, seed=42, universe=UNIVERSE)
    panel = prepare_panel(clock, path)
    print("SYNTHETIC | Engineering seed 42 | Constant 0.5 | No model fit")
    print(f"PASS | {clock.size} sessions | {len(SYMBOLS)} stocks | {len(panel.bars)} bars")
    totals = Counter()
    plan = clock.blocks()
    for block in plan:
        maximum = len(block.scorable) * len(SYMBOLS)
        if block.role != "evaluation":
            rows = learning_rows(panel, block)
            if rows.target.count() != maximum:
                raise RuntimeError("Unexpected learning coverage")
            continue
        report = audit(panel, block)
        if not report["complete"] or report["scored"] != maximum:
            raise RuntimeError("Unexpected evaluation coverage")
        totals.update({k: report[k] for k in ("scheduled", "issued", "scored", "dates")})
        print(
            f"PASS | Fold {block.fold} | [{block.start}, {block.stop})"
            f" | Scored {report['scored']} | Boundary exclusions {report['reasons']['OVERLAP']}"
        )
    print(
        f"TOTAL | Scheduled {totals['scheduled']} | Issued {totals['issued']}"
        f" | Scored {totals['scored']} | Dates {totals['dates']}"
    )

    first = plan[2]
    for count in (1, len(SYMBOLS)):
        holds = {(first.start, s): "MISSING_EVIDENCE" for s in SYMBOLS[:count]}
        report = audit(prepare_panel(clock, path, holds=holds), first)
        expected_gaps = (first.start,) if count == len(SYMBOLS) else ()
        if (
            report["reasons"].get("MISSING_EVIDENCE") != count
            or report["scheduled"] != 2400
            or report["scored"] != 2340 - count
            or report["gaps"] != expected_gaps
            or report["complete"]
        ):
            raise RuntimeError("Eligibility audit lost a scheduled key")
        print(
            f"OUTAGE | Held {count} | Scheduled {report['scheduled']} | Issued {report['issued']}"
            f" | Scored {report['scored']} | Gaps {list(report['gaps'])}"
        )
    print("PASS | All decisions accounted for | No private or locked run accessed")


if __name__ == "__main__":
    main()
