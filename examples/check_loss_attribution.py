"""Phase 16C. Read a completed synthetic receipt and attribute its existing loss gap.

No simulation, fitting, provider access or file writes. This is a descriptive
decomposition of the primary comparison. It never changes the recorded verdict.
"""

import argparse
from collections import Counter, defaultdict
from math import fsum, isclose, isfinite, log, log1p
from pathlib import Path

from horizon_five.data.storage import StorageError
from horizon_five.locked import report

ROOT = Path(__file__).resolve().parents[1]
BANDS = ("LOW", "MID", "HIGH")


def band(p: float) -> str:
    """Use both probability tails, including the exact 60% and 70% boundaries."""
    if p <= 0.30 or p >= 0.70:
        return "HIGH"
    if p <= 0.40 or p >= 0.60:
        return "MID"
    return "LOW"


def loss(p: float, y: int) -> float:
    if type(p) not in (float, int) or not isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Invalid probability")
    safe = min(1 - 1e-15, max(1e-15, p))
    return -log(safe) if y == 1 else -log1p(-safe)


def _index(rows: list[dict]) -> dict:
    keyed = {(r["date"], r["symbol"]): r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError("Duplicate stock-date")
    return keyed


def attribute(forecasts: list[dict], outcomes: list[dict], summary: dict) -> list[tuple]:
    """Keep each row's weight in the full study, including dates with mixed bands."""
    left, right = _index(forecasts), _index(outcomes)
    if left.keys() != right.keys() or len(left) != summary["scheduled"]:
        raise ValueError("Forecast and outcome grids differ")
    daily = defaultdict(list)
    for key, observation in right.items():
        y = observation["target"]
        if observation["reason"] != "USED":
            if y is not None:
                raise ValueError("Excluded row has a target")
            continue
        forecast = left[key]
        if forecast["eligibility"] != "READY" or type(y) is not int or y not in (0, 1):
            raise ValueError("Invalid scored row")
        p = forecast["logistic"]
        diff = loss(p, y) - loss(forecast["frequency"], y)
        daily[key[0]].append((band(p), diff))
    dates = len(daily)
    scores = summary["scores"]
    if not dates or dates != scores["dates"] or sum(map(len, daily.values())) != scores["scored"]:
        raise ValueError("Scored coverage mismatch")
    counts = Counter()
    contributions = {k: [] for k in BANDS}
    for day, rows in daily.items():
        ref = scores["paired"]["logistic"]["frequency"]["daily"][day]["log_loss"]
        if not isclose(fsum(v for _, v in rows) / len(rows), ref, abs_tol=1e-12, rel_tol=0):
            raise ValueError("Daily loss difference mismatch")
        for group, delta in rows:
            counts[group] += 1
            contributions[group].append(delta / (dates * len(rows)))
    total = summary["comparisons"]["frequency"]["log_loss"]
    result = []
    for group in BANDS:
        if counts[group] != summary["slices"]["confidence"][group]["n"]:
            raise ValueError("Confidence counts differ")
        amount = fsum(contributions[group])
        share = amount / total if abs(total) > 1e-12 else None
        result.append((group, counts[group], amount, share))
    if not isclose(fsum(row[2] for row in result), total, abs_tol=1e-12, rel_tol=0):
        raise ValueError("Contributions do not reconcile")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", help="Optional full receipt ID copied from the original run")
    args = parser.parse_args(argv)
    try:
        run = report(ROOT)
        if args.receipt is not None and run.receipt_id != args.receipt:
            raise ValueError("Receipt ID differs from the original")
        rows = attribute(run.forecasts["rows"], run.outcomes["rows"], run.summary)
    except (OSError, StorageError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        print(f"STOP | {exc}")
        print("Preserve the existing files. Do not retry the experiment.")
        return 1
    print("READ ONLY | SYNTHETIC | Logistic minus frequency")
    print(f"RECEIPT | {run.receipt_id}")
    for name, n, value, share in rows:
        part = "undefined" if share is None else f"{share:+.2%}"
        print(f"{name} | Rows {n} | Contribution {value:+.9f} | Signed share {part}")
    print(f"PASS | Daily and total differences verified | Total {fsum(r[2] for r in rows):+.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
