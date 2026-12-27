"""Explain the latest local January receipt using fixed diagnostic codes only."""

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from horizon_five.data.action_feed import _encode
from horizon_five.data.actions import Event, check_tcs

ROOT = Path(__file__).resolve().parents[1] / "private" / "actions"


def load_receipt(path: Path) -> tuple[datetime, tuple[Event, ...]]:
    if path.is_symlink() or not path.is_file():
        raise ValueError
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != path.stem:
        raise ValueError
    receipt = json.loads(raw)
    content = receipt["content"]
    stock = content["securities"]["TCS"]
    observed = datetime.fromisoformat(receipt["observed_at"])
    if (
        observed.tzinfo != UTC
        or sha256(_encode(content)).hexdigest() != receipt["content_sha256"]
        or content["schema"] != "january-actions-v1"
        or content["filter"] != ["2023-01-01", "2023-01-31"]
        or stock["isin"] != "INE467B01029"
        or receipt["reference"] != "NSE/FAOP/55205"
        or not isinstance(stock["events"], list)
    ):
        raise ValueError
    events = tuple(
        Event(
            row["kind"],
            date.fromisoformat(row["effective"]),
            date.fromisoformat(row["announced"]) if row["announced"] else None,
            date.fromisoformat(row["record"]) if row["record"] else None,
            row["explicit_ex"],
            Decimal(row["cash"]) if row["cash"] is not None else None,
            row["reported_ratio"],
        )
        for row in stock["events"]
    )
    if check_tcs(events) != receipt["tcs_match"]:
        raise ValueError
    return observed, events


def explain(events: tuple[Event, ...]) -> list[str]:
    if not events:
        return ["NO_JANUARY_ROWS"]
    reasons = []
    divs = [e for e in events if e.kind == "dividend"]
    if len(divs) != len(events):
        reasons.append("OTHER_ACTION_PRESENT")
    if not divs:
        return [*reasons, "NO_DIVIDEND"]
    if any(e.effective != date(2023, 1, 16) for e in divs):
        reasons.append("EFFECTIVE_DATE_MISMATCH")
    if any(e.record not in (None, date(2023, 1, 17)) for e in divs):
        reasons.append("RECORD_DATE_MISMATCH")
    if any(e.announced not in (None, date(2023, 1, 9)) for e in divs):
        reasons.append("ANNOUNCEMENT_DATE_MISMATCH")
    if any(e.reported_ratio is not None for e in divs):
        reasons.append("UNEXPECTED_RATIO")
    amounts = [e.cash for e in divs]
    if len(set(amounts)) != len(amounts):
        reasons.append("REPEATED_AMOUNT")
    if amounts == [75]:
        reasons.append("TOTAL_ONLY")
    elif amounts in ([8], [67]):
        reasons.append("ONE_COMPONENT_ONLY")
    elif 8 in amounts and 67 in amounts:
        reasons.append("BOTH_COMPONENTS" if len(amounts) == 2 else "EXTRA_PAYMENTS")
    else:
        reasons.append("CASH_MISMATCH")
    return reasons


def main() -> int:
    try:
        if any(p.is_symlink() or p.is_junction() for p in (ROOT.parent, ROOT)):
            raise ValueError
        receipts = [load_receipt(p) for p in ROOT.glob("*.json")]
        if not receipts:
            print("FAIL | No saved receipts in private/actions")
            return 1
        stamp, events = max(receipts, key=lambda x: x[0])
        if sum(t == stamp for t, _ in receipts) != 1:
            raise ValueError
        reasons = explain(events)
    except Exception:
        print("FAIL | Check receipt integrity, schema or timestamp locally")
        return 1
    print("PASS | Receipt checksums and stored comparison verified")
    print("TCS | Latest receipt | " + " | ".join(reasons))
    print("HOLD | Diagnostic only | No changes or training")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
