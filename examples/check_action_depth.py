"""Read-only TCS date audit. No event values, price requests or receipt writes."""

import sys

import requests
from check_upstox import _prompt

from horizon_five.data.action_feed import _date, _request, _rows
from horizon_five.data.history import _EQUITY_KEYS, END, START
from horizon_five.data.upstox import PilotError, validate_token


def diagnose(payload: object) -> list[str]:
    """Classify scope without exposing exact dates, amounts, counts or raw text."""
    rows = _rows(payload)
    if not rows:
        return ["EMPTY_RESPONSE"]
    flags = set()
    for row in rows:
        try:
            effective = _date(row["expiry_date"])
        except (KeyError, TypeError, ValueError):
            flags.add("UNKNOWN_EXPIRY")
            effective = None
        if effective is not None:
            if effective < START:
                flags.add("BEFORE_JANUARY")
            elif effective <= END:
                flags.add("JANUARY_EXPIRY")
            else:
                flags.add("AFTER_JANUARY")
        details = row.get("event_details") if isinstance(row, dict) else None
        if not isinstance(details, list):
            flags.add("EX_CHECK_INCOMPLETE")
            continue
        seen = False
        for detail in details:
            try:
                label = " ".join(detail["name"].lower().replace("-", " ").split())
                if label.startswith("ex ") and label.endswith("date"):
                    ex = _date(detail["value"])
                    seen = True
                    if START <= ex <= END:
                        flags.add("JANUARY_EX")
                        if effective is not None and not START <= effective <= END:
                            flags.add("FILTER_CONFLICT")
                        elif effective != ex:
                            flags.add("DATE_DISAGREEMENT")
            except (KeyError, TypeError, AttributeError, ValueError):
                flags.add("EX_CHECK_INCOMPLETE")
        if not seen:
            flags.add("EX_CHECK_INCOMPLETE")
    return sorted(flags)


def main() -> int:
    if sys.argv[1:] != ["--private"]:
        print("Use --private alone. Enter the token only at the hidden prompt.")
        return 2
    try:
        token = _prompt()
        validate_token(token)
        isin = _EQUITY_KEYS["TCS"].split("|")[1]
        with requests.Session() as session:
            flags = diagnose(_request(session, isin, token))
    except PilotError as exc:
        print(f"FAIL | {exc}")
        return 1
    except (Exception, KeyboardInterrupt):
        print("FAIL | Date audit unavailable")
        return 1
    print("TCS | January 2023 | " + " | ".join(flags))
    print("HOLD | Completeness unverified | No receipt written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
