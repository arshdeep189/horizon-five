"""Offline share-unit exercise or explicit private corporate action check."""

import sys
from fractions import Fraction
from pathlib import Path

from check_data_boundary import main as check_paths
from check_upstox import _prompt

from horizon_five.data.action_feed import collect
from horizon_five.data.actions import bonus_factor, split_factor
from horizon_five.data.history import _check_pilot
from horizon_five.data.upstox import PilotError, fetch_pilot

ROOT = Path(__file__).resolve().parents[1] / "private" / "actions"


def exercise() -> None:
    split = split_factor(new_shares=2, old_shares=1)
    bonus = bonus_factor(extra_shares=1, held_shares=2)
    examples = (
        ("2-for-1 split", 510 * split / 1000 - 1, 2),
        ("1-for-2 bonus", 102 * bonus / 150 - 1, 2),
        ("Dividend excluded", Fraction(98, 100) - 1, -2),
    )
    for name, result, expected in examples:
        if result != Fraction(expected, 100):
            raise PilotError("Unexpected example return.")
        print(f"PASS | {name} | {result:+.0%} | Class {int(result > 0)}")
    print("OFFLINE | Illustrative inputs only | No files written")


def main() -> int:
    args = sys.argv[1:]
    if not args:
        exercise()
        return 0
    if args != ["--private"]:
        print("Use no arguments or --private alone. Never pass credentials here.")
        return 2
    try:
        if check_paths():
            return 1
        pilot = fetch_pilot()
        _check_pilot(pilot)
        print("PRIVATE | Upstox returns issuer history. Saving only January 2023 evidence.")
        match, extra = collect(pilot, _prompt(), root=ROOT)
    except PilotError as exc:
        print(f"FAIL | {exc}")
        return 1
    except (Exception, KeyboardInterrupt):
        print("FAIL | Private check interrupted or unavailable. No diagnostics shared.")
        return 1
    print("PASS | Three equity responses saved under private/actions")
    if match == "components":
        print("PASS | TCS date and both cash amounts match the NSE reference")
    elif match == "total only":
        print("REVIEW | TCS date and combined amount match. Components unconfirmed.")
    else:
        print("REVIEW | TCS reference missing or inconsistent")
    if extra:
        print("REVIEW | Additional January events need independent verification")
    print("HOLD | Coverage, price and volume basis unverified | No training")
    return int(match != "components" or extra)


if __name__ == "__main__":
    raise SystemExit(main())
