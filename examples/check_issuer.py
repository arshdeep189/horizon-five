"""Private issuer comparisons against the existing H1 pilot. Offline by default."""

import getpass
import sys
import warnings
from pathlib import Path

import pandas as pd
import requests
from check_data_boundary import main as check_paths
from check_upstox import _prompt

from horizon_five.data.action_review import fetch_review
from horizon_five.data.development import replay
from horizon_five.data.history import january_sessions
from horizon_five.data.issuer import (
    PROBES,
    Comparison,
    Reference,
    compare_month,
    fetch_january_probe,
    parse_line,
)
from horizon_five.data.upstox import PILOT_SYMBOLS, PilotError, validate_token

ROOT = Path(__file__).resolve().parents[1] / "private" / "h1-2023"
HOLD = "HOLD | Incomplete daily evidence and historical availability | No expansion or training"


def demo() -> None:
    """Five invented month summaries, including a restated bonus and split."""
    refs = parse_line(
        "2023-01 | TCS 100 100 2100 | ICICIBANK 100 100 2100 | RELIANCE 110 90 2100 "
        "| PFC 137.50 112.50 125 | HAL 220 180"
    )
    days = january_sessions()
    for symbol, ref in refs.items():
        index = pd.MultiIndex.from_product([days, [symbol]], names=["date", "symbol"])
        frame = pd.DataFrame(dict(open=100, high=110, low=90, close=100, volume=100), index=index)
        expected = (
            Comparison("FACTOR_MATCH", "NO_REFERENCE", "NOT_RULED_OUT")
            if symbol in PROBES
            else Comparison("REPORT_MATCH", "TOTAL_MATCH", "NOT_TESTED")
        )
        if compare_month(frame, ref) != expected:
            raise RuntimeError("Issuer comparison failed")
    print("SYNTHETIC | Five fictional January comparisons passed | Offline")


def _read_line() -> str:
    if not sys.stdin.isatty():
        raise PilotError("Use a local interactive terminal.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        return getpass.getpass("Paste January issuer line starting 2023-01 (hidden): ")


def _show(symbol: str, result: Comparison) -> None:
    extra = ""
    if symbol in PROBES:
        extra = f" | Exact unrounded volume factor {result.exact_scale}"
    print(f"JAN | {symbol} | Price {result.price} | Volume {result.volume}{extra}")


def _probes(refs: dict[str, Reference]) -> int:
    print("PRIVATE | Two January price probes and three issuer action histories | No writes")
    token = _prompt()
    validate_token(token)
    failed = False
    for symbol in PROBES:
        try:
            frame = fetch_january_probe(symbol, token=token)
            _show(symbol, compare_month(frame, refs[symbol]))
        except PilotError as exc:
            print(f"REVIEW | {symbol} | Probe incomplete | {exc}")
            failed = True
    with requests.Session() as session:
        for symbol in PILOT_SYMBOLS:
            try:
                print(f"ACTIONS | {symbol} | {fetch_review(session, symbol, token=token)}")
            except PilotError as exc:
                print(f"REVIEW | {symbol} | Action check incomplete | {exc}")
                failed = True
    return int(failed)


def main() -> int:
    args = sys.argv[1:]
    if not args:
        demo()
        return 0
    if args not in (["--private"], ["--private", "--probes"]):
        print("Use --private [--probes]. Supply no other arguments.")
        return 2
    try:
        if check_paths():
            return 1
        state = replay(ROOT)
        print("PASS | Local H1 archive verified | Read-only")
        try:
            refs = parse_line(_read_line())
        except ValueError:
            print("STOP | Check the month, issuer labels and fields.")
            return 1
        live = "--probes" in args
        if live and not all(symbol in refs for symbol in PROBES):
            print("STOP | Include PFC and HAL for --probes.")
            return 1
        panel = state.equities
        january = panel.loc[panel.index.get_level_values("date").month == 1]
        for symbol in PILOT_SYMBOLS:
            frame = january.xs(symbol, level="symbol", drop_level=False)
            _show(symbol, compare_month(frame, refs[symbol]))
        status = _probes(refs) if live else 0
        print(HOLD)
        return status
    except (KeyboardInterrupt, EOFError, getpass.GetPassWarning):
        print("STOP | Hidden input unavailable or cancelled.")
    except PilotError as exc:
        print(f"STOP | {exc}")
    except Exception:
        print("STOP | Check the H1 archive and local environment.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
