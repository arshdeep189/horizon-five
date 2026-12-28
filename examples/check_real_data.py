"""Phase 13B.1. Offline controls by default. Opt-in, local-only Upstox acquisition."""

import getpass
import sys
from pathlib import Path

import pandas as pd
from check_data_boundary import main as check_paths
from check_upstox import _prompt
from sync_pilot import SPEC as JANUARY_SPEC

from horizon_five.data.basis import CONTROLS, Evidence, fetch_control, inspect_pair, read_references
from horizon_five.data.calendar import sessions
from horizon_five.data.development import END, START, acquire, compare_january, replay
from horizon_five.data.history import _check_pilot
from horizon_five.data.readiness import assess_pilot, audited_head
from horizon_five.data.universe import WINDOW
from horizon_five.data.upstox import PilotError, fetch_pilot
from horizon_five.data.validation import OHLCV

PRIVATE = Path(__file__).resolve().parents[1] / "private"
HOLD = "HOLD | Units, action coverage, identities and vintage unresolved | No training"
MODES = (
    ["--audit"],
    ["--private"],
    ["--private", "--events"],
    ["--private", "--events", "--reference"],
)


def demo() -> None:
    """Check independent price and volume treatment on invented two-day examples."""
    for symbol, control in CONTROLS.items():
        factor = float(control.factor)
        raw = pd.DataFrame(
            [
                (200.0, 210.0, 190.0, 200.0, 10000),
                (200.0 / factor, 210.0 / factor, 190.0 / factor, 200.0 / factor, 12500),
            ],
            index=control.days(),
            columns=OHLCV,
        )
        changed = raw.copy()
        changed.iloc[0, :4] = raw.iloc[0, :4] / factor
        changed.iloc[0, 4] = int(10000 * factor)
        if symbol == "TCS":
            expected = Evidence("CASH_EVENT", "RAW_MATCH", "RAW_MATCH")
        else:
            expected = Evidence("CONTINUOUS", "RESTATED_MATCH", "RESTATED_MATCH")
        if inspect_pair(symbol, changed, raw) != expected:
            raise RuntimeError("Control check failed")
    days = sessions(START, END)
    print(f"SYNTHETIC | {len(days)} expected H1 sessions | Three invented controls passed")
    print("OFFLINE | No token, market files or network used")


def _private(args: list[str]) -> int:
    root = PRIVATE / "h1-2023"
    original = PRIVATE / "january-pilot"
    if check_paths() or any(p.is_symlink() or p.is_junction() for p in (PRIVATE, root, original)):
        print("STOP | Review Git or local storage paths.")
        return 1
    references = {}
    if "--reference" in args:
        try:
            references = read_references(PRIVATE / "raw-reference.csv")
        except Exception:
            print("STOP | Check private/raw-reference.csv against the documented schema.")
            return 1
    jan = None
    if original.exists():
        assess_pilot(original, JANUARY_SPEC)
        jan = audited_head(original)
    token = None
    if args == ["--audit"] or (root.exists() and any(root.iterdir())):
        state = replay(root)
        print("PASS | H1 archive replayed without refreshing candles")
    else:
        pilot = fetch_pilot()
        _check_pilot(pilot)
        print("PRIVATE | Saving three equities and Nifty 50 under private/h1-2023")
        token = _prompt()
        state = acquire(root, pilot, token=token)
        print("PASS | H1 archive saved and verified")
    days = state.benchmark.index
    print(
        f"PASS | {len(days)} sessions | {len(state.equities)} equity rows | {len(days)} index rows"
    )
    print(
        f"CALENDAR | First {WINDOW}-session window ends {days[WINDOW - 1].date()} | "
        f"{len(days) - WINDOW + 1 - 5} possible five-session endpoints per stock"
    )
    if jan is None:
        print("REVIEW | No original January archive for comparison")
    else:
        equity, index = compare_january(state, jan)
        print(
            ("REVIEW" if equity or index else "PASS")
            + f" | January differences | Equity rows {equity} | Index rows {index}"
        )
    if "--events" in args:
        print("PRIVATE | Additional PFC and HAL history probes in memory only")
        token = token or _prompt()
        for symbol, control in CONTROLS.items():
            if symbol == "TCS":
                pair = state.equities.xs(symbol, level="symbol").loc[control.days()]
            else:
                try:
                    pair = fetch_control(symbol, token=token)
                except PilotError:
                    print(f"REVIEW | {symbol} probe incomplete | H1 archive remains separate")
                    raise
            result = inspect_pair(symbol, pair, references.get(symbol))
            print(
                f"CHECK | {symbol} | Gap {result.gap} | OHLC {result.price} | "
                f"Volume {result.volume}"
            )
    print(HOLD)
    return 0


def main() -> int:
    args = sys.argv[1:]
    if not args:
        demo()
        return 0
    if args not in MODES:
        print("Use --audit or --private [--events [--reference]]. Never pass a token here.")
        return 2
    try:
        return _private(args)
    except PilotError as exc:
        print(f"STOP | {exc}")
    except (KeyboardInterrupt, EOFError, getpass.GetPassWarning):
        print("STOP | Hidden input cancelled or unavailable.")
    except Exception:
        print("FAIL | Check private archives, file access, calendar and connection locally.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
