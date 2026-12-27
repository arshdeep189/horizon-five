"""Run a local mapping check or explicitly opt in to one read-only API request."""

import getpass
import sys
import warnings
from time import perf_counter

from horizon_five.data.history import END, START, SYMBOLS, TcsPilotProvider
from horizon_five.data.upstox import PILOT_SYMBOLS, PilotError, check_quote_access, fetch_pilot


def _prompt() -> str:
    if not sys.stdin.isatty():
        raise PilotError("Run live mode from an interactive terminal.")
    with warnings.catch_warnings():
        # Do not let getpass fall back to an echoed prompt.
        warnings.simplefilter("error", getpass.GetPassWarning)
        return getpass.getpass("Upstox Analytics Token (hidden): ")


def main() -> int:
    # Reject extra input without echoing an accidentally supplied secret.
    if sys.argv[1:] not in (["--directory"], ["--live"], ["--history"]):
        print("Use --directory, --live or --history alone. Never pass a token as an argument.")
        return 2
    try:
        before = perf_counter()
        pilot = fetch_pilot()
        directory_seconds = perf_counter() - before
        print(f"PASS | NSE EQ | {', '.join(PILOT_SYMBOLS)}")
        print("PASS | Separate benchmark | Nifty 50")
        if sys.argv[1] == "--live":
            check_quote_access(pilot, token=_prompt())
            print("PASS | Quote access | 4/4 instrument keys matched")
        elif sys.argv[1] == "--history":
            print(f"Directory check took {directory_seconds:.2f}s")
            provider = TcsPilotProvider(pilot, _prompt)
            bars = provider.fetch(symbols=SYMBOLS, start=START, end=END)
            meta = bars.attrs
            print(
                f"PASS | TCS | January 2023 | {len(bars)}/{meta['expected_sessions']} sessions"
                f" | History fetch {meta['fetch_seconds']:.2f}s"
            )
            if meta["zero_volume_rows"]:
                print("REVIEW | Zero volume detected. Investigate before proceeding.")
                return 1
            print("PASS | No zero-volume rows")
            print("HOLD | Price and volume basis unverified | No training or storage")
    except PilotError as exc:
        print(f"FAIL | {exc}")
        return 1
    except (EOFError, KeyboardInterrupt, OSError, getpass.GetPassWarning):
        print("STOP | Hidden input unavailable or cancelled.")
        return 1
    except Exception:
        print("FAIL | Unexpected pilot error. No provider details printed.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
