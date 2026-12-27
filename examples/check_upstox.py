"""Run a local mapping check or explicitly opt in to one read-only API request."""

import getpass
import sys
import warnings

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
    if sys.argv[1:] not in (["--directory"], ["--live"]):
        print("Use --directory or --live alone. Never supply a token on the command line.")
        return 2
    try:
        pilot = fetch_pilot()
        print(f"PASS | NSE EQ | {', '.join(PILOT_SYMBOLS)}")
        print("PASS | Separate benchmark | Nifty 50")
        if sys.argv[1] == "--live":
            check_quote_access(pilot, token=_prompt())
            print("PASS | Quote access | 4/4 instrument keys matched")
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
