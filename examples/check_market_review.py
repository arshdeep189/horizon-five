"""Phase 16H. Offline coverage only. No acquisition, outcomes, models or exports."""

import sys
from pathlib import Path

import pandas as pd
from check_data_boundary import main as check_paths

from horizon_five.data.calendar import sessions
from horizon_five.data.development import END, START, replay
from horizon_five.data.history import _EQUITY_KEYS
from horizon_five.data.market_review import (
    HEADER,
    Comparison,
    compare_request,
    pilot_scope,
    reconcile,
)
from horizon_five.data.universe import CANDIDATES, WINDOW
from horizon_five.data.upstox import PILOT_SYMBOLS
from horizon_five.data.validation import OHLCV

PRIVATE = Path(__file__).resolve().parents[1] / "private"
HOLD = "HOLD | No NSE training or P4 forecasts | Public demo stays synthetic"


def _demo() -> None:
    """Invent all values. Contrast a gap with a last-day volume or close difference."""
    days = sessions(START, END)
    index = pd.MultiIndex.from_product([days, sorted(PILOT_SYMBOLS)], names=["date", "symbol"])
    bars = pd.DataFrame(
        dict(zip(OHLCV, [100.0, 105.0, 95.0, 100.0, 12345], strict=True)), index=index
    )
    lines = [",".join(HEADER)]
    for day, symbol in index:
        if day == days[0] and symbol == "TCS":
            continue
        isin = _EQUITY_KEYS[symbol].split("|")[1]
        volume = 12346 if day == days[-1] and symbol == "ICICIBANK" else 12345
        price = 101 if day == days[-1] and symbol == "RELIANCE" else 100
        lines.append(f"{day.date()},{symbol},{isin},100,105,95,{price},{volume},fictional")
    if reconcile(bars, lines) != (
        Comparison("TCS", 1, 0, 0, 0, 121, 57),
        Comparison("ICICIBANK", 0, 0, 1, 0, 121, 58),
        Comparison("RELIANCE", 0, 1, 0, 0, 121, 57),
    ):
        raise RuntimeError("Fictional comparison changed")
    print("SYNTHETIC | Gap, volume and close cases verified | Windows 57, 58, 57")
    print("OFFLINE | No private files, provider requests or sealed evaluation")


def _private(reference: bool) -> int:
    """Only the fixed H1 head and an explicitly requested local comparison are in scope."""
    if check_paths():
        return 1
    try:
        state = replay(PRIVATE / "h1-2023")
    except Exception:
        print("STOP | H1 archive missing or failed verification. No new data requested.")
        return 1
    print(
        f"LOCAL | H1 archive verified | Equity rows {len(state.equities)}"
        f" | Index rows {len(state.benchmark)}"
    )
    if not reference:
        print("LOCAL | No external reference requested")
        return 0
    try:
        path = PRIVATE / "h1-reference.csv"
        if (
            path.is_symlink()
            or path.is_junction()
            or not path.is_file()
            or path.stat().st_size > 256 * 1024
        ):
            raise ValueError("Invalid path")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reports = reconcile(state.equities, stream)
    except Exception:
        print("STOP | Check private/h1-reference.csv against docs/market-review.md.")
        return 1
    for row in reports:
        print(
            f"LOCAL | {row.symbol} | Agree {row.agree} | Missing {row.missing}"
            f" | Price only {row.price_only} | Volume only {row.volume_only}"
            f" | Both differ {row.both} | Windows {row.windows}"
        )
    print("LOCAL | Reference identity and rights require independent verification")
    return 0


def main(args: list[str]) -> int:
    """Return a failure code for invalid inputs or a request that differs from the policy."""
    if len(args) == 2 and args[0] == "--symbols":
        try:
            changes = compare_request(args[1])
        except ValueError:
            print("STOP | Supply distinct comma-separated equity symbols")
            return 1
        if changes.missing or changes.unexpected:
            print(
                f"REVIEW | Missing {', '.join(changes.missing) or 'none'}"
                f" | Unexpected count {len(changes.unexpected)}"
            )
            return 1
        print(f"PASS | {len(CANDIDATES)} request names match | Dated identities unverified")
        return 0
    if args not in ([], ["--private"], ["--private", "--reference"]):
        print("Usage: check_market_review.py [--symbols LIST | --private [--reference]]")
        return 2

    scope = pilot_scope()
    print(f"REQUEST | Development 2014-2023 | {', '.join(CANDIDATES)} | Separate NIFTY 50 price")
    print(
        f"CALENDAR | H1 2023 | {scope.sessions} sessions | Lookback {WINDOW}"
        f" | Signals {scope.first_signal} to {scope.last_signal}"
    )
    print(
        f"CEILING | {scope.windows_per_stock} per stock"
        f" | {len(PILOT_SYMBOLS) * scope.windows_per_stock} across pilot | No labels computed"
    )
    if not args:
        _demo()
    elif _private("--reference" in args):
        return 1
    print("REVIEW | Daily units, actions, dated IDs, benchmark and availability unresolved")
    print(HOLD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
