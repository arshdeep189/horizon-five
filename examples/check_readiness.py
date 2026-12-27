"""Offline universe checks. The optional private mode only replays existing files."""

import sys
from datetime import date

import pandas as pd
from check_data_boundary import main as check_paths
from sync_pilot import ROOT, SPEC

from horizon_five.data.adjustments import Book
from horizon_five.data.calendar import forecast_cutoff, sessions
from horizon_five.data.history import january_sessions
from horizon_five.data.readiness import assess_pilot
from horizon_five.data.universe import CANDIDATES, GROUPS, POLICY_ID, WINDOW, screen_synthetic
from horizon_five.data.validation import OHLCV


def exercise() -> None:
    """Contrast exact threshold, a one-day spike, a gap and an identifier break."""
    days = sessions(date(2023, 1, 1), date(2023, 5, 31))[:WINDOW]
    first, day = days[0].date(), days[-1].date()
    stamp = forecast_cutoff(day)
    expected = {
        "COMET": "ELIGIBLE",
        "FLASH": "LOW_LIQUIDITY",
        "GAP": "PANEL_MISSING",
        "RENAME": "IDENTITY_CHANGE",
    }
    idx = pd.MultiIndex.from_product([days, list(expected)], names=["date", "symbol"])
    bars = pd.DataFrame([(100, 101, 99, 100, 1_000_000)] * len(idx), index=idx, columns=OHLCV)
    bars.loc[(slice(None), "FLASH"), "volume"] = 900_000
    bars.loc[(days[-1], "FLASH"), "volume"] = 100_000_000
    bars = bars.drop(index=(days[-2], "GAP"))
    bars.attrs.update(is_synthetic=True, price_basis="raw", volume_basis="raw")
    for symbol, want in expected.items():
        ids = pd.Series(f"fictional-{symbol}", index=days, name=symbol)
        if symbol == "RENAME":
            ids.iloc[-1] = "new-id"
        book = Book("demo-v1", (symbol,), first, day, stamp, (), complete=True)
        decision = screen_synthetic(
            bars, symbol=symbol, day=day, identities=ids, available_at=stamp, book=book
        )
        if (decision.reasons or (decision.status,)) != (want,):
            raise RuntimeError("Unexpected synthetic eligibility")
        reason = " | ".join(decision.reasons)
        print(f"SYNTHETIC | {symbol} | {decision.status}" + (f" | {reason}" if reason else ""))


def main() -> int:
    args = sys.argv[1:]
    if args not in ([], ["--private"]):
        print("Use no arguments or --private alone. No token needed.")
        return 2
    print(f"PLAN | {len(CANDIDATES)} candidates | {len(GROUPS)} groups | {POLICY_ID[:12]}")
    if not args:
        exercise()
    else:
        if check_paths():
            return 1
        try:
            decisions = assess_pilot(ROOT, SPEC)
        except Exception:
            print("FAIL | Check January archive, checksums, scope and unique snapshot head")
            return 1
        print("PASS | January pilot replay | Equity and index dates match")
        for decision in decisions:
            print(f"{decision.status} | {decision.symbol} | " + " | ".join(decision.reasons))
        print(
            f"HOLD | January has {len(january_sessions())} of {WINDOW} required sessions"
            " | Liquidity unscored"
        )
    print("HOLD | No real-data training")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
