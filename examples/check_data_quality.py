"""Break one synthetic panel in controlled ways and show why session dates matter."""

from collections.abc import Iterator

import numpy as np
import pandas as pd

from horizon_five.data.market import DEFAULT_UNIVERSE, generate_market
from horizon_five.data.synthetic import synthetic_sessions
from horizon_five.data.validation import PanelError, validate_panel


def corruptions(
    bars: pd.DataFrame, sessions: pd.DatetimeIndex
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Give each rule its own faulty copy so failures cannot mask one another."""
    key = (sessions[5], "BANK_A")
    yield "duplicate", pd.concat([bars, bars.loc[[key]]]).sort_index()
    yield "order", bars.iloc[::-1]
    yield "missing", bars.drop(index=key)
    yield "missing", bars.drop(index=sessions[5], level="date")
    yield "unexpected", bars.rename(index={"BANK_A": "BANK_X"}, level="symbol").sort_index()
    yield "schema", bars.assign(future_return=0.1)
    for rule, field, value in [
        ("nonfinite", "open", np.nan),
        ("price", "close", 0.0),
        ("range", "high", bars.at[key, "close"] / 2),
        ("volume", "volume", -1),
    ]:
        broken = bars.copy()
        broken.at[key, field] = value
        yield rule, broken


def main() -> None:
    sessions = synthetic_sessions(12)
    symbols = tuple(DEFAULT_UNIVERSE)
    bars = generate_market(12, seed=42).bars
    report = validate_panel(bars, sessions=sessions, symbols=symbols)
    print(
        f"SYNTHETIC | PASS | {report.rows} rows, "
        f"{report.sessions} sessions, {report.symbols} stocks"
    )
    rejected = 0
    for rule, broken in corruptions(bars, sessions):
        try:
            validate_panel(broken, sessions=sessions, symbols=symbols)
        except PanelError as exc:
            if exc.code != rule:
                raise
            rejected += 1
            print(f"REJECT {exc}")
        else:
            raise RuntimeError(f"Missed injected violation of {rule}")
    print(f"Corrupt panels rejected as expected: {rejected}")

    # Deliberately bypass the check to demonstrate what a positional shift would do.
    prices = bars.xs("BANK_A", level="symbol")["close"]
    damaged = prices.drop(sessions[5])
    print("\nBANK_A | first close to the fifth following session")
    print(
        f"Clean t+5     {sessions[5].date()}  {prices.loc[sessions[5]] / prices.iloc[0] - 1:+.2%}"
    )
    print(f"Naive row +5  {damaged.index[5].date()}  {damaged.iloc[5] / damaged.iloc[0] - 1:+.2%}")
    print("Correct outcome with t+5 missing: UNKNOWN")


if __name__ == "__main__":
    main()
