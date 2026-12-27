"""Two share changes across five exchange sessions. No network or private files."""

from datetime import date, datetime

import numpy as np
import pandas as pd

from horizon_five.data.adjustments import Action, Book, adjust_history
from horizon_five.data.calendar import IST, audit_sessions, fifth_session, sessions
from horizon_five.data.validation import OHLCV


def example() -> tuple[pd.DataFrame, Book]:
    """Construct fictional prices and raw share counts on the January pilot clock."""
    first, last = date(2023, 1, 20), date(2023, 1, 30)
    days = sessions(first, last)
    index = pd.MultiIndex.from_product([days, ["DEMO"]], names=["date", "symbol"])
    prices = [300, 306, 153, 150, 100, 102]
    bars = pd.DataFrame([(x, x + 1, x - 1, x, 100) for x in prices], index=index, columns=OHLCV)
    bars.attrs.update(is_synthetic=True, price_basis="raw", volume_basis="raw")
    known = datetime(2023, 1, 19, 17, tzinfo=IST)
    book = Book(
        "demo-v1",
        ("DEMO",),
        first,
        last,
        datetime(2023, 1, 30, 18, tzinfo=IST),
        (
            Action("DEMO", date(2023, 1, 24), known, "split", 2, 1),
            Action("DEMO", date(2023, 1, 27), known, "bonus", 1, 2),
        ),
        complete=True,
    )
    return bars, book


def main() -> None:
    bars, book = example()
    result = adjust_history(
        bars, start=book.start, through=book.end, available_at=book.known_at, book=book
    )
    if fifth_session(book.start) != book.end:
        raise RuntimeError("Unexpected calendar endpoint")
    print("PASS | 20 Jan 2023 + 5 NSE sessions = 30 Jan 2023")
    np.testing.assert_allclose(result.close, [100, 102, 102, 100, 100, 102])
    np.testing.assert_allclose(result.volume, [300, 300, 150, 150, 100, 100])
    np.testing.assert_allclose(result.close * result.volume, bars.close * bars.volume)
    print("PASS | Split x bonus = 3 | First close 300 -> 100 | Volume 100 -> 300")
    for name, series in (("Raw", bars.close), ("Comparable", result.close)):
        print(f"{name} return | {series.iloc[-1] / series.iloc[0] - 1:+.2%}")
    observed = bars.index.get_level_values("date")[:-1].append(pd.DatetimeIndex(["2023-01-31"]))
    report = audit_sessions(observed, start=book.start, end=date(2023, 1, 31))
    if report.missing != (fifth_session(book.start),):
        raise RuntimeError("Missing fifth close went undetected")
    print("PASS | Missing 30 Jan close | Outcome unknown despite 31 Jan bar")
    print("HOLD | Synthetic exercise only | Real-data training blocked")


if __name__ == "__main__":
    main()
