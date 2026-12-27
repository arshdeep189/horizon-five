"""Exercise the Phase 7 scoring contract entirely offline."""

from datetime import date, datetime, timedelta

import pandas as pd
from check_adjustments import example

from horizon_five.data.adjustments import Book
from horizon_five.data.calendar import IST, session_close, sessions
from horizon_five.data.validation import OHLCV
from horizon_five.targets import build_targets, training_mask


def _receipts(bars: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [session_close(d.date()) + timedelta(minutes=15) for d, _ in bars.index],
        index=bars.index,
    )


def main() -> None:
    bars, book = example()
    outcomes = build_targets(
        bars,
        forecasts=bars.index[:1],
        available_at=_receipts(bars),
        books={"DEMO": book},
        as_of=book.known_at,
    )
    first = outcomes.iloc[0]
    if first.target != 1 or first.forward_return != 0.02:
        raise RuntimeError("Unexpected split and bonus outcome")
    print("PASS | 20 Jan -> 30 Jan | Split + bonus | +2.00% | Class 1")

    days = sessions(date(2023, 1, 1), date(2023, 1, 31))
    symbols = ("FALL", "FLAT", "RISE")
    keys = pd.MultiIndex.from_product([days, symbols], names=["date", "symbol"])
    records = []
    for i in range(len(days)):
        for price in (150 - i, 100, 100 + i):
            records.append((price, price + 1, price - 1, price, 1000))
    raw = pd.DataFrame(records, index=keys, columns=OHLCV)
    raw.attrs.update(is_synthetic=True, price_basis="raw", volume_basis="raw")
    known = datetime(2023, 1, 1, 9, tzinfo=IST)
    books = {
        s: Book("fixture", (s,), days[0].date(), days[-1].date(), known, (), complete=True)
        for s in symbols
    }
    clock = datetime(2023, 1, 31, 18, tzinfo=IST)
    result = build_targets(
        raw, forecasts=keys, available_at=_receipts(raw), books=books, as_of=clock
    )
    if result.target.iloc[:3].tolist() != [0, 0, 1]:
        raise RuntimeError("Unexpected direction")
    scored = result.target.notna().sum()
    pending = result.status.eq("PENDING").sum()
    print(f"PASS | Loss 0 | Tie 0 | Gain 1 | {scored} scored | {pending} pending")
    boundary = date(2023, 1, 20)
    mask = training_mask(result, boundary=boundary, fit_at=datetime(2023, 1, 20, 8, tzinfo=IST))
    prior = result.index.get_level_values("date") < pd.Timestamp(boundary)
    overlapping = (prior & result.label_end.ge(pd.Timestamp(boundary))).sum()
    if (scored, pending, mask.sum(), overlapping) != (48, 15, 27, 15):
        raise RuntimeError("Unexpected coverage or boundary")
    print(f"PASS | Before 20 Jan | {mask.sum()} trainable | {overlapping} overlapping rows purged")

    gap = raw.drop(index=(pd.Timestamp("2023-01-30"), "RISE"))
    audit = build_targets(
        gap, forecasts=keys, available_at=_receipts(gap), books=books, as_of=clock
    )
    row = audit.loc[(pd.Timestamp("2023-01-20"), "RISE")]
    if row.status != "MISSING_ENDPOINT" or pd.notna(row.target) or not audit.index.equals(keys):
        raise RuntimeError("Missing close incorrectly scored or forecast dropped")
    print(f"PASS | Missing fifth close | Target unknown | All {len(audit)} forecast keys retained")
    print("SYNTHETIC | No model fitted | Real-data training on hold")


if __name__ == "__main__":
    main()
