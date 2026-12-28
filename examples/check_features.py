"""Offline example. Build X at the 60th session, then score its keys separately."""

from datetime import date, datetime, timedelta

import pandas as pd

from horizon_five.data.adjustments import Book
from horizon_five.data.calendar import IST, session_close, sessions
from horizon_five.data.market import BENCHMARK
from horizon_five.data.validation import OHLCV
from horizon_five.features import FEATURES, build_features
from horizon_five.targets import build_targets


def fixture() -> dict:
    """Two fictional equities with opposite trends and a flat synthetic benchmark."""
    days = sessions(date(2023, 1, 1), date(2023, 5, 31))[:65]
    symbols = ("FALL", "RISE")
    index = pd.MultiIndex.from_product([days, symbols], names=["date", "symbol"])
    rows = []
    for i in range(len(days)):
        for price in (200 - i, 100 + i):
            volume = 2_000_000 if i == 59 else 1_000_000
            rows.append((price, price + 1, price - 1, price, volume))
    bars = pd.DataFrame(rows, index=index, columns=OHLCV)
    bars.attrs.update(is_synthetic=True, price_basis="raw", volume_basis="raw")
    market = pd.Series(1000.0, index=days, name=BENCHMARK)
    market.attrs["is_synthetic"] = True
    known = datetime(2023, 1, 1, 12, tzinfo=IST)
    books = {
        s: Book("fixture", (s,), days[0].date(), days[-1].date(), known, (), complete=True)
        for s in symbols
    }
    ids = {s: pd.Series(f"id-{s}", index=days, name=s) for s in symbols}
    day = days[59].date()
    ready = session_close(day) + timedelta(minutes=15)
    return dict(
        bars=bars,
        benchmark=market,
        day=day,
        symbols=symbols,
        books=books,
        identities=ids,
        available_at=ready,
        benchmark_at=ready,
    )


def main() -> None:
    case = fixture()
    batch = build_features(**case)
    x = batch.values
    if x.shape != (2, 11) or tuple(x.columns) != FEATURES or not batch.audit.eq("READY").all():
        raise RuntimeError("Unexpected eligibility or feature schema")
    if not x.relative_volume_20.eq(2).all():
        raise RuntimeError("Incorrect volume baseline")
    print(f"PASS | {case['day']} | {len(x)} stocks | {x.shape[1]} features")
    print("PASS | Relative volume 2.00x | Prior 20 sessions")
    bars = case["bars"]
    times = pd.Series(
        [session_close(t.date()) + timedelta(minutes=15) for t, _ in bars.index], index=bars.index
    )

    def outcomes(raw):
        return build_targets(
            raw, forecasts=x.index, available_at=times, books=case["books"], as_of=times.iloc[-1]
        )

    original = outcomes(bars)
    changed = bars.copy()
    changed.iloc[-1, :4] = 50
    revised = outcomes(changed)
    pd.testing.assert_frame_equal(
        x, build_features(**(case | dict(bars=changed))).values, check_exact=True
    )
    if original.target.tolist() != [0, 1] or revised.target.tolist() != [0, 0]:
        raise RuntimeError("Expected only RISE to change class")
    print("PASS | RISE fifth close changed | Target 1 -> 0 | Earlier features identical")
    print("SYNTHETIC | No model fitted | Real-data training on hold")


if __name__ == "__main__":
    main()
