"""The shared Phase 9 development fixture. No provider or held-out simulation inputs."""

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta

import pandas as pd

from horizon_five.data.adjustments import Book
from horizon_five.data.calendar import IST, session_close, sessions
from horizon_five.data.market import generate_market
from horizon_five.data.universe import WINDOW
from horizon_five.features import FeatureBatch, build_features
from horizon_five.walk_forward import expanding_plan

DAYS = sessions(date(2023, 1, 1), date(2023, 12, 31))[: WINDOW - 1 + 105]
SYMBOLS = ("ALPHA", "BETA")
PLANS = expanding_plan(DAYS[WINDOW - 1].date(), initial=30, calibration=15, evaluation=15, folds=4)
SEED = 42


def receipt(day: date) -> datetime:
    """Synthetic convention for finalized observations, including the market close."""
    return session_close(day) + timedelta(minutes=15)


@dataclass(frozen=True, slots=True)
class History:
    """One as-of request. No labels, trained object or future bars are required."""

    day: date
    bars: pd.DataFrame
    benchmark: pd.Series
    identities: dict[str, pd.Series]
    books: dict[str, Book]
    available_at: datetime
    benchmark_at: datetime

    def features(self) -> FeatureBatch:
        """Use exactly the same Phase 8 transformations as the study."""
        return build_features(
            self.bars,
            self.benchmark,
            day=self.day,
            symbols=SYMBOLS,
            identities=self.identities,
            books=self.books,
            available_at=self.available_at,
            benchmark_at=self.benchmark_at,
        )


@dataclass(frozen=True, slots=True)
class Pilot:
    """Offline synthetic data source. Clip observations before passing them to inference."""

    bars: pd.DataFrame
    benchmark: pd.Series
    identities: dict[str, pd.Series]
    books: dict[str, Book]

    def history(self, day: date) -> History:
        """Cut off both stock and market inputs at the signal close."""
        stamp = pd.Timestamp(day)
        days = DAYS[DAYS <= stamp][-WINDOW:]
        known = receipt(day)
        return History(
            day,
            self.bars.loc[days[0] : stamp].copy(),
            self.benchmark.loc[days[0] : stamp].copy(),
            {s: v.loc[days[0] : stamp].copy() for s, v in self.identities.items()},
            {s: replace(b, end=min(day, b.end)) for s, b in self.books.items()},
            known,
            known,
        )


def development_pilot() -> Pilot:
    """Generate exactly the two fictional stocks and 164 steps used in Phase 9."""
    market = generate_market(len(DAYS), seed=SEED, universe={"ALPHA": "ONE", "BETA": "TWO"})
    stocks = market.bars
    stocks.index = stocks.index.set_levels(DAYS, level="date")
    stocks["volume"] *= 30
    stocks.attrs.update(price_basis="raw", volume_basis="raw")
    market.benchmark.index = DAYS
    known = datetime(2023, 1, 1, 12, tzinfo=IST)
    books = {
        s: Book("walk-demo", (s,), DAYS[0].date(), DAYS[-1].date(), known, (), True)
        for s in SYMBOLS
    }
    ids = {s: pd.Series(f"fixture-{s}", index=DAYS, name=s) for s in SYMBOLS}
    return Pilot(stocks, market.benchmark, ids, books)
