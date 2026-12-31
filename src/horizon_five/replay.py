"""Project an immutable, synthetic Phase 15 replay onto a single decision date."""

from dataclasses import dataclass
from datetime import date, datetime
from fractions import Fraction
from hashlib import sha256
from json import loads
from pathlib import Path
from typing import NamedTuple

from horizon_five.data.calendar import fifth_session, forecast_cutoff

RELEASE = "5c0e67312498b644f27eb08747ff4239e3bb84cebc8c43f7494053fa717346c7"
STOCKS = ("ALPHA", "BETA")
WINDOWS = (20, 40, 60)


def read_release(docs: Path) -> dict:
    """Only the reviewed projection is admissible. Normalize Git's Windows newlines."""
    path = docs / "forecast-replay.json"
    if any(p.is_symlink() or p.is_junction() for p in (docs, path)) or not path.is_file():
        raise ValueError("Missing local replay")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != RELEASE:
        raise ValueError("Unexpected replay content")
    return loads(raw)


class Price(NamedTuple):
    day: date
    close: float


@dataclass(frozen=True, slots=True)
class Signal:
    day: date
    fold: int
    probability: float
    snapshot: str
    endpoint: date
    excluded: bool

    @property
    def up(self) -> bool:
        return self.probability >= 0.50


@dataclass(frozen=True, slots=True)
class Previous:
    signal: Signal
    change: float | None

    @property
    def status(self) -> str:
        if self.signal.excluded:
            return "Excluded"
        if self.change is None:
            return "Pending"
        return "Match" if (self.change > 0) == self.signal.up else "Miss"


@dataclass(frozen=True, slots=True)
class Frame:
    """The only chart and history inputs. Keep revealed prices in a separate series."""

    symbol: str
    signal: Signal
    cutoff: datetime
    prices: tuple[Price, ...]
    revealed: tuple[Price, ...]
    prior: tuple[Previous, ...]
    model: dict
    generated_at: str

    @property
    def change(self) -> float | None:
        if not self.revealed:
            return None
        return _return(self.prices[-1].close, self.revealed[-1].close)


def _return(start: float, end: float) -> float:
    # The seed-42 pilot has an empty action book. Use unrounded prices, including ties.
    return float(Fraction(end) / Fraction(start) - 1)


def schedule(data: dict, symbol: str) -> tuple[Signal, ...]:
    """Build the selectable forecast schedule independently of any outcomes."""
    if symbol not in STOCKS:
        raise ValueError("Unknown fictional stock")
    signals = []
    for stamp, ticker, fold, probability, snapshot in data["forecasts"]:
        if ticker != symbol:
            continue
        day = date.fromisoformat(stamp)
        endpoint = fifth_session(day)
        stop = date.fromisoformat(data["models"][fold - 1]["valid_signals"][1])
        signals.append(Signal(day, fold, probability, snapshot, endpoint, endpoint >= stop))
    return tuple(signals)


def project(data: dict, symbol: str, day: date, *, window: int = 60, reveal: bool = False) -> Frame:
    """Show earlier records as of t. Even a reveal changes only the current result."""
    if window not in WINDOWS or type(window) is not int or type(reveal) is not bool:
        raise ValueError("Invalid replay controls")
    signals = schedule(data, symbol)
    idx = tuple(s.day for s in signals).index(day)
    selected = signals[idx]
    pos = data["sessions"].index(day.isoformat())
    stamps = data["sessions"][: pos + 1]
    closes = data["close"][symbol][: pos + 1]
    known = dict(zip(map(date.fromisoformat, stamps), closes, strict=True))
    history = []
    for earlier in signals[:idx]:
        change = None
        if not earlier.excluded and earlier.endpoint <= day:
            change = _return(known[earlier.day], known[earlier.endpoint])
        history.append(Previous(earlier, change))
    later = ()
    if reveal and not selected.excluded:
        later = tuple(
            Price(date.fromisoformat(data["sessions"][i]), data["close"][symbol][i])
            for i in range(pos + 1, pos + 6)
        )
    return Frame(
        symbol,
        selected,
        forecast_cutoff(day),
        tuple(Price(d, known[d]) for d in list(known)[-window:]),
        later,
        tuple(reversed(history)),
        data["models"][selected.fold - 1].copy(),
        data["generated_at"],
    )
