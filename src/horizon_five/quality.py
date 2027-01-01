"""Check the public seed-42 input panel and run isolated endpoint diagnostics."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from horizon_five.data.calendar import CALENDAR_ID, sessions
from horizon_five.data.validation import PanelError, validate_panel
from horizon_five.replay import RELEASE, STOCKS, Signal, read_release, schedule
from horizon_five.research import _reviewed, read_development

PANEL = "abba367f3dfc661375fd49e7b2b5c3263fdba2d1bbbd901625591db46fcc74ad"
DAYS = sessions(date(2023, 1, 1), date(2023, 8, 30))
CASES = (
    "Original data",
    "Missing stock bar",
    "Missing equity session",
    "Duplicate replaces a bar",
    "High below close",
    "Zero volume",
)


@dataclass(frozen=True, slots=True)
class Release:
    bars: pd.DataFrame
    benchmark: pd.Series
    signals: dict[str, tuple[Signal, ...]]
    models: tuple[dict, ...]
    revision: str


@dataclass(frozen=True, slots=True)
class Audit:
    stock: str
    case: str
    signal: Signal
    timeline: tuple[tuple[date, str], ...]
    rows: int
    distinct: int
    missing: int
    duplicates: int
    invalid_ranges: int
    zero_volume: int
    rule: str

    @property
    def status(self) -> str:
        if self.rule != "valid":
            return "Rejected"
        return "Review" if self.zero_volume else "Passed"


def load_release(docs: Path) -> Release:
    """Require the original files, a separate session clock and matching scored counts."""
    data = _reviewed(docs, "quality-panel.json", PANEL)
    replay = read_release(docs)
    counts = read_development(docs)["panels"]
    if (
        data["replay"] != RELEASE
        or data["calendar"] != CALENDAR_ID
        or data["scope"] != replay["scope"]
        or data["seed"] != replay["seed"]
        or data["volume_multiplier"] != 30
        or list(DAYS.strftime("%Y-%m-%d")) != replay["sessions"]
    ):
        raise ValueError("Different replay source or calendar")
    frame = pd.DataFrame(data["equities"], columns=data["columns"])
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d").astype(DAYS.dtype)
    bars = frame.set_index(["date", "symbol"])
    summary = validate_panel(bars, sessions=DAYS, symbols=STOCKS)
    if summary.zero_volume_rows:
        raise ValueError("Unexpected volume review in the original data")
    stamps, values = zip(*data["benchmark"], strict=True)
    benchmark = pd.Series(
        values, index=pd.to_datetime(list(stamps)).astype(DAYS.dtype), name="MARKET"
    )
    if (
        not benchmark.index.equals(DAYS)
        or not np.isfinite(benchmark).all()
        or not benchmark.gt(0).all()
    ):
        raise ValueError("Invalid benchmark coverage or values")
    signals = {s: schedule(replay, s) for s in STOCKS}
    for stock, records in signals.items():
        if bars.xs(stock, level="symbol").close.tolist() != replay["close"][stock]:
            raise ValueError("Equity closes differ from replay")
        if [r.day for r in records] != list(DAYS[-60:].date):
            raise ValueError("Incomplete forecast schedule")
        for key, totals in counts[stock].items():
            selected = [r for r in records if key == "0" or r.fold == int(key)]
            if len(selected) != totals["forecasts"] or (
                sum(not r.excluded for r in selected) != totals["scored"]
            ):
                raise ValueError("Different research coverage")
    return Release(bars, benchmark, signals, tuple(replay["models"]), replay["source_commit"])


def _copy_with_case(bars: pd.DataFrame, stock: str, end: pd.Timestamp, case: str) -> pd.DataFrame:
    """Use a fresh equity copy. Keep the market series, original bars and release untouched."""
    trial = bars.copy(deep=True)
    key = (end, stock)
    if case == "Missing stock bar":
        return trial.drop(index=[key])
    if case == "Missing equity session":
        return trial.drop(index=end, level="date")
    if case == "Duplicate replaces a bar":
        previous = DAYS[DAYS.get_loc(end) - 1]
        repeated = trial.loc[[(previous, stock)]]
        return pd.concat([trial.drop(index=[key]), repeated]).sort_index()
    if case == "High below close":
        trial.at[key, "high"] = trial.at[key, "close"] * 0.99
    if case == "Zero volume":
        trial.at[key, "volume"] = 0
    return trial


def inspect(source: Release, stock: str, day: date, case: str) -> Audit:
    """Exercise the panel contract at a scorable t+5 without evaluating any return."""
    if stock not in STOCKS or case not in CASES:
        raise ValueError("Unknown synthetic test")
    allowed = {s.day: s for s in source.signals[stock] if not s.excluded}
    if day not in allowed:
        raise ValueError("Select a signal inside the scoring window")
    signal = allowed[day]
    end = pd.Timestamp(signal.endpoint)
    trial = _copy_with_case(source.bars, stock, end, case)
    rule = "valid"
    try:
        validate_panel(trial, sessions=DAYS, symbols=STOCKS)
    except PanelError as exc:
        rule = exc.code

    # The production validator stops at the first failure. Also count independent
    # defects here, since a duplicated key can conceal a missing one.
    expected = pd.MultiIndex.from_product([DAYS, STOCKS], names=["date", "symbol"])
    counts = trial.index.value_counts()
    bad_range = (
        (trial.low > trial.open)
        | (trial.low > trial.close)
        | (trial.high < trial.open)
        | (trial.high < trial.close)
    )
    zero = trial.volume.eq(0)
    invalid_keys = set(trial.index[bad_range])
    zero_keys = set(trial.index[zero])

    def state(stamp: pd.Timestamp) -> str:
        key = stamp, stock
        n = counts.get(key, 0)
        if not n:
            return "Missing"
        if n > 1:
            return "Duplicate"
        if key in invalid_keys:
            return "Invalid"
        if key in zero_keys:
            return "Zero vol."
        return "Present"

    window = DAYS[DAYS.get_loc(pd.Timestamp(day)) : DAYS.get_loc(end) + 1]
    return Audit(
        stock,
        case,
        signal,
        tuple((d.date(), state(d)) for d in window),
        len(trial),
        len(counts),
        len(expected.difference(trial.index)),
        int(trial.index.duplicated().sum()),
        int(bad_range.sum()),
        int(zero.sum()),
        rule,
    )
