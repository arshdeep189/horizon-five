"""Two-session unit diagnostics. No automatic correction, eligibility or training."""

import csv
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from horizon_five.data.actions import bonus_factor, split_factor
from horizon_five.data.calendar import sessions
from horizon_five.data.development import _equity
from horizon_five.data.upstox import PilotError, validate_token
from horizon_five.data.validation import OHLCV, validate_panel


@dataclass(frozen=True, slots=True)
class Control:
    """Known corporate action and the expected two raw NSE EQ identities."""

    previous: date
    ex: date
    before: str
    after: str
    factor: Fraction

    def days(self) -> pd.DatetimeIndex:
        return sessions(self.previous, self.ex)


CONTROLS = {
    "TCS": Control(
        date(2023, 1, 13), date(2023, 1, 16), "INE467B01029", "INE467B01029", Fraction(1)
    ),
    "PFC": Control(
        date(2023, 9, 20),
        date(2023, 9, 21),
        "INE134E01011",
        "INE134E01011",
        bonus_factor(extra_shares=1, held_shares=4),
    ),
    # NSE/CML/58633 supersedes the 29 September effective date in NSE/CML/58539.
    "HAL": Control(
        date(2023, 9, 27),
        date(2023, 9, 28),
        "INE066F01012",
        "INE066F01020",
        split_factor(new_shares=2, old_shares=1),
    ),
}


def fetch_control(symbol: str, *, token: str) -> pd.DataFrame:
    """Ask for two days under the post-event key only. Never stitch across identifiers."""
    if symbol not in ("PFC", "HAL"):
        raise PilotError("Unknown event probe.")
    validate_token(token)
    event = CONTROLS[symbol]
    return _equity(symbol, "NSE_EQ|" + event.after, event.days(), token).droplevel("symbol")


def _check(symbol: str, frame: pd.DataFrame) -> None:
    bars = frame.assign(symbol=symbol).set_index("symbol", append=True)
    if validate_panel(bars, sessions=CONTROLS[symbol].days(), symbols=(symbol,)).zero_volume_rows:
        raise ValueError("No zero volume in controls")


def read_references(path: Path) -> dict[str, pd.DataFrame]:
    """Read optional, separately licensed raw references. Accept complete pairs only."""
    if path.is_symlink() or path.is_junction() or not path.is_file() or path.stat().st_size > 16384:
        raise ValueError("Expected a small direct reference file")
    with path.open(newline="", encoding="utf-8-sig") as fp:
        reader = csv.DictReader(fp, strict=True)
        if reader.fieldnames != ["date", "symbol", "isin", *OHLCV, "source_id"]:
            raise ValueError("Unexpected reference header")
        rows = list(reader)
    if not 2 <= len(rows) <= 6:
        raise ValueError("Expected one or more two-session references")
    grouped = {}
    for row in rows:
        symbol = row["symbol"]
        if (
            None in row
            or symbol not in CONTROLS
            or not (row["source_id"] or "").strip()
            or "upstox" in row["source_id"].casefold()
        ):
            raise ValueError("Expected an independent source and a known control")
        event = CONTROLS[symbol]
        expected = {event.previous.isoformat(): event.before, event.ex.isoformat(): event.after}
        if row["date"] not in expected or row["isin"] != expected[row["date"]]:
            raise ValueError("Date or identifier mismatch")
        values = [float(row[k]) for k in OHLCV[:-1]]
        grouped.setdefault(symbol, []).append(
            [pd.Timestamp(row["date"]), *values, int(row["volume"])]
        )
    results = {}
    for symbol, records in grouped.items():
        frame = pd.DataFrame(records, columns=["date", *OHLCV]).set_index("date").sort_index()
        _check(symbol, frame)
        results[symbol] = frame
    return results


@dataclass(frozen=True, slots=True)
class Evidence:
    """Categories only. Matching an example never certifies the series."""

    gap: str
    price: str
    volume: str


def _match(raw: bool, restated: bool) -> str:
    if raw and restated:
        return "AMBIGUOUS"
    if raw:
        return "RAW_MATCH"
    if restated:
        return "RESTATED_MATCH"
    return "MISMATCH"


def inspect_pair(
    symbol: str, observed: pd.DataFrame, reference: pd.DataFrame | None = None
) -> Evidence:
    """Separate overnight continuity from an independent same-day OHLC and volume check."""
    _check(symbol, observed)
    factor = CONTROLS[symbol].factor
    gap = "CASH_EVENT"
    if factor != 1:
        ratio = float(observed.open.iloc[1]) / float(observed.close.iloc[0])
        if abs(ratio * float(factor) - 1) < 0.08:
            gap = "RAW_LIKE"
        elif abs(ratio - 1) < 0.08:
            gap = "CONTINUOUS"
        else:
            gap = "INCONCLUSIVE"
    if reference is None:
        return Evidence(gap, "NO_REFERENCE", "NO_REFERENCE")
    _check(symbol, reference)
    # A pre-event match is meaningful only when the ex-day anchor agrees in that field.
    prices = observed[list(OHLCV[:-1])].to_numpy(dtype=float)
    raw = reference[list(OHLCV[:-1])].to_numpy(dtype=float)

    def matches(a, b):
        return bool(np.allclose(a, b, atol=0.05, rtol=0))

    price = "ANCHOR_MISMATCH"
    if matches(prices[1], raw[1]):
        price = _match(
            matches(prices[0], raw[0]), factor != 1 and matches(prices[0], raw[0] / float(factor))
        )
    volume = "ANCHOR_MISMATCH"
    if int(observed.volume.iloc[1]) == int(reference.volume.iloc[1]):
        v, w = int(observed.volume.iloc[0]), int(reference.volume.iloc[0])
        volume = _match(v == w, factor != 1 and abs(v - w * factor) <= Fraction(1, 2))
    return Evidence(gap, price, volume)
