"""January 2023 issuer comparisons. Report categories without emitting observations."""

import re
from dataclasses import dataclass
from fractions import Fraction

import pandas as pd

from horizon_five.data.basis import CONTROLS
from horizon_five.data.development import _equity
from horizon_five.data.history import january_sessions
from horizon_five.data.upstox import PILOT_SYMBOLS, PilotError, validate_token
from horizon_five.data.validation import validate_panel

PROBES = ("PFC", "HAL")
_PRICE = re.compile(r"[0-9]{1,8}(?:\.[0-9]{1,2})?")
# Half a paisa for displaying a restated price to two decimals, plus float noise.
_TOLERANCE = Fraction("0.0050001")


@dataclass(frozen=True, slots=True, repr=False)
class Reference:
    """One January issuer summary. The PFC table supplies a close instead of volume."""

    symbol: str
    prices: tuple[Fraction, ...]
    shares: int | None


def parse_line(line: str) -> dict[str, Reference]:
    """Accept a labelled, single-month set, never a positional list across securities."""
    if len(line) > 512:
        raise ValueError("Reference too long")
    month, *parts = line.split("|")
    if month.strip() != "2023-01":
        raise ValueError("Wrong reference month")
    result = {}
    for part in parts:
        fields = part.split()
        if not fields or fields[0] not in (*PILOT_SYMBOLS, *PROBES) or fields[0] in result:
            raise ValueError("Missing, repeated or unknown symbol")
        symbol, *numbers = fields
        if len(numbers) != (2 if symbol == "HAL" else 3):
            raise ValueError("Check issuer columns")
        shares = None
        if symbol in PILOT_SYMBOLS:
            volume = numbers.pop()
            if not re.fullmatch("[1-9][0-9]{0,17}", volume):
                raise ValueError("Expected total shares")
            shares = int(volume)
        if not all(_PRICE.fullmatch(s) for s in numbers):
            raise ValueError("Expected rupees")
        values = tuple(map(Fraction, numbers))
        high, low = values[:2]
        if not 0 < low <= high or not low <= values[-1] <= high:
            raise ValueError("Check range or closing price")
        result[symbol] = Reference(symbol, values, shares)
    if set(result) not in (set(PILOT_SYMBOLS), set(PILOT_SYMBOLS + PROBES)):
        raise ValueError("Incomplete issuer set")
    return result


@dataclass(frozen=True, slots=True)
class Comparison:
    """Separate price, volume and arithmetic evidence. No admission flag."""

    price: str
    volume: str
    exact_scale: str


def _price_status(observed: tuple[Fraction, ...], ref: Reference) -> str:
    def matches(factor: Fraction) -> bool:
        return all(
            abs(actual - reported / factor) <= _TOLERANCE
            for actual, reported in zip(observed, ref.prices, strict=True)
        )

    original = matches(Fraction(1))
    scaled = ref.symbol in PROBES and matches(CONTROLS[ref.symbol].factor)
    if original and scaled:
        return "AMBIGUOUS"
    if original:
        return "REPORT_MATCH"
    if scaled:
        return "FACTOR_MATCH"
    differences = [a - b for a, b in zip(observed, ref.prices, strict=True)]
    if max(differences) < -_TOLERANCE:
        return "ALL_LOWER"
    if min(differences) > _TOLERANCE:
        return "ALL_HIGHER"
    return "MIXED_DIFFERENCE"


def compare_month(frame: pd.DataFrame, ref: Reference) -> Comparison:
    """Require one complete, named January panel, even for two summary statistics."""
    symbol = ref.symbol
    if symbol not in (*PILOT_SYMBOLS, *PROBES):
        raise ValueError("Unexpected symbol")
    report = validate_panel(frame, sessions=january_sessions(), symbols=(symbol,))
    if report.zero_volume_rows:
        raise ValueError("Review zero volume")
    if symbol in ("TCS", "ICICIBANK"):
        extrema = (frame.close.max(), frame.close.min())
    else:
        extrema = (frame.high.max(), frame.low.min())
    if symbol == "PFC":
        extrema += (frame.close.iloc[-1],)
    price = _price_status(tuple(Fraction(str(x)) for x in extrema), ref)
    if symbol in PROBES:
        # If v = n * p/q with n whole shares and p/q reduced, p must divide v.
        numerator = CONTROLS[symbol].factor.numerator
        possible = all(int(v) % numerator == 0 for v in frame.volume)
        scale = "NOT_RULED_OUT" if possible else "RULED_OUT"
        return Comparison(price, "NO_REFERENCE", scale)
    if ref.shares is None:
        raise ValueError("Missing share count")
    total = sum(map(int, frame.volume))
    volume = "TOTAL_MATCH"
    if total != ref.shares:
        volume = "TOTAL_BELOW" if total < ref.shares else "TOTAL_ABOVE"
    return Comparison(price, volume, "NOT_TESTED")


def fetch_january_probe(symbol: str, *, token: str) -> pd.DataFrame:
    """Test provider linkage through its post-action key. Do not join or cache history."""
    if symbol not in PROBES:
        raise PilotError("Unknown January probe.")
    validate_token(token)
    key = "NSE_EQ|" + CONTROLS[symbol].after
    return _equity(symbol, key, january_sessions(), token)
