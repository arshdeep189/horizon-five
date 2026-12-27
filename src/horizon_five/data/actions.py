"""Share-unit conventions and a deliberately narrow January evidence check."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction
from typing import Literal


def _ratio(a: int, b: int) -> Fraction:
    if type(a) is not int or type(b) is not int or min(a, b) <= 0:
        raise ValueError("Share counts must be positive integers.")
    return Fraction(a, b)


def split_factor(*, new_shares: int, old_shares: int) -> Fraction:
    """Return total shares after a verified split per original share."""
    return _ratio(new_shares, old_shares)


def bonus_factor(*, extra_shares: int, held_shares: int) -> Fraction:
    """Count the retained shares as well as the newly issued shares."""
    return 1 + _ratio(extra_shares, held_shares)


@dataclass(frozen=True, slots=True, repr=False)
class Event:
    """Unverified provider evidence. Never a feature or an executable adjustment."""

    kind: str
    effective: date
    announced: date | None
    record: date | None
    explicit_ex: bool
    cash: Decimal | None
    reported_ratio: str | None


Check = Literal["components", "total only", "review"]


def check_tcs(events: tuple[Event, ...]) -> Check:
    """Compare the full TCS January list to NSE/FAOP/55205, retaining multiplicity."""
    amounts = []
    for event in events:
        if (
            event.kind != "dividend"
            or event.effective != date(2023, 1, 16)
            or event.announced not in (None, date(2023, 1, 9))
            or event.record not in (None, date(2023, 1, 17))
            or event.cash is None
            or event.reported_ratio is not None
        ):
            return "review"
        amounts.append(event.cash)
    if sorted(amounts) == [8, 67]:
        return "components"
    if amounts == [75]:
        return "total only"
    return "review"
