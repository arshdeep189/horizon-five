"""Synthetic session positions. Weekdays label the simulator and carry no NSE meaning."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import pandas as pd

from horizon_five.data.calendar import IST
from horizon_five.data.controls import HORIZON
from horizon_five.data.synthetic import synthetic_sessions
from horizon_five.data.universe import WINDOW

UNIVERSE = MappingProxyType(
    {f"S{i:02d}_{letter}": f"S{i:02d}" for i in range(1, 7) for letter in "AB"}
)
SYMBOLS = tuple(UNIVERSE)
FIRST = WINDOW - 1
POLICY = "horizon-five/synthetic-native-12/v1"
SCHEMA = "horizon-five/synthetic-11/v1"
Role = Literal["fit", "calibration", "evaluation"]


def grid(start: int, stop: int) -> pd.MultiIndex:
    """Every scheduled security, independent of availability or outcomes."""
    return pd.MultiIndex.from_product([range(start, stop), SYMBOLS], names=["position", "symbol"])


@dataclass(frozen=True, slots=True)
class Block:
    """A half-open role within a particular fold."""

    fold: int
    role: Role
    start: int
    stop: int

    def __post_init__(self) -> None:
        if (
            any(type(x) is not int for x in (self.fold, self.start, self.stop))
            or self.fold < 1
            or self.role not in ("fit", "calibration", "evaluation")
            or self.start < FIRST
            or self.stop - self.start <= HORIZON
        ):
            raise ValueError("Invalid synthetic block or insufficient mature history")

    @property
    def scorable(self) -> range:
        """Positions whose scheduled fifth close precedes this boundary."""
        return range(self.start, self.stop - HORIZON)


@dataclass(frozen=True, slots=True)
class Clock:
    """The final timestamp is a decision boundary only. It supplies no observations."""

    size: int = 2500

    def __post_init__(self) -> None:
        if type(self.size) is not int or self.size < WINDOW:
            raise ValueError("Require at least one full synthetic window")

    @property
    def identifier(self) -> str:
        return f"horizon-five/synthetic-business-days/v1/{self.size}"

    @property
    def dates(self) -> pd.DatetimeIndex:
        return synthetic_sessions(self.size)

    @property
    def closes(self) -> pd.DatetimeIndex:
        return self.dates.tz_localize(IST) + pd.Timedelta(hours=15, minutes=30)

    @property
    def cutoffs(self) -> pd.DatetimeIndex:
        following = synthetic_sessions(self.size + 1)[1:]
        return following.tz_localize(IST) + pd.Timedelta(hours=8, minutes=30)

    def blocks(
        self, *, folds: int = 5, evaluation: int = 200, calibration: int = 200
    ) -> tuple[Block, ...]:
        """Expand fitting histories, ending the final evaluation at the terminal boundary."""
        if (
            type(folds) is not int
            or folds < 1
            or any(type(n) is not int or n <= HORIZON for n in (evaluation, calibration))
            or self.size - folds * evaluation - calibration <= FIRST + HORIZON
        ):
            raise ValueError("Plan exceeds the clock or leaves an empty learning block")
        blocks = []
        for i in range(folds):
            at = self.size - (folds - i) * evaluation
            blocks.extend(
                (
                    Block(i + 1, "fit", FIRST, at - calibration),
                    Block(i + 1, "calibration", at - calibration, at),
                    Block(i + 1, "evaluation", at, at + evaluation),
                )
            )
        return tuple(blocks)
