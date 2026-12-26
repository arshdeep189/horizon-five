"""Daily parameters for controlled synthetic experiments, in decimal units."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True, slots=True)
class Regime:
    """Mean and standard deviation of the daily close-to-close log return."""

    drift: float = 0.0
    volatility: float = 0.015

    def __post_init__(self) -> None:
        for name, value in (("drift", self.drift), ("volatility", self.volatility)):
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.volatility < 0:
            raise ValueError("volatility must be non-negative")


# Illustrative settings. Direction and volatility can be varied independently.
SIDEWAYS = Regime()
BULLISH = Regime(drift=0.0008)
BEARISH = Regime(drift=-0.0008)
HIGH_VOLATILITY = Regime(volatility=0.030)


def daily_parameters(
    sessions: int, regime: Regime, switches: Mapping[int, Regime] | None
) -> tuple[np.ndarray, np.ndarray]:
    """Expand a schedule. A switch at session 61 first changes row index 60."""
    if not isinstance(regime, Regime):
        raise TypeError("regime must be a Regime")
    if switches is None:
        switches = {}
    if not isinstance(switches, Mapping):
        raise TypeError("switches must map session numbers to Regime instances")

    for start, new_regime in switches.items():
        if type(start) is not int or not 2 <= start <= sessions:
            raise ValueError("switch session must be an integer from 2 through sessions")
        if not isinstance(new_regime, Regime):
            raise TypeError("each switch must specify a Regime")

    drift = np.empty(sessions)
    volatility = np.empty(sessions)
    # Fill each segment once, preserving the caller's initial regime until a switch.
    begin = 0
    for start in sorted(switches):
        end = start - 1
        drift[begin:end] = regime.drift
        volatility[begin:end] = regime.volatility
        begin = end
        regime = switches[start]
    drift[begin:] = regime.drift
    volatility[begin:] = regime.volatility
    return drift, volatility
