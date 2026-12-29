"""Long, paired software controls. These use the single-input Phase 3 lab only."""

import numpy as np
import pandas as pd

from horizon_five import lab
from horizon_five.data.controls import HORIZON, PLANTED_EFFECT
from horizon_five.data.providers import SyntheticProvider
from horizon_five.data.synthetic import synthetic_sessions
from horizon_five.experiments import EPSILON
from horizon_five.uncertainty import offsets, stationary_intervals

SEEDS = (1401, 1402, 1403, 1404, 1405)


def _daily(fit: lab.FrozenFit, test: pd.DataFrame, clock: pd.DatetimeIndex) -> np.ndarray:
    keys = pd.MultiIndex.from_product([clock, lab.SYMBOLS], names=["date", "symbol"])
    if (
        not test.index.equals(keys)
        or fit.last_label_end >= clock[0]
        or not test.up.isin([0, 1]).all()
        or not test.high_days.isin(range(HORIZON + 1)).all()
    ):
        raise ValueError("Require a complete paired lab panel after the last fitting endpoint")
    y = test.up.to_numpy()
    p = np.asarray(fit.probabilities)[test.high_days.to_numpy(dtype=int)]

    def loss(values):
        clipped = np.clip(values, EPSILON, 1 - EPSILON)
        return -np.where(y == 1, np.log(clipped), np.log1p(-clipped))

    return (loss(p) - loss(fit.frequency)).reshape(len(clock), len(lab.SYMBOLS)).mean(axis=1)


def control_losses(seed: int) -> pd.DataFrame:
    """Reuse the planted probabilities and frequency under a reversed mechanism."""
    if seed not in SEEDS:
        raise ValueError("Use the predeclared control seeds")
    days = synthetic_sessions(lab.FIT_SESSIONS + lab.TEST_DATES + HORIZON)
    clock = days[lab.FIT_SESSIONS : -HORIZON]
    data = {}
    for name, effect in (("null", 0.0), ("planted", PLANTED_EFFECT), ("transfer", -PLANTED_EFFECT)):
        panel = lab.observations(SyntheticProvider(seed, effect), days)
        data[name] = lab.split(panel, clock[0])
    null = lab.fit(data["null"][0])
    planted = lab.fit(data["planted"][0])
    if not data["planted"][1].high_days.equals(data["transfer"][1].high_days):
        raise ValueError("Reversal must retain the same predictors")
    return pd.DataFrame(
        {
            "null": _daily(null, data["null"][1], clock),
            "planted": _daily(planted, data["planted"][1], clock),
            "transfer": _daily(planted, data["transfer"][1], clock),
        }
    )


def run_controls() -> dict:
    """Keep every seed and interval. No selection or pooled significance test."""
    records = []
    for seed in SEEDS:
        daily = control_losses(seed)
        intervals = stationary_intervals(daily, seed=seed)
        records.append(
            {
                "seed": seed,
                "scenarios": {
                    key: {
                        "delta": float(values.mean()),
                        "intervals": intervals[key],
                        "offsets": offsets(values),
                    }
                    for key, values in daily.items()
                },
            }
        )
    summary = {}
    for name in ("null", "planted", "transfer"):
        rows = [r["scenarios"][name] for r in records]
        bounds = [r["intervals"]["20"] for r in rows]
        summary[name] = {
            "mean_delta": float(np.mean([r["delta"] for r in rows])),
            "lower_loss": sum(r["delta"] < 0 for r in rows),
            "below_zero": sum(b < 0 for a, b in bounds),
            "above_zero": sum(a > 0 for a, b in bounds),
            "includes_zero": sum(a <= 0 <= b for a, b in bounds),
        }
    return {
        "scope": "single_feature_synthetic_lab",
        "dates_per_seed": lab.TEST_DATES,
        "stocks": len(lab.SYMBOLS),
        "effect": PLANTED_EFFECT,
        "seeds": records,
        "summary": summary,
        "direction_check": summary["planted"]["mean_delta"] < 0 < summary["transfer"]["mean_delta"],
    }
