"""A deliberately small, synthetic-only experiment for testing signal recovery."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from horizon_five.data.controls import HORIZON, PLANTED_EFFECT, high_volume_counts
from horizon_five.data.market import DEFAULT_UNIVERSE
from horizon_five.data.providers import DailyBarProvider, SyntheticProvider
from horizon_five.data.synthetic import synthetic_sessions
from horizon_five.data.validation import validate_panel

FIT_SESSIONS = 3_000
TEST_DATES = 1_000
SYMBOLS = tuple(sorted(DEFAULT_UNIVERSE))


@dataclass(frozen=True, slots=True)
class FrozenFit:
    """The six possible model outputs and the training-only frequency forecast."""

    last_label_end: pd.Timestamp
    slope: float
    probabilities: tuple[float, ...]
    frequency: float


def observations(provider: DailyBarProvider, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Build mature examples for a fixed, complete synthetic panel only."""
    if len(sessions) < 2 * HORIZON:
        raise ValueError("Need at least ten synthetic sessions")
    bars = provider.fetch(symbols=SYMBOLS, start=sessions[0].date(), end=sessions[-1].date())
    if bars.attrs.get("is_synthetic") is not True:
        raise ValueError("This lab accepts only explicitly synthetic bars")
    validate_panel(bars, sessions=sessions, symbols=SYMBOLS)
    counts = high_volume_counts(bars["volume"]).loc[:, list(SYMBOLS)]
    close = bars["close"].unstack("symbol").loc[:, list(SYMBOLS)]
    # Four warm-up dates and five future endpoints are unavailable for scoring.
    signals = sessions[HORIZON - 1 : -HORIZON]
    ends = sessions[2 * HORIZON - 1 :]
    up = close.loc[ends].to_numpy() > close.loc[signals].to_numpy()
    return pd.DataFrame(
        {
            "high_days": counts.loc[signals].to_numpy(dtype=int).ravel(),
            "label_end": ends.repeat(len(SYMBOLS)),
            "up": up.astype(int).ravel(),
        },
        index=pd.MultiIndex.from_product([signals, SYMBOLS], names=["date", "symbol"]),
    )


def split(rows: pd.DataFrame, test_start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Purge every symbol whose training outcome reaches or crosses the test boundary."""
    train = rows.loc[rows["label_end"] < test_start]
    test = rows.loc[rows.index.get_level_values("date") >= test_start]
    if train.empty or test.empty:
        raise ValueError("Need both mature training labels and later test observations")
    return train, test


def fit(train: pd.DataFrame) -> FrozenFit:
    """Fit a fixed logistic model using only the trailing count. No tuning or scaling."""
    y = train["up"].to_numpy()
    if set(y) != {0, 1}:
        raise ValueError("Training requires both outcome classes")
    model = LogisticRegression(C=1.0, solver="lbfgs", tol=1e-10, max_iter=1000)
    model.fit(train[["high_days"]].to_numpy(), y)
    grid = np.arange(HORIZON + 1).reshape(-1, 1)
    probabilities = model.predict_proba(grid)[:, 1]
    frequency = (int(y.sum()) + 1) / (len(y) + 2)
    return FrozenFit(
        train["label_end"].max(), float(model.coef_[0, 0]), tuple(probabilities.tolist()), frequency
    )


def score(frozen: FrozenFit, test: pd.DataFrame) -> dict[str, float]:
    """Score fixed forecasts. Each date has the same six stocks, so dates weigh equally."""
    if test.empty or test.index.get_level_values("date").min() <= frozen.last_label_end:
        raise ValueError("Test dates must follow every training label endpoint")
    y = test["up"].to_numpy()
    p = np.asarray(frozen.probabilities)[test["high_days"].to_numpy()]
    baseline = log_loss(y, np.full(len(y), frozen.frequency), labels=[0, 1])
    loss = log_loss(y, p, labels=[0, 1])
    return {
        "slope": frozen.slope,
        "p0": frozen.probabilities[0],
        "p5": frozen.probabilities[-1],
        "baseline": float(baseline),
        "logistic": float(loss),
        "delta": float(loss - baseline),
    }


def run_trial(seed: int = 42) -> pd.DataFrame:
    """Train on three controls and reuse the planted fit on matched reversed outcomes."""
    sessions = synthetic_sessions(FIT_SESSIONS + TEST_DATES + HORIZON)
    scenarios = {"null": 0.0, "planted": PLANTED_EFFECT, "reversed": -PLANTED_EFFECT}
    fits = {}
    tests = {}
    for name, effect in scenarios.items():
        rows = observations(SyntheticProvider(seed, effect), sessions)
        train, tests[name] = split(rows, sessions[FIT_SESSIONS])
        fits[name] = fit(train)

    scores = {name: score(fits[name], tests[name]) for name in scenarios}
    # Exactly the same learned probabilities and baseline, different outcome mechanism.
    scores["planted -> reversed"] = score(fits["planted"], tests["reversed"])
    return pd.DataFrame.from_dict(scores, orient="index").rename_axis("scenario")
