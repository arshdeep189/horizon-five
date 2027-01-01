"""Choose one recipe using only two finished windows inside outer training."""

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from xgboost.core import XGBoostError

from horizon_five.baselines import _rate
from horizon_five.data.controls import HORIZON
from horizon_five.expansion.clock import FIRST, SYMBOLS, Block, Clock, grid
from horizon_five.expansion.ledger import coverage, learning_rows, record_evaluation
from horizon_five.expansion.matrix import build_matrix, verified_rows
from horizon_five.expansion.panel import Panel
from horizon_five.expansion.selection_plan import (
    MENU,
    NAMES,
    TOLERANCE,
    WIDTH,
    Candidate,
    inner_windows,
    outer_training,
)
from horizon_five.experiments import EPSILON
from horizon_five.features import FEATURES
from horizon_five.trees import _positive

Save = Callable[[Block, pd.DataFrame], None]


@dataclass(frozen=True, slots=True)
class Validation:
    """One inner scorecard. Training and validation each purge their own final five dates."""

    block: Block
    last_fit_signal: int
    last_fit_endpoint: int
    scored_dates: int
    losses: dict[str, float]


@dataclass(frozen=True, slots=True)
class Choice:
    """An auditable nomination. It contains no fit on the outer evaluation rows."""

    fold: int
    cutoff: int
    windows: tuple[Validation, ...]
    losses: dict[str, float]
    selected: str


def nominate(losses: Mapping[str, float]) -> str:
    """Fail on a partial menu. Anchor the near-tie band at the actual minimum."""
    if set(losses) != set(NAMES) or any(not isfinite(v) or v < 0 for v in losses.values()):
        raise ValueError("Expected one complete finite loss per registered candidate")
    limit = min(losses.values()) + TOLERANCE
    return next(name for name in NAMES if losses[name] <= limit)


def _prefix(panel: Panel, stop: int) -> Panel:
    """Drop every later position before constructing any predictors or targets."""
    if panel.clock.size < stop:
        raise ValueError("Insufficient history for this outer training boundary")
    return Panel(
        Clock(stop),
        panel.seed,
        panel.bars.loc[: stop - 1].copy(),
        panel.benchmark.iloc[:stop].copy(),
        panel.receipts.loc[: stop - 1].copy(),
        panel.market_receipts.iloc[:stop].copy(),
        panel.eligibility.loc[: stop - 1].copy(),
    )


def _targets(panel: Panel, train: Block) -> pd.Series:
    rows = learning_rows(panel, train)
    y = rows.target.dropna()
    if (
        not y.index.equals(grid(FIRST, train.stop - HORIZON))
        or not rows.reason.iloc[: len(y)].eq("USED").all()
        or not rows.reason.iloc[len(y) :].eq("OVERLAP").all()
        or not rows.mature_at.loc[y.index].le(rows.deadline.loc[y.index]).all()
        or rows.label_end.loc[y.index].max() >= train.stop
    ):
        raise ValueError("Incomplete or late training labels")
    return y


def _predict(
    candidate: Candidate,
    stop: int,
    training: pd.DataFrame,
    target: pd.Series,
    future: pd.DataFrame,
) -> np.ndarray:
    """Create a new estimator for every candidate and every boundary."""
    begin = candidate.start(stop)
    cols = list(candidate.columns)
    x = training.loc[begin:, cols]
    y = target.loc[begin:]
    if not x.index.equals(y.index) or y.nunique() != 2:
        raise ValueError(f"Incomplete training or single class for {candidate.name}")
    model = candidate.recipe.build()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(x, y.to_numpy(dtype=int))
        return _positive(model, future[cols])
    except (ConvergenceWarning, ValueError, FloatingPointError, XGBoostError) as exc:
        raise ValueError(f"Failed candidate {candidate.name} at boundary {stop}") from exc


def forecast_menu(panel: Panel, matrix: pd.DataFrame, train: Block, future: Block) -> pd.DataFrame:
    """Fit using mature labels only, then forecast a label-free validation or outer grid."""
    outer = outer_training(train.fold)
    outer_evaluation = Block(train.fold, "evaluation", outer.stop + WIDTH, outer.stop + 2 * WIDTH)
    inner_pair = future in inner_windows(train.fold) and train.stop == future.start
    outer_pair = train == outer and future == outer_evaluation
    if (
        train.role != "fit"
        or train.start != FIRST
        or not (inner_pair or outer_pair)
        or future.stop > panel.clock.size
        or tuple(matrix.columns) != FEATURES
        or matrix.attrs.get("seed") != panel.seed
        or matrix.attrs.get("calendar") != panel.clock.identifier
        or matrix.attrs.get("is_synthetic") is not True
        or not matrix.index.identical(grid(FIRST, panel.clock.size))
    ):
        raise ValueError("Invalid chronology or feature matrix")
    labels = _targets(panel, train)
    training = verified_rows(panel, matrix, labels.index)
    prediction = verified_rows(panel, matrix, grid(future.start, future.stop))
    result = pd.DataFrame(index=prediction.index)
    for candidate in MENU:
        result[candidate.name] = _predict(candidate, train.stop, training, labels, prediction)
    result["frequency"] = _rate(labels)
    return result


def _window(panel: Panel, matrix: pd.DataFrame, block: Block, save: Save) -> Validation:
    train = Block(block.fold, "fit", FIRST, block.start)
    forecasts = forecast_menu(panel, matrix, train, block)

    def persist(decisions: pd.DataFrame) -> None:
        meta = decisions[["fold", "as_of_at", "label_end", "deadline", "eligibility"]]
        save(block, meta.join(forecasts, validate="one_to_one").copy(deep=True))

    ledger = record_evaluation(
        panel, block, forecasts.reference, model_id="reference", save=persist
    )
    if not coverage(ledger, block)["complete"]:
        raise ValueError("Incomplete inner validation grid")
    y = ledger.target.dropna()
    expected = grid(block.start, block.stop - HORIZON)
    if not y.index.equals(expected):
        raise ValueError("Unexpected validation exclusions")
    prob = forecasts.loc[y.index, list(NAMES)].to_numpy(dtype=float)
    prob = np.clip(prob, EPSILON, 1 - EPSILON)
    positive = y.to_numpy(dtype=bool)[:, None]
    loss = -np.where(positive, np.log(prob), np.log1p(-prob))
    daily = loss.reshape(len(block.scorable), len(SYMBOLS), len(NAMES)).mean(axis=1)
    scores = dict(zip(NAMES, daily.mean(axis=0).tolist(), strict=True))
    return Validation(block, train.scorable[-1], train.stop - 1, len(daily), scores)


def choose(panel: Panel, fold: int, *, save: Save) -> Choice:
    """Select from inner forecasts. The outer calibration and evaluation stay unavailable."""
    boundary = outer_training(fold).stop
    history = _prefix(panel, boundary)
    batch = build_matrix(history)
    if not batch.audit.eq("READY").all():
        raise ValueError("Incomplete evidence in selection history")
    windows = tuple(_window(history, batch.values, b, save) for b in inner_windows(fold))
    dates = sum(result.scored_dates for result in windows)
    scores = {name: sum(w.losses[name] * w.scored_dates for w in windows) / dates for name in NAMES}
    return Choice(fold, boundary, windows, scores, nominate(scores))
