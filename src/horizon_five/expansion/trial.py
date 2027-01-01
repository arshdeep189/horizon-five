"""Fit the registered models and persist label-free paired forecasts before grading."""

import hashlib
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from horizon_five.baselines import LOGISTIC, _rate, logistic_pipeline
from horizon_five.data.controls import HORIZON, REFERENCE_VOLUME
from horizon_five.expansion.clock import SYMBOLS, Block, grid
from horizon_five.expansion.ledger import coverage, learning_rows, record_evaluation
from horizon_five.expansion.matrix import build_matrix, feature_rows, verified_rows
from horizon_five.expansion.panel import Panel, prepare_panel
from horizon_five.expansion.protocol import CLOCK, COUNT, MODELS, SCENARIOS, SWITCH
from horizon_five.expansion.scenarios import check_gaps, count_feature, paired_markets
from horizon_five.features import FEATURES

Writer = Callable[[str, bytes], None]
PLAN = CLOCK.blocks()
PAIRS = tuple(zip(PLAN[::3], PLAN[2::3], strict=True))


@dataclass(frozen=True, slots=True)
class Fit:
    """One fold's training-only estimates. Both switch cases reuse the strong fit."""

    frequency: float
    momentum: dict[bool, float]
    primary: Pipeline
    diagnostic: Pipeline
    last_signal: int
    last_endpoint: int
    n: int
    training_id: str
    history_id: str

    def predict(self, x: pd.DataFrame, count: pd.DataFrame) -> pd.DataFrame:
        pd.testing.assert_index_equal(x.index, count.index)
        up = x.log_return_5.gt(0).to_numpy()
        result = pd.DataFrame(
            {
                "frequency": self.frequency,
                "momentum": np.where(up, self.momentum[True], self.momentum[False]),
                "half": 0.5,
                "logistic": self.primary.predict_proba(x)[:, 1],
                "count_logistic": self.diagnostic.predict_proba(count)[:, 1],
            },
            index=x.index,
        )
        validate_probabilities(result)
        return result


def validate_probabilities(frame: pd.DataFrame) -> None:
    """Every planned method must issue a finite probability on the complete grid."""
    p = frame.to_numpy(dtype=float)
    if tuple(frame.columns) != MODELS or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Missing model, failed fit or invalid forecast")


def _history_id(panel: Panel, last_endpoint: int) -> str:
    """Bind a live fit to its observed prefix. Switches may share that entire prefix."""
    h = hashlib.sha256(f"{panel.seed}/{last_endpoint}".encode())
    history = panel.bars.loc[:last_endpoint]
    for column in ("high", "low", "close", "volume"):
        h.update(history[column].to_numpy(dtype="<f8").tobytes())
    h.update(panel.benchmark.iloc[: last_endpoint + 1].to_numpy(dtype="<f8").tobytes())
    return h.hexdigest()


def _verified_count(panel: Panel, count: pd.DataFrame, keys: pd.MultiIndex) -> pd.DataFrame:
    """Cross-check each diagnostic count against the five native volumes ending at t."""
    offset = panel.bars.index.get_indexer(keys)
    positions = offset[:, None] - len(SYMBOLS) * np.arange(HORIZON)
    volume = panel.bars.volume.to_numpy()[positions]
    expected = (volume > REFERENCE_VOLUME).sum(axis=1)
    if (
        list(count) != [COUNT]
        or not count.index.is_unique
        or count.index.names != keys.names
        or not np.array_equal(count[COUNT].reindex(keys).to_numpy(), expected)
    ):
        raise ValueError("Volume counts disagree with the supplied panel")
    return pd.DataFrame({COUNT: expected.astype(float)}, index=keys)


def fit_models(panel: Panel, fit: Block, x: pd.DataFrame, count: pd.DataFrame) -> Fit:
    """Select mature labels by exact keys, never by the position of a surviving row."""
    if fit.role != "fit" or tuple(x.columns) != FEATURES or list(count) != [COUNT]:
        raise ValueError("Wrong training role or predictor schema")
    ledger = learning_rows(panel, fit)
    y = ledger.target.dropna()
    expected = grid(fit.start, fit.stop - HORIZON)
    if (
        not y.index.equals(expected)
        or y.nunique() != 2
        or not ledger.reason.iloc[len(y) :].eq("OVERLAP").all()
        or not ledger.mature_at.loc[y.index].le(ledger.deadline.loc[y.index]).all()
    ):
        raise ValueError("Incomplete training grid or single training class")
    train = verified_rows(panel, x, y.index)
    control = _verified_count(panel, count, y.index)
    pooled = _rate(y)
    up = train.log_return_5.gt(0)
    rates = {bool(key): _rate(group) for key, group in y.groupby(up)}
    labels = y.to_numpy(dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        primary = logistic_pipeline(LOGISTIC["C"]).fit(train, labels)
        diagnostic = logistic_pipeline(LOGISTIC["C"]).fit(control, labels)
    design = np.column_stack((train, control, labels)).astype("<f8", copy=False)
    return Fit(
        pooled,
        {k: rates.get(k, pooled) for k in (False, True)},
        primary,
        diagnostic,
        fit.scorable[-1],
        fit.stop - 1,
        len(y),
        hashlib.sha256(design.tobytes()).hexdigest(),
        _history_id(panel, fit.stop - 1),
    )


def file_key(seed: int, case: str, fold: int, kind: str) -> str:
    return f"{seed}/{case}-{fold}-{kind}.parquet"


def _persist(
    seed: int, case: str, block: Block, frame: pd.DataFrame, kind: str, write: Writer
) -> None:
    data = frame.reset_index()
    data.attrs.clear()
    data["seed"] = seed
    data["scenario"] = case
    data["fold"] = block.fold
    write(file_key(seed, case, block.fold, kind), data.to_parquet(index=False, engine="pyarrow"))


def record_fold(
    panel: Panel,
    name: str,
    block: Block,
    fit: Fit,
    probabilities: pd.DataFrame,
    count: pd.DataFrame,
    write: Writer,
) -> None:
    """One common outcome ledger is sufficient only after all five forecasts are saved."""
    validate_probabilities(probabilities)
    pd.testing.assert_index_equal(probabilities.index, grid(block.start, block.stop))
    pd.testing.assert_index_equal(probabilities.index, count.index)
    if fit.last_endpoint >= block.start:
        raise ValueError("Training crosses the forecast boundary")

    if fit.history_id != _history_id(panel, fit.last_endpoint):
        raise ValueError("Training history disagrees with the supplied panel")

    # Confirm the supplied forecasts match this fit and these as-of windows.
    # No outcomes have been read for this block.
    current = feature_rows(panel, probabilities.index)
    control = _verified_count(panel, count, probabilities.index)
    if not probabilities.equals(fit.predict(current, control)):
        raise ValueError("Forecasts disagree with the fitted model and supplied panel")

    def save(decision: pd.DataFrame) -> None:
        meta = decision[["as_of_at", "label_end", "deadline", "eligibility", "model_status"]]
        pending = meta.join(probabilities, validate="one_to_one").join(count, validate="one_to_one")
        pending["last_training_signal"] = fit.last_signal
        pending["training_cutoff"] = fit.last_endpoint
        pending["fit_rows"] = fit.n
        pending["training_id"] = fit.training_id
        _persist(panel.seed, name, block, pending, "forecasts", write)

    rows = record_evaluation(panel, block, probabilities.logistic, model_id="logistic", save=save)
    report = coverage(rows, block)
    if not report["complete"] or report["scored"] != len(block.scorable) * len(SYMBOLS):
        raise ValueError("Incomplete evaluation coverage")
    # Check direction again after the label-free forecast has been saved.
    closes = panel.bars.close.loc[block.start : block.stop - 1].unstack("symbol").to_numpy()
    truth = closes[HORIZON:] > closes[:-HORIZON]
    if not np.array_equal(rows.target.dropna().to_numpy(), truth.ravel()):
        raise ValueError("Evaluation targets disagree with scheduled fifth closes")
    labels = rows[["target", "mature_at", "outcome_status", "reason"]]
    _persist(panel.seed, name, block, labels, "outcomes", write)


def simulate(seed: int, write: Writer) -> None:
    """Generate one complete paired record, with independent folds and fixed switch fits."""
    paths = paired_markets(seed)
    strong_features = None
    first_forecast = None
    fixed = None
    for case in SCENARIOS:
        path = paths[case.name]
        check_gaps(paths["null"], path, case)
        panel = prepare_panel(CLOCK, path)
        x = build_matrix(panel).values
        count = count_feature(panel)
        pd.testing.assert_index_equal(x.index, count.index)
        switched = case.fit_source != case.name
        if case.name == "strong":
            strong_features = x.loc[: SWITCH - 1]
        if switched:
            pd.testing.assert_frame_equal(x.loc[: SWITCH - 1], strong_features, check_exact=True)
        for train, evaluation in PAIRS[: case.folds]:
            fit = fixed if switched else fit_models(panel, train, x, count)
            keys = grid(evaluation.start, evaluation.stop)
            controls = count.loc[keys]
            probs = fit.predict(x.loc[keys], controls)
            if case.name == "strong" and train.fold == 1:
                fixed = fit
                first_forecast = probs.loc[SWITCH - 1]
            if switched:
                pd.testing.assert_frame_equal(
                    probs.loc[SWITCH - 1], first_forecast, check_exact=True
                )
            record_fold(panel, case.name, evaluation, fit, probs, controls, write)
