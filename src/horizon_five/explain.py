"""Post-forecast checks of fixed raw models. Perturbations never feed a forecast."""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from horizon_five.data.calendar import sessions
from horizon_five.evaluation import THRESHOLD
from horizon_five.experiments import date_scores
from horizon_five.trees import Recipe, _positive
from horizon_five.walk_forward import Block, PreparedFold, _schema

GROUPS = {
    "returns": ("log_return_1", "log_return_5", "log_return_20", "lag_return_1"),
    "trend": ("sma_distance_20", "rsi_centered_14"),
    "risk": ("volatility_20", "atr_ratio_14"),
    "volume": ("relative_volume_20",),
    "market": ("market_return_5", "market_return_20"),
}


def exchange_blocks(x: pd.DataFrame, group: str) -> pd.DataFrame:
    """Exchange two complete consecutive five-session blocks across all symbols together."""
    _schema(x)
    days = x.index.get_level_values("date").unique()
    symbols = x.index.get_level_values("symbol").unique()
    if (
        len(days) != 10
        or not days.equals(sessions(days[0].date(), days[-1].date()))
        or not x.index.equals(pd.MultiIndex.from_product([days, symbols]))
    ):
        raise ValueError("Require ten consecutive, balanced scored sessions")
    cols = list(GROUPS[group])
    changed = x.copy()
    changed[cols] = np.roll(x[cols].to_numpy(), 5 * len(symbols), axis=0)
    return changed


def correlations(fit: Block) -> list[dict]:
    """Report each training Pearson pair once. Constant columns give null."""
    table = fit.x.corr()
    pairs = []
    for i, left in enumerate(table.columns):
        for right in table.columns[i + 1 :]:
            value = table.loc[left, right]
            pairs.append({"a": left, "b": right, "r": float(value) if pd.notna(value) else None})
    return pairs


def worst_error(target: pd.Series, p: pd.Series) -> dict | None:
    """Choose the most confidently incorrect scored prediction, ties in index order."""
    wrong = p.ge(THRESHOLD).ne(target.astype(bool))
    if not wrong.any():
        return None
    key = (p - target.astype(float)).abs().loc[wrong].idxmax()
    return {
        "date": key[0].date().isoformat(),
        "symbol": key[1],
        "target": int(target.loc[key]),
        "p": float(p.loc[key]),
    }


def _refit(recipe: Recipe, fit: Block, drop: tuple[str, ...] = ()):
    model = recipe.build()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(fit.x.drop(columns=list(drop)), fit.y.to_numpy(dtype=int))
    return model


def _linear(model, x: pd.DataFrame, error: dict | None) -> dict:
    linear = model.named_steps["model"]
    weights = linear.coef_[0]
    result = {
        "intercept": float(linear.intercept_[0]),
        "coefficients": dict(zip(x.columns, weights.tolist(), strict=True)),
    }
    if error is not None:
        key = (pd.Timestamp(error["date"]), error["symbol"])
        z = model.named_steps["scale"].transform(x.loc[[key]])[0]
        result["error_contributions"] = dict(zip(x.columns, (z * weights).tolist(), strict=True))
    return result


def explain_family(recipe: Recipe, fold: PreparedFold, raw: pd.Series, reserved: pd.Series) -> dict:
    """Replay the fitted recipe and measure group effects on scored evaluation rows only."""
    model = _refit(recipe, fold.fit)
    for part, expected in ((fold.evaluation, raw), (fold.calibration, reserved)):
        if not expected.index.equals(part.x.index) or not np.allclose(
            _positive(model, part.x), expected.to_numpy(), rtol=0, atol=1e-10
        ):
            raise ValueError("Refit disagrees with the original probability ledger")
    target = fold.evaluation.y.dropna()
    x = fold.evaluation.x.loc[target.index]
    p = raw.loc[target.index]
    loss = date_scores(target, p)["log_loss"]
    error = worst_error(target, p)
    effects = {}
    for group, cols in GROUPS.items():
        ablated = _refit(recipe, fold.fit, cols)
        reduced = pd.Series(_positive(ablated, x.drop(columns=list(cols))), index=x.index)
        swapped = pd.Series(_positive(model, exchange_blocks(x, group)), index=x.index)
        effects[group] = {
            "ablation": date_scores(target, reduced)["log_loss"] - loss,
            "exchange": date_scores(target, swapped)["log_loss"] - loss,
        }
    result = {"worst_error": error, "effects": effects}
    if recipe.family == "logistic":
        result["linear"] = _linear(model, x, error)
    return result
