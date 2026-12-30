"""Bounded, chronological candidate search for the synthetic weak-signal question."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from horizon_five.data.controls import HORIZON
from horizon_five.expansion.clock import FIRST, Block
from horizon_five.expansion.protocol import (
    CLOCK,
    DRAWS,
    ENGINEERING_SEED,
    PROTOCOL_ID,
    SCENARIOS,
    verify_protocol,
)
from horizon_five.experiments import EPSILON
from horizon_five.features import FEATURES
from horizon_five.trees import RECIPES, TOLERANCE, Recipe

DEVELOPMENT_SEEDS = tuple(range(161001, 161021))
SELECTION_RNG = 161700
CASES = SCENARIOS[:3]
VOLUME = "relative_volume_20"
OUTER = CLOCK.blocks()[::3]
WIDTH = 200
RECENT = 500
SELECTION_ID = "7eba7e38c84a8f2876a447fe0080e2738b68bc4a3a60a51deb1ce38c5789ad46"


@dataclass(frozen=True, slots=True)
class Candidate:
    """One intervention relative to the eleven-feature expanding logistic reference."""

    name: str
    recipe: Recipe
    columns: tuple[str, ...] = FEATURES
    recent: int | None = None

    def start(self, stop: int) -> int:
        """The window length counts scheduled positions before the five-date purge."""
        return FIRST if self.recent is None else stop - self.recent


_RECIPES = {r.name: r for r in RECIPES}
_REFERENCE = _RECIPES["lr_1"]
MENU = (
    Candidate("reference", _REFERENCE),
    Candidate("lr_c_0.0001", Recipe("lr_0.0001", "logistic", 0.0001)),
    Candidate("lr_c_0.001", Recipe("lr_0.001", "logistic", 0.001)),
    Candidate("volume_only", _REFERENCE, (VOLUME,)),
    Candidate("without_volume", _REFERENCE, tuple(k for k in FEATURES if k != VOLUME)),
    Candidate("recent_500", _REFERENCE, recent=RECENT),
    Candidate("forest_2", _RECIPES["rf_2"]),
    Candidate("boost_1", _RECIPES["xgb_1"]),
)
NAMES = tuple(item.name for item in MENU)


def outer_training(fold: int) -> Block:
    if type(fold) is not int or not 1 <= fold <= len(OUTER):
        raise ValueError("Unknown outer fold")
    return OUTER[fold - 1]


def inner_windows(fold: int) -> tuple[Block, ...]:
    """Both holdouts end within outer training. The last endpoint is B minus one."""
    stop = outer_training(fold).stop
    return tuple(Block(fold, "evaluation", end - WIDTH, end) for end in (stop - WIDTH, stop))


def selection_text() -> str:
    """Pin the actual package settings as well as the analysis and stopping rules."""
    plan = {
        "schema": "horizon-five/nested-development/v1",
        "source_revision": "7effde0ee67881b15e1dfee53f12b78360d9d646",
        "inherits_clock_generator_and_target": PROTOCOL_ID,
        "scope": "synthetic development after observing Phase 16E",
        "engineering_only": ENGINEERING_SEED,
        "seeds_in_order": DEVELOPMENT_SEEDS,
        "cases": {case.name: case.initial for case in CASES},
        "pairing": "same shocks within each seed, select separately per case and outer fold",
        "folds": [
            {
                "fold": training.fold,
                "outer_training": [training.start, training.stop],
                "inner_validation": [[b.start, b.stop] for b in inner_windows(training.fold)],
                "reserved_calibration": [training.stop, training.stop + WIDTH],
                "outer_evaluation": [training.stop + WIDTH, training.stop + 2 * WIDTH],
            }
            for training in OUTER
        ],
        "purge": HORIZON,
        "boundaries": "half-open, endpoints strictly before stop and available by its cutoff",
        "feature_order": FEATURES,
        "menu_in_tie_order": [
            {
                "name": item.name,
                "family": item.recipe.family,
                "settings": item.recipe.parameters(),
                "features": "all" if item.columns == FEATURES else item.columns,
                "recent_positions_before_purge": item.recent,
            }
            for item in MENU
        ],
        "inputs": "logistic StandardScaler on each fit only, raw trees, no count or scenario",
        "selection": {
            "loss": "natural log loss, equal stocks per date, equal dates across both windows",
            "clip": EPSILON,
            "tolerance": TOLERANCE,
            "winner": "first candidate within tolerance of unrounded global minimum",
            "calibration": "reserved and unused",
            "refit": "all eight on outer training, selector copies its chosen column",
            "benchmark": "expanding mature training positives plus one over rows plus two",
            "class_threshold": 0.5,
        },
        "budget": {
            "inner_fits_per_decision": 2 * len(MENU),
            "outer_fits_per_decision": len(MENU),
            "decisions": len(DEVELOPMENT_SEEDS) * len(CASES) * len(OUTER),
            "stop": "fixed menu and complete scheduled folds, no extensions or early stopping",
        },
        "report": {
            "primary": "weak case selected policy minus reference log loss, mean across seeds",
            "unit": "equal stocks per date, dates per path, then whole paired seed records",
            "interval": {
                "draws": DRAWS,
                "rng": SELECTION_RNG,
                "method": "PCG64 uniform replacement, paired seed means, linear percentiles",
                "quantiles": [0.025, 0.975],
                "rule": "below zero favors selection, above favors reference, touch inconclusive",
            },
            "secondary": [
                "selected minus frequency and reference in all cases",
                "fixed candidate losses against reference, Brier scores, choice counts",
                "per-seed differences, negative counts, ties, mean, median and sample SD",
            ],
            "failure": "retain audit, no substitution, withhold study aggregate and interval",
            "invalid": "missing keys, chronology error, failed fit, nonconvergence or bad forecast",
        },
    }
    return json.dumps(plan, indent=2, allow_nan=False) + "\n"


def verify_selection(path: Path) -> str:
    """Reject a modified plan, changed settings or drift in the inherited protocol."""
    verify_protocol(path.with_name("paired-protocol.json"))
    text = selection_text()
    if hashlib.sha256(text.encode()).hexdigest() != SELECTION_ID:
        raise ValueError("Runtime settings differ from the selection protocol")
    if path.read_text(encoding="utf-8") != text:
        raise ValueError("Selection protocol differs from the pinned specification")
    return SELECTION_ID
