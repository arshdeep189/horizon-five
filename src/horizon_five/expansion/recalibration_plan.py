"""Predetermined synthetic calibration experiment. Loading the plan generates no paths."""

import hashlib
import json
from pathlib import Path

from horizon_five.baselines import LOGISTIC
from horizon_five.calibration import CLIP, FALLBACKS, SETTINGS
from horizon_five.data.controls import HORIZON
from horizon_five.evaluation import EDGES
from horizon_five.expansion.clock import Block
from horizon_five.expansion.protocol import (
    CLOCK,
    DRAWS,
    ENGINEERING_SEED,
    PROTOCOL_ID,
    verify_protocol,
)
from horizon_five.expansion.selection_plan import CASES
from horizon_five.experiments import EPSILON
from horizon_five.features import FEATURES
from horizon_five.trees import TOLERANCE

STUDY_SEEDS = tuple(range(162001, 162021))
RESAMPLE_SEED = 162700
BLOCKS = CLOCK.blocks()
FOLDS = tuple(zip(BLOCKS[::3], BLOCKS[1::3], BLOCKS[2::3], strict=True))
PLAN_ID = "88919210959c595e21092dc4061d7f7fe8e7d47e38688e33d745de90de5f5369"


def boundaries(fold: int) -> tuple[Block, Block, Block]:
    """The caller chooses a fold number, never its boundaries."""
    if type(fold) is not int or not 1 <= fold <= len(FOLDS):
        raise ValueError("Unknown recalibration fold")
    return FOLDS[fold - 1]


def plan_text() -> str:
    """Serialize the active settings, including fallback and comparison rules."""
    spec = {
        "schema": "horizon-five/recalibration-development/v1",
        "source_revision": "e9eedee74a55ca26dbb406836df20d2852b8a11e",
        "scope": "synthetic development after Phase 16F, no real or locked evaluations",
        "inherits_clock_generator_and_target": PROTOCOL_ID,
        "engineering_only": ENGINEERING_SEED,
        "seeds_in_order": STUDY_SEEDS,
        "matched_constant_effects": {c.name: c.initial for c in CASES},
        "folds_half_open": [{b.role: [b.start, b.stop] for b in stages} for stages in FOLDS],
        "purge_each_role": HORIZON,
        "base": {
            "columns": FEATURES,
            "scaler": "StandardScaler on mature training rows only",
            "fixed_logistic": dict(LOGISTIC),
            "frequency": "(training positives + 1) / (training rows + 2)",
            "reuse": "one base fit scores calibration and evaluation, no refit or selection",
        },
        "policy": {
            "input": "intercept plus slope times log odds of clipped raw probability",
            "input_clip": CLIP,
            "sigmoid": SETTINGS,
            "fit": "one unweighted pooled fit per fold on mature calibration rows only",
            "identity_fallback": FALLBACKS,
            "comparison": "retain every fallback and every raw forecast",
            "order": "save forecasts before labels in each block, freeze map before evaluation",
        },
        "analysis": {
            "primary": "weak case mean paired policy minus raw natural log loss",
            "clip_loss_only": EPSILON,
            "weight": "equal stocks per date, dates per path, then complete seeds",
            "interval": {
                "unit": "20 entire seed differences, ascending order, sample with replacement",
                "draws": DRAWS,
                "rng": "PCG64",
                "seed": RESAMPLE_SEED,
                "linear_quantiles": [0.025, 0.975],
                "rule": "negative favors policy, positive favors raw, touching zero inconclusive",
            },
            "minimum_mean_gain_exclusive": TOLERANCE,
            "preference": "policy only if upper bound < 0 and mean < -minimum gain, else raw",
            "secondary": [
                "raw, policy, frequency log loss and Brier across all three cases",
                "all path differences, wins, ties, mean, median and sample standard deviation",
                "mapping coefficients and status counts including exact identity fallbacks",
                "raw and policy joint diagnostic intercept and slope per path, report unavailable",
                "reliability on common evaluation rows, diagnostic only",
            ],
            "bin_edges": EDGES,
            "failure": "withhold aggregate on incomplete evidence, no substitution or retuning",
        },
    }
    return json.dumps(spec, indent=2, allow_nan=False) + "\n"


def verify_plan(path: Path) -> str:
    """Compare both the runtime settings and the published specification, accepting CRLF."""
    verify_protocol(path.with_name("paired-protocol.json"))
    text = plan_text()
    if hashlib.sha256(text.encode()).hexdigest() != PLAN_ID:
        raise ValueError("Runtime calibration settings differ from registration")
    if path.read_text(encoding="utf-8") != text:
        raise ValueError("Calibration protocol differs from registration")
    return PLAN_ID
