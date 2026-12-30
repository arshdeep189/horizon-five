"""Predeclared paired simulation design. Reading the plan generates no market data."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from horizon_five.baselines import LOGISTIC
from horizon_five.data.controls import HORIZON, PLANTED_EFFECT, REFERENCE_VOLUME
from horizon_five.data.market import FactorShares
from horizon_five.data.regimes import SIDEWAYS
from horizon_five.expansion.clock import FIRST, POLICY, SCHEMA, UNIVERSE, Clock
from horizon_five.experiments import EPSILON
from horizon_five.features import FEATURES

ENGINEERING_SEED = 42
SEEDS = tuple(range(160001, 160021))
CLOCK = Clock()
SWITCH = 1501
MODELS = ("frequency", "momentum", "half", "logistic", "count_logistic")
COUNT = "high_volume_count_5"
BOOTSTRAP_SEED = 160700
DRAWS = 5000
PROTOCOL_ID = "84a9e624c8eefbcda3cda16bfac03b985b7ab68e8d339d56eaa79c7bf1d36edb"


@dataclass(frozen=True, slots=True)
class Scenario:
    """Coefficients refer to the receiving opening gap, never the origin date."""

    name: str
    initial: float
    subsequent: float
    folds: int
    fit_source: str


SCENARIOS = (
    Scenario("null", 0.0, 0.0, 5, "null"),
    Scenario("weak", 0.0015, 0.0015, 5, "weak"),
    Scenario("strong", PLANTED_EFFECT, PLANTED_EFFECT, 5, "strong"),
    Scenario("disappearance", PLANTED_EFFECT, 0.0, 1, "strong"),
    Scenario("reversal", PLANTED_EFFECT, -PLANTED_EFFECT, 1, "strong"),
)


def protocol_text() -> str:
    """Serialize the actual shared constants, chronology and reporting decisions."""
    plan = CLOCK.blocks()
    shares = FactorShares()
    spec = {
        "version": "horizon-five/paired-development/v1",
        "scope": "synthetic development only",
        "engineering_seed_excluded": ENGINEERING_SEED,
        "seeds": SEEDS,
        "clock": CLOCK.identifier,
        "policy": POLICY,
        "first_signal": FIRST,
        "target": {
            "sessions": HORIZON,
            "positive": "strict increase between native closes",
            "cutoff": "08:30 Asia/Kolkata before next session",
            "receipt": "15 minutes after synthetic close",
            "purge": "require endpoint before exclusive role stop and receipt by its cutoff",
        },
        "folds_half_open": [
            {b.role: [b.start, b.stop] for b in plan[i : i + 3]} for i in range(0, len(plan), 3)
        ],
        "market": {
            "universe": dict(UNIVERSE),
            "regime": asdict(SIDEWAYS),
            "variance_shares": {**asdict(shares), "company": shares.company},
            "matched": "same shocks, native shares and MARKET within seed, no turnover screen",
            "volume_strictly_above": REFERENCE_VOLUME,
            "opening_log_gap": "+delta if high volume five sessions earlier, else -delta",
            "first_changed_open": SWITCH,
            "scenarios": [asdict(case) for case in SCENARIOS],
            "switch_comparison": "hold strong fold 1 fits fixed, compare same positions 1500..1694",
        },
        "models": {
            "required": MODELS,
            "feature_schema": SCHEMA,
            "logistic": FEATURES,
            "count_logistic": [COUNT],
            "count_window": "native volume, t-4 through t inclusive",
            "both_logistic": dict(LOGISTIC),
            "preprocessing": "independent StandardScaler fit on mature training rows each fold",
            "output": "raw probabilities, unused calibration block, class 1 at p >= 0.50",
            "frequency": "(training positives + 1) / (training rows + 2)",
            "momentum": "same smoothing by log_return_5 > 0, pooled fallback if absent",
            "half": 0.5,
            "analytic_check": "constant cases only, count probability for diagnostics only",
        },
        "evidence": {
            "loss": "natural log loss",
            "clip": EPSILON,
            "weight": "equal stocks within date, equal scored dates per path, equal seeds",
            "difference": "logistic minus frequency",
            "primary": "mean of paired strong difference minus null difference",
            "also_report": "strong difference and both component losses by seed",
            "summary": "all seed rows, mean, median, sample SD, strict negative wins and ties",
            "bootstrap": {
                "unit": "paired seed record in ascending seed order",
                "method": "PCG64 uniform with replacement, means, linear percentile",
                "draws": DRAWS,
                "seed": BOOTSTRAP_SEED,
                "quantiles": [0.025, 0.975],
                "decision": (
                    "negative improves relative loss, positive worsens, zero included inconclusive"
                ),
            },
            "secondary": [
                "weak",
                "momentum",
                "half",
                "count recovery",
                "switch minus strong fold 1",
                "Brier",
                "classification",
                "average precision",
                "ROC AUC",
                "reliability",
                "confidence contributions",
                "stock and sector slices",
            ],
        },
        "integrity": {
            "forecast_order": "persist each evaluation forecast grid before joining its labels",
            "require": "all scheduled seeds, cases, fits, models, keys, dates and mature labels",
            "failure": (
                "retain diagnostics, mark incomplete, suppress primary aggregate and interval"
            ),
            "forbidden": "replacement seeds, result-based selection, filling missing scores",
        },
    }
    return json.dumps(spec, indent=2, allow_nan=False) + "\n"


def verify_protocol(path: Path) -> str:
    """Require the pinned plan and the installed settings to agree, including on Windows."""
    expected = protocol_text()
    if hashlib.sha256(expected.encode("utf-8")).hexdigest() != PROTOCOL_ID:
        raise ValueError("Runtime settings differ from the paired protocol")
    if path.read_text(encoding="utf-8") != expected:
        raise ValueError("Paired protocol file differs from the registered specification")
    return PROTOCOL_ID
