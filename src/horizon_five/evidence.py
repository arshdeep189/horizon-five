"""Phase 14. Preserve development forecasts, inspect uncertainty and pin a synthetic plan."""

import json
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from horizon_five.data.calendar import CALENDAR_ID, sessions
from horizon_five.data.market import generate_market
from horizon_five.evaluation import REFERENCES, THRESHOLD, evaluate
from horizon_five.experiments import EPSILON, Run, date_scores
from horizon_five.features import FEATURES
from horizon_five.review import ALL_MODELS, PLAN_HASH
from horizon_five.stress import SEEDS, run_controls
from horizon_five.study import PROTOCOL, _losses, nominate
from horizon_five.trees import RECIPES, TOLERANCE
from horizon_five.uncertainty import BATCH, LENGTHS, REPLICATES, fold_sensitivity

EVIDENCE_HASH = "4955800199dc9e856a6fa54bbc0915c8e49e4576ea35b49b3d93b01724393e69"
LOCK_HASH = "fd9cbc985bd9b1700ae655a6f73749b84cc2fa0113ef441263bd5a0bbbc395aa"
FILES = {
    "tree-protocol.md": PROTOCOL,
    "calibration-protocol.md": PLAN_HASH,
    "uncertainty-protocol.md": EVIDENCE_HASH,
    "synthetic-lock.json": LOCK_HASH,
}
UNIVERSE = {"ALPHA": "ONE", "BETA": "TWO"}
CLOCK = sessions(date(2023, 1, 1), date(2023, 12, 31))
PILOT = CLOCK[104:164]


def read_lock(docs: Path) -> dict:
    """Reject protocol drift before replay. File hashes use UTF-8 and universal newlines."""
    texts = {}
    for name, digest in FILES.items():
        texts[name] = (docs / name).read_text(encoding="utf-8")
        if sha256(texts[name].encode()).hexdigest() != digest:
            raise ValueError(f"Frozen file changed: {name}")
    lock = json.loads(texts["synthetic-lock.json"])
    candidate = lock["candidate"]
    evaluation = lock["evaluation"]
    boot = evaluation["bootstrap"]
    recipe = next(r for r in RECIPES if r.name == candidate["recipe"])
    if (
        candidate["features"] != list(FEATURES)
        or candidate["parameters"] != recipe.parameters()
        or lock["protocols"] != {"tree": PROTOCOL, "calibration": PLAN_HASH}
        or lock["target"]["threshold"] != THRESHOLD
        or evaluation["references"] != list(REFERENCES)
        or evaluation["epsilon"] != EPSILON
        or lock["reserved_simulation"]["calendar"] != CALENDAR_ID
        or lock["reserved_simulation"]["universe"] != UNIVERSE
        or lock["development"]["control_seeds"] != list(SEEDS)
        or [boot["mean_sessions"], *boot["sensitivity"]] != list(LENGTHS)
        or (boot["replicates"], boot["batch"]) != (REPLICATES, BATCH)
    ):
        raise ValueError("Active configuration differs from the synthetic freeze")
    return lock


def regimes(benchmark: pd.Series) -> pd.Series:
    """Trailing 60-session price change. The first 60 timestamps have no regime."""
    if (
        not isinstance(benchmark.index, pd.DatetimeIndex)
        or not benchmark.index.equals(CLOCK[: len(benchmark)])
        or benchmark.name != "MARKET"
        or benchmark.attrs.get("is_synthetic") is not True
        or len(benchmark) <= 60
        or not np.isfinite(benchmark.to_numpy(dtype=float)).all()
        or (benchmark <= 0).any()
    ):
        raise ValueError("Expected consecutive, positive synthetic MARKET closes")
    ratio = benchmark / benchmark.shift(60)
    labels = np.select([ratio > 1.05, ratio < 0.95], ["UP", "DOWN"], default="SIDEWAYS")
    return pd.Series(labels, index=benchmark.index).where(ratio.notna())


def confidence(p: pd.Series) -> np.ndarray:
    """Use both tails directly so a down forecast of 0.30 lands on the 0.70 boundary."""
    high = (p <= 0.30) | (p >= 0.70)
    middle = (p <= 0.40) | (p >= 0.60)
    return np.select([high, middle], ["HIGH", "MID"], default="LOW")


def _group(rows: pd.DataFrame, name: str) -> dict:
    n = len(rows)
    dates = rows.index.get_level_values("date").nunique()
    p, y = rows[name], rows.target
    errors = int(((p >= THRESHOLD) != y).sum())
    loss = date_scores(y, p)["log_loss"] if n else None
    return {
        "n": n,
        "dates": dates,
        "sparse": dates < 20,
        "errors": errors,
        "accuracy": (n - errors) / n if n else None,
        "mean_confidence": float(np.maximum(p, 1 - p).mean()) if n else None,
        "positive_rate": float(y.mean()) if n else None,
        "mean_p": float(p.mean()) if n else None,
        "log_loss": loss,
        "paired": {
            ref: loss - date_scores(y, rows[ref])["log_loss"] if n else None for ref in REFERENCES
        },
    }


def _slices(rows: pd.DataFrame, name: str, trail: pd.Series) -> dict:
    keys = {
        "regime": (
            trail.reindex(rows.index.get_level_values("date")).to_numpy(),
            ("DOWN", "SIDEWAYS", "UP"),
        ),
        "confidence": (confidence(rows[name]), ("LOW", "MID", "HIGH")),
        "symbol": (rows.index.get_level_values("symbol"), tuple(UNIVERSE)),
        "fold": (rows.fold, (1, 2, 3, 4)),
    }
    return {
        axis: {str(k): _group(rows.loc[values == k], name) for k in levels}
        for axis, (values, levels) in keys.items()
    }


def _verify(run: Run, market: pd.Series) -> dict:
    meta, f = run.manifest, run.evaluation
    if (
        meta.get("experiment") != "horizon-five/calibration/v1"
        or meta.get("source_protocol") != PROTOCOL
        or meta.get("protocol_sha256_lf") != PLAN_HASH
        or meta.get("horizon") != 5
        or meta.get("calendar") != CALENDAR_ID
        or meta.get("features") != list(FEATURES)
        or meta.get("configurations")
        != {r.name: {"family": r.family, "parameters": r.parameters()} for r in RECIPES}
    ):
        raise ValueError("Require the original Phase 13 synthetic review")
    reference = generate_market(164, seed=42, universe=UNIVERSE).benchmark
    reference.index = CLOCK[:164]
    if market.attrs.get("seed") != 42 or not reference.equals(market):
        raise ValueError("Benchmark does not reproduce the development fixture")
    expected = pd.MultiIndex.from_product([PILOT, list(UNIVERSE)], names=["date", "symbol"])
    expected_reason = np.where(np.arange(60) % 15 < 10, "USED", "OVERLAP")
    if (
        not f.index.equals(expected)
        or f.fold.tolist() != np.repeat([1, 2, 3, 4], 30).tolist()
        or f.label_end.tolist() != CLOCK[109:169].strftime("%Y-%m-%d").repeat(2).tolist()
        or f.reason.tolist() != expected_reason.repeat(2).tolist()
        or f[list(ALL_MODELS) + [r.name for r in RECIPES]].isna().any().any()
    ):
        raise ValueError("Incomplete forecasts or incorrect session, endpoint or scoring mask")
    scores = evaluate(run, ALL_MODELS)
    overall = scores["overall"]["models"]
    if (
        [item["fold"] for item in meta["folds"]] != [1, 2, 3, 4]
        or any(item["chosen"]["logistic"] != "lr_1" for item in meta["folds"])
        or not f.logistic.equals(f.lr_1)
        or nominate(_losses(f)) != "lr_1"
        or meta["summary"]["logistic"]["development_preference"] != "raw"
        or overall["logistic_policy"]["log_loss"] - overall["logistic"]["log_loss"] < -TOLERANCE
    ):
        raise ValueError("Original decisions disagree with the frozen candidate")
    return scores


def _compare(pair: dict) -> dict:
    delta = pd.Series({pd.Timestamp(t): d["log_loss"] for t, d in pair["daily"].items()})
    delta.index = PILOT.get_indexer(delta.index)
    return {**fold_sensitivity(delta), "brier": pair["brier"]}


def run_evidence(run: Run, market: pd.Series, docs: Path) -> Run:
    """Audit the prior replay without changing predictions or refitting on evaluation data."""
    lock = read_lock(docs)
    trail = regimes(market)
    scores = _verify(run, market)
    pairs = scores["overall"]["paired"]
    rows = run.evaluation.loc[run.evaluation.target.notna()]
    models = [m for m in ALL_MODELS if m not in REFERENCES]
    evidence = {
        "comparisons": {m: {r: _compare(pairs[m][r]) for r in REFERENCES} for m in models},
        "groups": {m: _slices(rows, m, trail) for m in models},
        "controls": run_controls(),
    }
    manifest = {
        **run.manifest,
        "experiment": "horizon-five/uncertainty/v1",
        "protocol_sha256_lf": EVIDENCE_HASH,
        "protocol_files_sha256_lf": dict(FILES),
        "freeze": lock,
        "fixture": {
            "name": "phase9",
            "seed": 42,
            "symbols": list(UNIVERSE),
            "volume_multiplier": 30,
        },
        "scores": scores,
        "evidence": evidence,
    }
    return Run(run.evaluation, run.calibration, manifest)
