"""Audit synthetic contributions against the original 60-session feature windows."""

import json
import sys
from pathlib import Path

import numpy as np

from horizon_five.explain import GROUPS
from horizon_five.features import FEATURES
from horizon_five.inference import SCHEDULE, predict_day
from horizon_five.persistence import fit_development
from horizon_five.pilot import SYMBOLS, development_pilot
from horizon_five.replay import RELEASE, read_release, schedule

DOCS = Path(__file__).resolve().parents[1] / "docs"


def reproduce() -> dict:
    """Recreate the reviewed projection only in an environment matching Phase 17B."""
    saved = read_release(DOCS)
    models = [model for model, _ in fit_development(DOCS, source_commit=saved["source_commit"])]
    if [m.model_version for m in models] != [r["version"] for r in saved["models"]]:
        raise ValueError(
            "Model IDs differ. Use the original replay environment for exact rebuilds."
        )
    pilot = development_pilot()
    inputs = {}
    for fold, day in SCHEDULE:
        history = pilot.history(day)
        x = history.features().values
        for decision in predict_day(models[fold - 1], history):
            inputs[decision.snapshot_id] = x.xs(decision.symbol, level="symbol").iloc[0].tolist()
    if set(inputs) != {row[4] for row in saved["forecasts"]}:
        raise ValueError("Expected the original signal-time snapshots")
    return {
        "replay": RELEASE,
        "models": [json.loads(m.serialize()) for m in models],
        "groups": {name: list(keys) for name, keys in GROUPS.items()},
        "inputs": inputs,
    }


def main() -> None:
    from horizon_five.contributions import decompose, read_evidence

    evidence = read_evidence(DOCS)
    if sys.argv[1:] == ["--exact"]:
        if reproduce() != evidence:
            raise ValueError("Exact reproduction changed")
        print("PASS | Exact model and input records reproduced")
    elif sys.argv[1:]:
        raise SystemExit("Usage: python examples/check_explanations.py [--exact]")
    replay = read_release(DOCS)
    schedules = {symbol: schedule(replay, symbol) for symbol in SYMBOLS}
    pilot = development_pilot()
    errors = []
    for i, (_, day) in enumerate(SCHEDULE):
        x = pilot.history(day).features().values
        for symbol in SYMBOLS:
            signal = schedules[symbol][i]
            result = decompose(evidence, signal, replay["models"][signal.fold - 1])
            if tuple(term.name for term in result.terms) != FEATURES:
                raise ValueError("Unexpected input order")
            raw = x.xs(symbol, level="symbol").iloc[0].to_numpy()
            np.testing.assert_allclose(raw, [t.value for t in result.terms], rtol=1e-10, atol=1e-10)
            errors.append(abs(result.probability - signal.probability))
    print(
        f"PASS | {len(errors)} synthetic forecasts | {len(errors) * len(FEATURES)} feature values"
    )
    print(f"PASS | Maximum absolute probability difference {max(errors):.3g}")
    print("OFFLINE | Seed 42 only | No outcomes used in explanations")


if __name__ == "__main__":
    main()
