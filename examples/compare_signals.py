"""Measure synthetic five-session frequencies without training a model."""

import argparse

import numpy as np
import pandas as pd

from horizon_five.data.controls import (
    HORIZON,
    PLANTED_EFFECT,
    generate_control_market,
    high_volume_counts,
    reference_probability,
)
from horizon_five.data.market import DEFAULT_UNIVERSE
from horizon_five.data.synthetic import synthetic_sessions
from horizon_five.data.validation import validate_panel


def compare(sessions: int, seed: int, effect: float, runs: int = 1) -> pd.DataFrame:
    """Pool success counts across seeds, keeping each simulated history separate."""
    if sessions < 2 * HORIZON or runs < 1:
        raise ValueError("need at least 10 sessions per run and at least one run")
    calendar = synthetic_sessions(sessions)
    sizes = {"null": 0.0, "planted": effect, "reversed": -effect}
    n = np.zeros(HORIZON + 1, dtype=np.int64)
    hits = {name: np.zeros_like(n) for name in sizes}
    for run_seed in range(seed, seed + runs):
        for label, size in sizes.items():
            market = generate_control_market(sessions, seed=run_seed, effect=size)
            validate_panel(market.bars, sessions=calendar, symbols=tuple(DEFAULT_UNIVERSE))
            close = market.bars["close"].unstack("symbol").sort_index()
            # All three controls have exactly the same volume. Drop the four
            # warm-up dates and five unavailable outcomes BEFORE binarizing.
            start = HORIZON - 1
            counts = high_volume_counts(market.bars["volume"])
            k = counts.iloc[start:-HORIZON].to_numpy().astype(int).ravel()
            if label == "null":
                n += np.bincount(k, minlength=HORIZON + 1)
            current = close.iloc[start:-HORIZON].to_numpy()
            future = close.iloc[start + HORIZON :].to_numpy()
            up = (future > current).ravel()
            hits[label] += np.bincount(k[up], minlength=HORIZON + 1)

    result = pd.DataFrame(hits).div(np.where(n > 0, n, np.nan), axis=0)
    result.index.name = "high_days"
    result["n"] = n
    result["theory"] = [reference_probability(k, effect=effect) for k in range(HORIZON + 1)]
    return result[["n", "null", "planted", "theory", "reversed"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=int, default=10_009)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1, help="Consecutive seeds, pooled by count")
    parser.add_argument("--effect", type=float, default=PLANTED_EFFECT)
    args = parser.parse_args()
    try:
        result = compare(args.sessions, args.seed, args.effect, args.runs)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"SYNTHETIC | first seed {args.seed} | runs {args.runs} | log gap {args.effect:+.2%}")
    dates = args.sessions - 2 * HORIZON + 1
    print(f"{dates:,} forecast dates/run | {result.n.sum():,} stock-dates")
    print("Frequency of a positive five-session return. Theory applies to planted.")
    print(result.to_string(float_format="{:.2%}".format, na_rep="n/a"))
    rates = result[["null", "planted", "reversed"]]
    overall = rates.mul(result["n"], axis=0).sum() / result["n"].sum()
    print("Overall | " + " | ".join(f"{key} {value:.2%}" for key, value in overall.items()))
    print("Overlapping outcomes, shared market shocks. No ML model fitted.")


if __name__ == "__main__":
    main()
