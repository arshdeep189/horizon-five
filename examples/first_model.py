"""Run the Phase 3 logistic experiment on fictional equities only."""

import argparse

import pandas as pd

from horizon_five.data.controls import HORIZON
from horizon_five.lab import FIT_SESSIONS, SYMBOLS, TEST_DATES, run_trial


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    if args.seed < 0 or args.runs < 1:
        parser.error("Use a nonnegative first seed and at least one run")
    seeds = range(args.seed, args.seed + args.runs)
    scores = pd.concat([run_trial(seed) for seed in seeds], keys=seeds, names=["seed"])
    mean = scores.groupby(level="scenario", sort=False).mean()
    mean["wins"] = scores["delta"].lt(0).groupby(level="scenario").sum()
    train_dates = FIT_SESSIONS - (HORIZON - 1) - HORIZON
    print(f"SYNTHETIC ONLY | seeds {seeds[0]} through {seeds[-1]} | {len(SYMBOLS)} stocks")
    print(f"Per fit | {train_dates:,} train dates | {HORIZON} purged | {TEST_DATES:,} test dates")
    print("Mean across runs | p0 and p5 are fitted probabilities at 0 and 5 high-volume days")
    print(mean.to_string(float_format="{:.5f}".format))
    print("Log loss | delta = logistic minus baseline | lower is better")
    print("Wins count the runs with lower test log loss than the frequency baseline.")
    print("Last row reuses the planted fit on reversed test outcomes without retraining.")


if __name__ == "__main__":
    main()
