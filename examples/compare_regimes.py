"""Compare four fictional histories using exactly the same shocks."""

import argparse

import numpy as np

from horizon_five.data.regimes import BEARISH, BULLISH, HIGH_VOLATILITY, SIDEWAYS
from horizon_five.data.synthetic import generate_ohlcv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    scenarios = {
        "Bullish": BULLISH,
        "Sideways": SIDEWAYS,
        "Bearish": BEARISH,
        "High volatility": HIGH_VOLATILITY,
    }
    print(f"SYNTHETIC | seed {args.seed} | 252 sessions | starting price 100")
    print(f"{'Scenario':<17} {'Drift':>8} {'Vol target':>11} {'Vol sample':>11} {'Close':>10}")
    for name, regime in scenarios.items():
        bars = generate_ohlcv(252, seed=args.seed, regime=regime)
        # Include the first session's move from the reference price.
        prices = np.r_[100.0, bars["close"]]
        log_returns = np.diff(np.log(prices))
        print(
            f"{name:<17} {regime.drift:>8.2%} {regime.volatility:>11.2%}"
            f" {log_returns.std(ddof=1):>11.2%} {prices[-1]:>10.2f}"
        )

    before = generate_ohlcv(60, seed=args.seed)
    after = generate_ohlcv(120, seed=args.seed, switches={61: HIGH_VOLATILITY})
    print(f"First 60 bars identical after a session 61 switch? {before.equals(after.iloc[:60])}")


if __name__ == "__main__":
    main()
