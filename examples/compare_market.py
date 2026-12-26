"""Compare theoretical and realized correlations under a fixed synthetic regime."""

import argparse
from itertools import combinations
from math import sqrt
from statistics import mean

from horizon_five.data.market import BENCHMARK, FactorShares, generate_market


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--returns", type=int, default=252, help="Number of daily log returns")
    parser.add_argument("--market-share", type=float, default=0.36)
    parser.add_argument("--sector-share", type=float, default=0.25)
    args = parser.parse_args()
    if args.returns < 2:
        parser.error("At least two returns are required to estimate correlation.")
    shares = FactorShares(market=args.market_share, sector=args.sector_share)
    panel = generate_market(args.returns + 1, seed=args.seed, shares=shares)
    returns = panel.log_returns()
    corr = returns.corr()
    same, different = [], []
    for a, b in combinations(panel.sectors, 2):
        group = same if panel.sectors[a] == panel.sectors[b] else different
        group.append(corr.at[a, b])
    benchmark = [corr.at[s, BENCHMARK] for s in panel.sectors]

    print(f"SYNTHETIC | {len(panel.sectors)} stocks | {len(returns)} returns | seed {args.seed}")
    print(f"{'Mean pair correlation':<24} {'Theory':>8} {'Observed':>10}")
    for label, expected, observed in [
        ("Same sector", shares.market + shares.sector, mean(same)),
        ("Different sectors", shares.market, mean(different)),
        ("Stock and benchmark", sqrt(shares.market), mean(benchmark)),
    ]:
        print(f"{label:<24} {expected:>8.3f} {observed:>10.3f}")
    print()
    print(corr.round(3).to_string())


if __name__ == "__main__":
    main()
