"""Read-only projections of the published synthetic development records."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from json import loads
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

import numpy as np

# Pin the reviewed public summaries independently of the private archive receipts.
_DIGESTS = {
    "selection": "2cdd03e0538a889cd7c61a394d1f5c4ad54f7aaa2bc02be7245551218c4a742f",
    "recalibration": "562adce5a0e1c8fc7e655aaf61928efa9aaaad54b2b0b95289228fcc9bbc8354",
}
SIGNALS = ("null", "weak", "strong")
METRICS = ("Log loss", "Brier score")
LABELS = {
    "reference": "Fixed logistic",
    "lr_c_0.0001": "Logistic · C = 0.0001",
    "lr_c_0.001": "Logistic · C = 0.001",
    "volume_only": "Relative volume only",
    "without_volume": "Without volume",
    "recent_500": "Recent 500 sessions",
    "forest_2": "Random forest",
    "boost_1": "XGBoost",
    "FITTED": "Sigmoid fitted",
    "NONPOSITIVE_SLOPE": "Raw fallback",
}


class PathScore(NamedTuple):
    """One independent simulation. Aggregate differences retain published precision."""

    seed: int
    policy: float
    reference: float
    frequency: float
    difference: float


@dataclass(frozen=True, slots=True)
class Experiment:
    study: str
    signal: str
    metric: str
    receipt: str
    protocol: str
    paths: tuple[PathScore, ...]
    decisions: tuple[tuple[str, int], ...]
    interval: tuple[float, float] | None

    @property
    def mean(self) -> float:
        return fmean(p.difference for p in self.paths)

    @property
    def wins(self) -> int:
        return sum(p.difference < 0 for p in self.paths)

    @property
    def ties(self) -> int:
        return sum(p.difference == 0 for p in self.paths)

    @property
    def names(self) -> tuple[str, str, str]:
        if self.study == "selection":
            return "Selected model", "Fixed logistic", "Historical frequency"
        return "Sigmoid policy", "Raw logistic", "Historical frequency"

    def records(self) -> list[dict]:
        """Plain rows for interactive inspection and a small synthetic-only export."""
        return [
            {
                "scope": "synthetic development",
                "study": self.study,
                "signal": self.signal,
                "metric": self.metric,
                **p._asdict(),
                "receipt": self.receipt,
                "protocol": self.protocol,
            }
            for p in self.paths
        ]


def explore(docs: Path, study: str, signal: str, metric: str) -> Experiment:
    """Accept only two exact public files, including on Windows CRLF checkouts."""
    if study not in _DIGESTS or signal not in SIGNALS or metric not in METRICS:
        raise ValueError("Unknown comparison")
    path = docs / f"{study}-by-seed.json"
    if any(p.is_symlink() or p.is_junction() for p in (docs, path)) or not path.is_file():
        raise ValueError("Expected a local study file")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != _DIGESTS[study]:
        raise ValueError("Study file changed")
    data = loads(raw)
    subset = sorted((p for p in data["paths"] if p["case"] == signal), key=lambda p: p["seed"])
    scores = []
    counts: Counter[str] = Counter()
    for p in subset:
        if study == "selection":
            prefix = "loss" if metric == "Log loss" else "brier"
            values = [
                p[f"{prefix}_{key}"]
                for key in ("selected", "reference", "frequency", "selected_vs_reference")
            ]
            counts.update(p[f"fold_{j}"] for j in range(1, 6))
        else:
            group = p["log_loss" if metric == "Log loss" else "brier"]
            values = [group[key] for key in ("policy", "raw", "frequency", "policy_minus_raw")]
            counts.update(item["status"] for item in p["mappings"])
        scores.append(PathScore(p["seed"], *values))

    interval = None
    if signal == "weak" and metric == "Log loss":
        rng = np.random.Generator(np.random.PCG64(161700 if study == "selection" else 162700))
        draws = rng.choice([p.difference for p in scores], size=(5000, len(scores)))
        low, high = np.quantile(draws.mean(axis=1), [0.025, 0.975], method="linear")
        interval = float(low), float(high)
    return Experiment(
        study,
        signal,
        metric,
        data["receipt"],
        data["protocol"],
        tuple(scores),
        tuple((LABELS[name], n) for name, n in counts.most_common()),
        interval,
    )
