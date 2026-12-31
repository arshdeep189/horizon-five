"""Exact log-odds contributions for the reviewed raw logistic replay."""

import json
import math
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from horizon_five.replay import RELEASE, Signal

EVIDENCE = "68ab7061b777b855dbb627ef0b7d70d2cf29fe2bc47f550b4253bbc9caa14dda"


def read_evidence(docs: Path) -> dict:
    """Accept only the matching, reviewed JSON record, including on CRLF checkouts."""
    path = docs / "forecast-explanations.json"
    if any(p.is_symlink() or p.is_junction() for p in (docs, path)) or not path.is_file():
        raise ValueError("Missing explanation evidence")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != EVIDENCE:
        raise ValueError("Unexpected explanation evidence")
    evidence = json.loads(raw)
    if evidence["replay"] != RELEASE:
        raise ValueError("Different replay release")
    return evidence


def _sigmoid(score: float) -> float:
    tail = math.exp(-abs(score))
    return (1.0 if score >= 0 else tail) / (1.0 + tail)


@dataclass(frozen=True, slots=True)
class Term:
    """One observed input with the scaler and coefficient fitted on its training fold."""

    name: str
    value: float
    mean: float
    scale: float
    weight: float

    @property
    def z(self) -> float:
        return (self.value - self.mean) / self.scale

    @property
    def contribution(self) -> float:
        return self.z * self.weight


@dataclass(frozen=True, slots=True)
class Explanation:
    intercept: float
    terms: tuple[Term, ...]
    groups: tuple[tuple[str, float], ...]

    @property
    def score(self) -> float:
        return self.intercept + math.fsum(t.contribution for t in self.terms)

    @property
    def probability(self) -> float:
        return _sigmoid(self.score)

    @property
    def baseline(self) -> float:
        """All standardized inputs zero, keeping the intercept."""
        return _sigmoid(self.intercept)

    def at_mean(self, name: str) -> float:
        """Reset one standardized input to zero with all other terms fixed."""
        contributions = {t.name: t.contribution for t in self.terms}
        return _sigmoid(self.score - contributions[name])


def decompose(evidence: dict, signal: Signal, model: dict) -> Explanation:
    """Bind a replay signal to its original fitted model and unrounded input snapshot."""
    fitted = evidence["models"][signal.fold - 1]
    canonical = json.dumps(fitted, sort_keys=True, separators=(",", ":"), allow_nan=False)
    start, stop = fitted["valid_signals"]
    if (
        sha256(canonical.encode()).hexdigest() != model["version"]
        or signal.fold != fitted["fold_id"]
        or not start <= signal.day.isoformat() < stop
        or fitted["training_snapshot_id"] != model["training_snapshot_id"]
    ):
        raise ValueError("Mismatched replay model or validity window")
    values = evidence["inputs"].get(signal.snapshot)
    if values is None or not all(math.isfinite(v) for v in values):
        raise ValueError("Missing or invalid signal inputs")
    terms = tuple(
        Term(*row)
        for row in zip(
            fitted["features"],
            values,
            fitted["mean"],
            fitted["scale"],
            fitted["coefficients"],
            strict=True,
        )
    )
    parts = {t.name: t.contribution for t in terms}
    groups = evidence["groups"]
    if sorted(k for names in groups.values() for k in names) != sorted(parts):
        raise ValueError("Each input must appear in one group")
    totals = tuple((label, math.fsum(parts[k] for k in names)) for label, names in groups.items())
    result = Explanation(fitted["intercept"], terms, totals)
    if (
        not math.isclose(result.probability, signal.probability, rel_tol=0, abs_tol=1e-12)
        or (result.probability >= 0.5) != signal.up
    ):
        raise ValueError("Contributions do not reproduce the saved forecast")
    return result
