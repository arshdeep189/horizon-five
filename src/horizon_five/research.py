"""Read reviewed aggregate scores only. No fitting, market access or receipt lookup."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from horizon_five.replay import RELEASE, STOCKS

DEVELOPMENT = "65dbab67a06be6ec3ef49582a40000798c083b593948f095bb0fc608e7413817"
LOCKED = "47392618d00665da8e654bd8a438508abd025a3bddcce305503aaaa2a2521bc6"
BINS = ("0–20%", "20–40%", "40–60%", "60–80%", "80–100%")
LEVELS = (("LOW", "50–60%"), ("MID", "60–70%"), ("HIGH", "70–100%"))
STOCK_FILTERS = ("Both", *STOCKS)
FOLDS = ("All folds", "Fold 1", "Fold 2", "Fold 3", "Fold 4")


def _reviewed(docs: Path, name: str, digest: str) -> dict:
    path = docs / name
    if any(p.is_symlink() or p.is_junction() for p in (docs, path)) or not path.is_file():
        raise ValueError("Missing reviewed study")
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(content).hexdigest() != digest:
        raise ValueError("Changed study")
    return json.loads(content)


def read_locked(docs: Path) -> dict:
    """The published model-card excerpt is independent of the development replay."""
    return _reviewed(docs, "research-locked.json", LOCKED)


def read_development(docs: Path) -> dict:
    data = _reviewed(docs, "research-development.json", DEVELOPMENT)
    if data["replay"] != RELEASE:
        raise ValueError("Replay version mismatch")
    return data


@dataclass(frozen=True, slots=True)
class Band:
    """The observed event is a rise for calibration and a correct class for confidence."""

    label: str
    count: int
    dates: int
    estimate: float | None
    events: int

    @property
    def observed(self) -> float | None:
        return self.events / self.count if self.count else None


def bands(panel: dict, diagnostic: str) -> tuple[Band, ...]:
    """Keep empty bins visible. Recover counts from six-decimal rates for n <= 200."""
    if diagnostic == "Calibration":
        return tuple(
            Band(
                label,
                b["n"],
                b["dates"],
                b["mean_p"],
                round(b["positive_rate"] * b["n"]) if b["n"] else 0,
            )
            for label, b in zip(BINS, panel["reliability"], strict=True)
        )
    if diagnostic == "Confidence":
        rows = panel["confidence"]
        return tuple(
            Band(label, g["n"], g["dates"], g["mean_confidence"], g["n"] - g["errors"])
            for key, label in LEVELS
            for g in (rows[key],)
        )
    raise ValueError("Unknown diagnostic")
