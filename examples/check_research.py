"""Audit the public research panels. The locked receipt check is read-only and opt-in."""

import argparse
from math import isclose
from pathlib import Path

from horizon_five.baselines import MODELS
from horizon_five.evaluation import REFERENCES, _section
from horizon_five.evidence import _group, confidence
from horizon_five.experiments import run_baselines
from horizon_five.replay import RELEASE, STOCKS, read_release, schedule

ROOT = Path(__file__).resolve().parents[1]
BANDS = ("LOW", "MID", "HIGH")
METRICS = (
    "log_loss",
    "brier",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
    "pr_auc",
)


def rounded(value):
    """The original model card reports six decimal places."""
    return None if value is None else float(f"{value:.6f}")


def panel(scores: dict, bands: dict) -> dict:
    """Use the same projection for the old card and new development summaries."""
    models = scores["models"]
    raw = models["logistic"]
    return {
        **{key: scores[key] for key in ("forecasts", "scored", "dates", "positives")},
        "metrics": {name: {k: rounded(models[name][k]) for k in METRICS} for name in MODELS},
        "gaps": {ref: rounded(scores["paired"]["logistic"][ref]["log_loss"]) for ref in REFERENCES},
        "confusion": raw["confusion"],
        "reliability": [
            {
                "n": b["n"],
                "dates": b["dates"],
                "mean_p": rounded(b["mean_p"]),
                "positive_rate": rounded(b["positive_rate"]),
            }
            for b in raw["reliability"]
        ],
        "confidence": {
            name: {
                "n": g["n"],
                "dates": g["dates"],
                "errors": g["errors"],
                "mean_confidence": rounded(g["mean_confidence"]),
            }
            for name, g in bands.items()
        },
    }


def development(docs: Path) -> dict:
    """Cross-check the original benchmark procedure against every released decision."""
    from check_walk_forward import experiment

    data = read_release(docs)
    ledger = run_baselines(*experiment()).evaluation.copy()
    signals = {(s.day, stock): s for stock in STOCKS for s in schedule(data, stock)}
    if len(ledger) != len(signals) or not ledger.index.is_unique:
        raise ValueError("Different replay grid")
    original = []
    for (stamp, stock), row in ledger.iterrows():
        s = signals[stamp.date(), stock]
        if (
            s.fold != row.fold
            or s.excluded != (row.reason == "OVERLAP")
            or (row.reason == "USED") != (not s.excluded)
            or s.endpoint.isoformat() != row.label_end
            or not isclose(row.logistic, s.probability, rel_tol=0, abs_tol=1e-8)
            or (row.logistic >= 0.5) != s.up
        ):
            raise ValueError("Replay and development ledger differ")
        original.append(s.probability)
    # Avoid platform-specific optimizer drift in the published numeric projection.
    ledger["logistic"] = original
    panels = {}
    for stock in ("Both", *STOCKS):
        stocks = ledger.index.get_level_values("symbol")
        sub = ledger if stock == "Both" else ledger.loc[stocks == stock]
        panels[stock] = {}
        for fold in range(5):
            f = sub.loc[sub.fold == fold] if fold else sub
            rows = f.loc[f.reason == "USED"]
            band = confidence(rows.logistic)
            slices = {k: _group(rows.loc[band == k], "logistic") for k in BANDS}
            panels[stock][str(fold)] = panel(_section(f, MODELS), slices)
    return {"replay": RELEASE, "panels": panels}


def verify_locked(run, public: dict) -> None:
    """Compare only aggregates transcribed from the original six-decimal card."""
    summary = run.summary
    if (
        run.receipt_id != public["receipt"]
        or run.attempt["lock_sha256"] != public["protocol"]
        or run.attempt["locked"] is not True
        or run.attempt["seed"] != public["seed"]
        or summary["missing_dates"]
    ):
        raise ValueError("Different or incomplete locked evidence")
    expected = panel(summary["scores"], summary["slices"]["confidence"])
    intervals = {
        ref: [rounded(v) for v in summary["comparisons"][ref]["intervals"]["20"]]
        for ref in REFERENCES
    }
    if expected != public["panel"] or intervals != public["intervals"]:
        raise ValueError("Public aggregates differ from the completed study")


def main() -> None:
    from horizon_five.research import read_development, read_locked

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-locked", action="store_true", help="Compare an existing local receipt only."
    )
    args = parser.parse_args()
    docs = ROOT / "docs"
    frozen = read_locked(docs)
    if args.verify_locked:
        from horizon_five.data.storage import StorageError
        from horizon_five.locked import report

        try:
            verify_locked(report(ROOT), frozen)
        except (OSError, ValueError, KeyError, TypeError, StorageError) as exc:
            raise SystemExit(
                "STOP | Could not verify existing receipt. Preserve the folder. "
                "Do not repeat the experiment."
            ) from exc
        print("PASS | Read only | Locked receipt and public aggregates match")
        return
    if development(docs) != read_development(docs):
        raise ValueError("Development panels differ from the reviewed release")
    print("PASS | Replay 120 | Scored 80 | Excluded 40 | 15 development views")
    print("PASS | Locked card digest checked | 200 scored | No local receipt opened")
    print("SYNTHETIC | No real market data or reserved simulation accessed")


if __name__ == "__main__":
    main()
