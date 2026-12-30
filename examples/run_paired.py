"""Rehearse, run the registered paired development study or read a saved run offline."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from horizon_five.expansion.archive import REGISTRATION, create_archive, open_archive
from horizon_five.expansion.paired_scores import Evidence, evaluate
from horizon_five.expansion.protocol import MODELS, PROTOCOL_ID, SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "paired-protocol.json"
RUN = ROOT / "runs" / "paired-v1"


def decision(interval: tuple[float, float]) -> str:
    lo, hi = interval
    if hi < 0:
        return "IMPROVED_RELATIVE_LOSS"
    return "WORSE_RELATIVE_LOSS" if lo > 0 else "INCONCLUSIVE"


def render(data: Evidence, receipt: str, versions: dict) -> str:
    """Produce the same tables from the saved forecasts without estimating any new model."""
    p = data.paired
    lines = [
        "# Horizon Five · Paired signal recovery",
        "",
        "**Synthetic development study.** These simulations cannot establish an NSE edge.",
        "",
        f"Registration `{REGISTRATION}`",
        "",
        f"Protocol `{PROTOCOL_ID}`",
        "",
        f"Run receipt `{receipt}`",
        "",
        " · ".join(f"{k} {v}" for k, v in versions.items()),
        "",
    ]
    if data.interval is None:
        lines.append("Incomplete study or rehearsal. Primary estimates withheld.")
        for seed, row in p.iterrows():
            lines.append(f"\n- {seed} · {row.status} · {row.get('error', '')}")
        return "\n".join(lines) + "\n"

    lo, hi = data.interval
    lines.extend(
        [
            "## Primary comparison",
            "",
            f"Mean paired change **{p.change.mean():+.6f}**. "
            f"95% paired seed bootstrap interval **[{lo:+.6f}, {hi:+.6f}]**.",
            "",
            "D is the eleven-feature logistic log loss minus historical-frequency loss. "
            "Change is D(strong) minus D(null) within the same seed. Lower is better. "
            "Only the change has a registered interval. "
            "D(strong) answers whether logistic beat frequency under the planted signal.",
            "",
            "Each path weights stocks equally within dates and dates equally within the path. "
            "All 20 seeds get equal weight. The 5,000 bootstrap draws resample whole pairs. "
            "The interval describes variation across these simulations under this generator.",
            "",
            "| Loss contrast | Mean | Median | Sample SD | Negative | Ties | Positive |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key in ("change", "null", "weak", "strong", "null_count", "weak_count", "strong_count"):
        v = p[key]
        lines.append(
            f"| {key} | {v.mean():+.6f} | {v.median():+.6f} | {v.std(ddof=1):.6f} |"
            f" {v.lt(0).sum()} | {v.eq(0).sum()} | {v.gt(0).sum()} |"
        )
    lines.extend(
        [
            "",
            "The count rows use the separate one-feature diagnostic against frequency. "
            "Its predictor was chosen with knowledge of the artificial rule. "
            "All additional comparisons are descriptive.",
            "",
            "## Seed records",
            "",
            "| Seed | Null freq. | Null logistic | D(null) | Strong freq. | Strong logistic | "
            "D(strong) | Change |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for seed, r in p.iterrows():
        lines.append(
            f"| {seed} | {r.null_frequency:.6f} | {r.null_logistic:.6f} | {r.null:+.6f} |"
            f" {r.strong_frequency:.6f} | {r.strong_logistic:.6f} | {r.strong:+.6f} |"
            f" {r.change:+.6f} |"
        )
    lines.extend(
        [
            "",
            "## Performance by case",
            "",
            "Mean of the 20 individual path metrics. Each constant case includes five folds. "
            "The switch cases cover only fold 1. AP is average precision. "
            "All probabilities are raw and the classification threshold is 0.50.",
            "",
            "| Case | Method | Log loss | Brier | Accuracy | ROC AUC | AP |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    means = data.methods.groupby(["case", "model"]).mean(numeric_only=True)
    for case in SCENARIOS:
        for model in MODELS:
            r = means.loc[(case.name, model)]
            lines.append(
                f"| {case.name} | {model} | {r.loss:.6f} | {r.brier:.6f} | {r.accuracy:.2%} |"
                f" {r.roc_auc:.4f} | {r.average_precision:.4f} |"
            )
    lines.extend(
        [
            "",
            "## What happens when the rule changes?",
            "",
            "Mean log loss over the same first 195 scored dates in each seed. A positive change "
            "means higher loss than under the unchanged strong rule. The models and scalers "
            "stay fixed. Only gaps from position 1501 onward change.",
            "",
            "| Method | Strong fold 1 | Disappearance Δ | Reversal Δ |",
            "|---|---:|---:|---:|",
        ]
    )
    for model in MODELS:
        base = means.at[("strong", model), "first_fold_loss"]
        lines.append(
            f"| {model} | {base:.6f} | {p['disappearance_' + model].mean():+.6f} |"
            f" {p['reversal_' + model].mean():+.6f} |"
        )
    lines.extend(
        [
            "",
            "## Does the count model recover the known rule?",
            "",
            "The input is the number of the last five sessions with volume above 100,000. "
            "Forecast and outcome rates average each seed's within-count rate equally. "
            "Theory comes from the simulator, outside the training matrix.",
            "",
            "| Case | Count | Observations | Theory | Mean forecast | Observed up |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    counts = data.slices.loc[data.slices["slice"].eq("count")]
    for (case_name, k), group in counts.groupby(["case", "value"], sort=False):
        lines.append(
            f"| {case_name} | {k} | {group.n.sum()} | {group.theory.mean():.2%} |"
            f" {group.mean_p.mean():.2%} | {group.up_rate.mean():.2%} |"
        )
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "The 340 case and fold combinations include 816,000 decisions and 795,600 mature "
            "outcomes per method. The five methods share those outcomes. Twenty seeds limit "
            "precision. Prior development decisions, the designed volume mechanism, common "
            "shocks and overlapping horizons limit generalization. The earlier locked result "
            "stands separately. There is no execution or trading-profit test here.",
        ]
    )
    return "\n".join(lines) + "\n"


def display(data: Evidence, *, study: bool) -> None:
    if not data.paired.status.eq("OK").all():
        for seed, record in data.paired.iterrows():
            print(f"{seed} | {record.status} | {record.get('error', '')}")
        raise SystemExit("INCOMPLETE | No primary aggregate or interval")
    if not study:
        print("PASS | Engineering seed 42 | 17 folds | 25 method summaries | No study seeds")
        return
    lo, hi = data.interval
    p = data.paired
    print("PASS | 20 paired seeds | 340 scenario-folds | 5 methods")
    print("PER METHOD | Forecasts 816000 | Scored 795600 | Boundary exclusions 20400")
    print(
        f"PRIMARY | Strong minus null | {p.change.mean():+.6f} | 95% [{lo:+.6f}, {hi:+.6f}]"
        f" | {decision(data.interval)}"
    )
    for column in ("null", "weak", "strong", "strong_count"):
        v = p[column]
        print(f"VS FREQUENCY | {column} | {v.mean():+.6f} | Wins {v.lt(0).sum()}/20")
    print("SYNTHETIC | Development only | No NSE evidence or trading evaluation")


def write_tables(root: Path, data: Evidence, receipt: str, versions: dict) -> None:
    data.paired.to_csv(root / "paired.csv", mode="x")
    data.methods.to_csv(root / "methods.csv", index=False, mode="x")
    data.slices.to_csv(root / "slices.csv", index=False, mode="x")
    with (root / "report.md").open("x", encoding="utf-8", newline="\n") as file:
        file.write(render(data, receipt, versions))
    print("SAVED | runs/paired-v1/report.md")


def execute(root: Path, *, study: bool, existing: bool, receipt: str | None) -> None:
    if not existing:
        receipt = create_archive(root, PLAN, study=study, progress=lambda s: print(s, flush=True))
    manifest = open_archive(root, PLAN, study=study, receipt=receipt)
    if receipt is None:
        receipt = (root / "receipt.txt").read_text()
    print(f"RECEIPT | {receipt}", flush=True)
    data = evaluate(root, PLAN, study=study, receipt=receipt)
    if study and not existing:
        write_tables(root, data, receipt, manifest["versions"])
    display(data, study=study)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearse", action="store_true", help="Temporary seed-42 check")
    mode.add_argument("--study", action="store_true", help="Create runs/paired-v1 once")
    mode.add_argument("--report", action="store_true", help="Read and verify without writing")
    parser.add_argument("--receipt", help="Optional independently saved receipt for --report")
    args = parser.parse_args()
    if args.receipt is not None and not args.report:
        parser.error("--receipt requires --report")
    try:
        if args.rehearse:
            with TemporaryDirectory() as temp:
                execute(Path(temp) / "rehearsal", study=False, existing=False, receipt=None)
        else:
            execute(RUN, study=True, existing=args.report, receipt=args.receipt)
    except FileExistsError as exc:
        raise SystemExit("STOP | Existing files preserved. Use --report for a saved run.") from exc
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"INCOMPLETE | No new primary result | {exc}") from exc


if __name__ == "__main__":
    main()
