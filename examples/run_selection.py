"""Rehearse the synthetic nested study, run its fixed grid or audit saved evidence."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from horizon_five.data.controls import HORIZON
from horizon_five.expansion.clock import SYMBOLS
from horizon_five.expansion.nested import EVALUATIONS, METHODS, REGISTRATION, run_grid
from horizon_five.expansion.selection_audit import audit, primary
from horizon_five.expansion.selection_plan import CASES, NAMES, SELECTION_ID, WIDTH

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "selection-protocol.json"
RUN = ROOT / "runs" / "selection-v1"


def verdict(lo: float, hi: float) -> str:
    if hi < 0:
        return "LOWER_LOSS"
    return "HIGHER_LOSS" if lo > 0 else "INCONCLUSIVE"


def render(data: pd.DataFrame, receipt: str) -> str:
    """Recreate every published table from audited path scores in registration order."""
    mean, lo, hi = primary(data)
    out = [
        "# Horizon Five · Nested selection results",
        "",
        "**Synthetic development data only.** [Design](nested-selection.md) · "
        "[Interpretation and reproduction](selection-run.md)",
        "",
        f"Registration `{REGISTRATION}`",
        "",
        f"Protocol `{SELECTION_ID}`",
        "",
        f"Archive receipt `{receipt}`",
        "",
        "## Did model selection improve weak-signal forecasts?",
        "",
        f"Selected minus fixed logistic log loss averaged **{mean:+.6f}**. "
        f"The 95% paired seed bootstrap interval was **[{lo:+.6f}, {hi:+.6f}]** "
        f"(`{verdict(lo, hi)}`). Negative differences favor selection.",
        "",
        "The registered comparison uses 20 paired paths and 5,000 whole-seed resamples. "
        "First average stock differences within a date, then average the 975 scored dates "
        "within each path. Each seed has equal weight. All other comparisons are descriptive.",
        "",
        "## Policy comparisons",
        "",
        "Each row compares the selected policy with the named benchmark. "
        "Wins count seeds with strictly lower log loss. Ties here are exact. "
        "The 0.0001 tie rule applies only to inner selection.",
        "",
        "| Signal | Benchmark | Mean Δ | Median Δ | Sample SD | Wins | Ties | Losses |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case in CASES:
        group = data.loc[data.case.eq(case.name)]
        for benchmark in ("reference", "frequency"):
            v = group[f"loss_selected_vs_{benchmark}"]
            out.append(
                f"| {case.name} | {benchmark} | {v.mean():+.6f} | {v.median():+.6f} | "
                f"{v.std(ddof=1):.6f} | {v.lt(0).sum()} | {v.eq(0).sum()} | {v.gt(0).sum()} |"
            )
    out.extend(
        [
            "",
            "## All eight candidates and both comparison columns",
            "",
            "Each signal has 100 decisions. Picks count the five choices on each of 20 paths. "
            "The selected column copies the chosen candidate after refitting. The expanding "
            "frequency forecast always uses the full eligible training history. "
            "All probabilities are raw. Lower log loss and Brier scores are better.",
            "",
            "Differences and win counts in these tables use the fixed reference. "
            "The reference uses eleven features and logistic regression with C = 1.",
        ]
    )
    for case in CASES:
        group = data.loc[data.case.eq(case.name)]
        choices = group.filter(regex=r"^fold_").to_numpy()
        out.extend(
            [
                "",
                f"### {case.name.capitalize()} signal",
                "",
                "| Method | Picks | Log loss | Brier | Mean Δ | Median Δ | SD | Wins | Ties |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name in METHODS:
            picks = str((choices == name).sum()) if name in NAMES else "—"
            v = group[f"loss_{name}_vs_reference"]
            out.append(
                f"| `{name}` | {picks} | {group[f'loss_{name}'].mean():.6f} | "
                f"{group[f'brier_{name}'].mean():.6f} | {v.mean():+.6f} | "
                f"{v.median():+.6f} | {v.std(ddof=1):.6f} | {v.lt(0).sum()} | {v.eq(0).sum()} |"
            )
    out.extend(
        [
            "",
            "## All paired paths",
            "",
            "Each value is the selected policy's log loss minus the named benchmark. "
            "The [full records](selection-by-seed.json) include every fold choice, "
            "loss, Brier score and paired difference. The three cases share shocks within a seed.",
            "",
            "| Seed | Null vs ref | Weak vs ref | Strong vs ref | Null vs freq | "
            "Weak vs freq | Strong vs freq |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for seed, group in data.groupby("seed", sort=False):
        cols = ["loss_selected_vs_reference", "loss_selected_vs_frequency"]
        values = group[cols].to_numpy().T.ravel()
        out.append(f"| {seed} | " + " | ".join(f"{v:+.6f}" for v in values) + " |")
    return "\n".join(out) + "\n"


def records_json(data: pd.DataFrame, receipt: str) -> str:
    """Publish path summaries only. Keep all stock-level forecasts outside Git."""
    doc = {"protocol": SELECTION_ID, "receipt": receipt, "paths": data.to_dict(orient="records")}
    return json.dumps(doc, indent=2, allow_nan=False) + "\n"


def report(root: Path, receipt: str, *, tables: bool, records: bool) -> None:
    data = audit(root, PLAN, receipt, study=True)
    mean, lo, hi = primary(data)
    if records:
        print(records_json(data, receipt), end="")
        return
    if tables:
        print(render(data, receipt), end="")
        return
    decisions = len(data) * len(EVALUATIONS)
    total = decisions * WIDTH * len(SYMBOLS)
    excluded = decisions * HORIZON * len(SYMBOLS)
    print(f"RECEIPT | {receipt}")
    print(
        f"PASS | {data.seed.nunique()} paired seeds | {decisions} choices | "
        f"{decisions * 3 * len(NAMES)} planned fits"
    )
    print(
        f"PER METHOD | Forecasts {total} | Scored {total - excluded} | "
        f"Boundary exclusions {excluded}"
    )
    print(
        f"PRIMARY | Weak selected minus reference | {mean:+.6f} | "
        f"95% [{lo:+.6f}, {hi:+.6f}] | {verdict(lo, hi)}"
    )
    for case in CASES:
        v = data.loc[data.case.eq(case.name), "loss_selected_vs_frequency"]
        print(f"VS FREQUENCY | {case.name} | {v.mean():+.6f} | Wins {v.lt(0).sum()}/{len(v)}")
    print("SYNTHETIC | Development only | No NSE or trading evidence")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--rehearse", action="store_true", help="temporary engineering fold")
    modes.add_argument("--study", action="store_true", help="fit the full synthetic grid once")
    modes.add_argument("--report", action="store_true", help="read saved data without fitting")
    parser.add_argument("--receipt", help="expected manifest SHA-256 for --report")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--tables", action="store_true", help="print Markdown in report mode")
    output.add_argument("--records", action="store_true", help="print JSON in report mode")
    parser.add_argument(
        "--workers", type=int, choices=range(1, 9), help="parallel seeds for --study"
    )
    args = parser.parse_args()
    if args.report != (args.receipt is not None):
        parser.error("Use --report and --receipt together")
    if (args.tables or args.records) and not args.report:
        parser.error("Use --tables or --records with --report")
    if args.workers and not args.study:
        parser.error("Use --workers with --study")
    try:
        if args.rehearse:
            with TemporaryDirectory() as tmp:
                root = Path(tmp) / "engineering"
                receipt = run_grid(root, PLAN, study=False, progress=lambda _: None)
                data = audit(root, PLAN, receipt, study=False)
                print(
                    f"PASS | Seed 42 | Weak fold 1 | Choice {data.fold_1.item()} | "
                    "2400 forecasts | 2340 scored | 60 boundary exclusions"
                )
                print("REHEARSAL | No study seeds or study interval")
            return
        receipt = args.receipt
        if args.study:
            receipt = run_grid(
                RUN,
                PLAN,
                study=True,
                workers=args.workers or 1,
                progress=lambda s: print(f"SAVED | Seed {s}", flush=True),
            )
            print(f"SAVED | Manifest receipt {receipt}", flush=True)
        report(RUN, receipt, tables=args.tables, records=args.records)
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
        raise SystemExit(f"HOLD | {exc} | Aggregate withheld") from exc


if __name__ == "__main__":
    main()
