"""Create or check the synthetic sigmoid comparison. Reporting leaves the archive unchanged."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from horizon_five.calibration import FALLBACKS
from horizon_five.evaluation import EDGES
from horizon_five.expansion.calibration_archive import create
from horizon_five.expansion.calibration_scores import METHODS, PAIRS, evaluate, primary
from horizon_five.expansion.clock import SYMBOLS
from horizon_five.expansion.recalibration_plan import CASES, FOLDS, STUDY_SEEDS

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "recalibration-protocol.json"
RUN = ROOT / "runs" / "recalibration-v1"


def _median(rows: list[dict], name: str) -> str:
    values = [row[name] for row in rows if row.get(name) is not None]
    return f"{median(values):+.5f}" if values else "—"


def _rate(bins: list[dict], n: int, attr: str) -> str:
    if not n:
        return "—"
    estimate = sum(b["n"] * b[attr] for b in bins if b["n"]) / n
    return f"{estimate:.2%}"


def render(record: dict) -> str:
    """Recreate the public tables from the compact seed records alone."""
    data = record["paths"]
    main = primary(data)
    saved = record["primary"]
    if (
        main["result"] != saved["result"]
        or main["preference"] != saved["preference"]
        or any(
            not np.isclose(main[k], saved[k], rtol=0, atol=1e-14) for k in ("low", "high", "mean")
        )
    ):
        raise ValueError("Primary result does not match the seed records")
    groups = {c.name: [p for p in data if p["case"] == c.name] for c in CASES}
    out = [
        "# Horizon Five · Does sigmoid calibration help?",
        "",
        "**Synthetic development study** · [Protocol](recalibration.md) · "
        "[Interpretation and replay](recalibration-run.md) · "
        "[All path records](recalibration-by-seed.json)",
        "",
        f"Registration `{record['registration']}`",
        "",
        f"Protocol `{record['protocol']}`",
        "",
        f"Archive receipt `{record['receipt']}`",
        "",
        "## Primary comparison",
        "",
        f"Weak-signal mean policy minus raw log loss **{main['mean']:+.6f}**. "
        f"95% interval **[{main['low']:+.6f}, {main['high']:+.6f}]**. "
        f"Result `{main['result']}`. Development preference `{main['preference']}`.",
        "",
        "Lower loss is better. Each policy forecast uses the fitted sigmoid or the "
        "unchanged base probability when a fallback applies. We average paired differences "
        "across stocks, dates and then seeds. The 5,000 bootstrap draws resample whole "
        "seed differences. Only this comparison has a registered interval.",
        "",
        "## Forecast quality",
        "",
        "Each cell averages twenty path scores. Each path has 11,700 scored outcomes "
        "on 975 dates. The following results are descriptive.",
        "",
        "| Signal | Method | Log loss | Brier |",
        "|---|---|---:|---:|",
    ]
    for case, paths in groups.items():
        for method in METHODS:
            avg = [np.mean([row[k][method] for row in paths]) for k in ("log_loss", "brier")]
            out.append(f"| {case} | {method} | {avg[0]:.6f} | {avg[1]:.6f} |")
    for metric, label in (("log_loss", "Log loss"), ("brier", "Brier")):
        out.extend(
            [
                "",
                f"### {label} differences across seeds",
                "",
                "A win means a strictly lower score for the first method. "
                "All differences use the unrounded scores.",
                "",
                "| Signal | Difference | Mean | Median | Sample SD | Wins | Ties | Losses |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for case, paths in groups.items():
            for a, b in PAIRS:
                v = np.array([row[metric][f"{a}_minus_{b}"] for row in paths])
                out.append(
                    f"| {case} | {a} − {b} | {v.mean():+.6f} | {np.median(v):+.6f} | "
                    f"{v.std(ddof=1):.6f} | {(v < 0).sum()} | {(v == 0).sum()} | {(v > 0).sum()} |"
                )
    out.extend(
        [
            "",
            "## What the calibrator learned",
            "",
            "There were 100 attempts per signal. Medians use successful fits only. "
            "Fallback columns show why the original probability was retained.",
            "",
            "| Signal | Fitted | Single class | Constant | Slope ≤ 0 | Failed to converge | "
            "Median intercept | Median slope |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for case, paths in groups.items():
        maps = [m for row in paths for m in row["mappings"]]
        count = Counter(m["status"] for m in maps)
        totals = " | ".join(str(count[name]) for name in ("FITTED", *FALLBACKS))
        out.append(
            f"| {case} | {totals} | {_median(maps, 'intercept')} | {_median(maps, 'slope')} |"
        )
    out.extend(
        [
            "",
            "## Calibration on later outcomes",
            "",
            "Each diagnostic regresses observed outcomes on the log odds of the saved forecasts "
            "with an unpenalized logistic model. Ideal values are intercept 0 and slope 1. "
            "These are medians of available path diagnostics. They never alter forecasts.",
            "",
            "| Signal | Method | Available | Median intercept | Median slope |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for case, paths in groups.items():
        for method in ("raw", "policy"):
            lines = [r["diagnostics"][method]["line"] for r in paths]
            n = sum(row["status"] == "OK" for row in lines)
            out.append(
                f"| {case} | {method} | {n}/20 | {_median(lines, 'intercept')} | "
                f"{_median(lines, 'slope')} |"
            )
    out.extend(
        [
            "",
            "## Reliability by forecast range",
            "",
            "Within each method and case, pool rows in each forecast range across the twenty "
            "simulations. Ranges include the lower edge. The last range also includes 100%. "
            "A dash indicates an empty range.",
            "",
            "| Signal | Method | Range | Rows | Mean forecast | Observed positive |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for case, paths in groups.items():
        for method in ("raw", "policy"):
            for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:], strict=True)):
                bins = [r["diagnostics"][method]["bins"][i] for r in paths]
                n = sum(b["n"] for b in bins)
                out.append(
                    f"| {case} | {method} | {lo:.0%}–{hi:.0%} | {n:,} | "
                    f"{_rate(bins, n, 'mean_p')} | {_rate(bins, n, 'positive_rate')} |"
                )
    out.extend(
        [
            "",
            "## All paired paths",
            "",
            "Policy minus raw log loss in each matched scenario. "
            "Negative values favor the sigmoid policy.",
            "",
            "| Seed | Null | Weak | Strong |",
            "|---:|---:|---:|---:|",
        ]
    )
    for i, seed in enumerate(STUDY_SEEDS):
        values = [rows[i]["log_loss"]["policy_minus_raw"] for rows in groups.values()]
        out.append(f"| {seed} | " + " | ".join(f"{x:+.6f}" for x in values) + " |")
    return "\n".join(out) + "\n"


def show(record: dict) -> None:
    paths = record["paths"]
    maps = [m for p in paths for m in p["mappings"]]
    fitted = sum(m["status"] == "FITTED" for m in maps)
    scored = sum(p["rows"] for p in paths)
    issued = len(paths) * len(SYMBOLS) * sum(b.stop - b.start for _, _, b in FOLDS)
    main = record["primary"]
    if main is None:
        print("REHEARSAL | Seed 42 | Weak signal | No study seeds or study interval")
    else:
        print(f"RECEIPT | {record['receipt']}")
    print(f"PASS | Attempts {len(maps)} | Fitted {fitted} | Fallbacks {len(maps) - fitted}")
    print(
        f"PER METHOD | Forecasts {issued} | Scored {scored} | Boundary exclusions {issued - scored}"
    )
    if main is not None:
        print(
            f"PRIMARY | Weak policy minus raw | {main['mean']:+.6f} | "
            f"95% [{main['low']:+.6f}, {main['high']:+.6f}] | {main['result']}"
        )
        for case in CASES:
            v = np.array(
                [r["log_loss"]["policy_minus_raw"] for r in paths if r["case"] == case.name]
            )
            print(f"VS RAW | {case.name} | {v.mean():+.6f} | Wins {(v < 0).sum()}/{len(v)}")
        print(f"PREFERENCE | {main['preference']} | Synthetic development only")
    print("SYNTHETIC | No live forecasts, NSE evidence or trading evaluation")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--rehearse", action="store_true", help="temporary engineering archive")
    modes.add_argument("--study", action="store_true", help="run the full registered study")
    modes.add_argument("--report", action="store_true", help="audit a saved archive")
    parser.add_argument("--receipt", help="expected SHA-256 of the saved manifest")
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument("--tables", action="store_true", help="print Markdown with --report")
    formats.add_argument("--records", action="store_true", help="print JSON with --report")
    args = parser.parse_args()
    if args.report != (args.receipt is not None) or (
        (args.tables or args.records) and not args.report
    ):
        parser.error("Use --report with --receipt and optionally --tables or --records")
    try:
        if args.rehearse:
            with TemporaryDirectory() as tmp:
                root = Path(tmp) / "demo"
                receipt = create(root, PLAN, study=False, progress=lambda _: None)
                show(evaluate(root, PLAN, receipt, study=False))
            return
        receipt = args.receipt
        if args.study:
            receipt = create(
                RUN, PLAN, study=True, progress=lambda s: print(f"SAVED | Seed {s}", flush=True)
            )
            print(f"SAVED | Manifest receipt {receipt}", flush=True)
        data = evaluate(RUN, PLAN, receipt, study=True)
        if args.tables:
            print(render(data), end="")
        elif args.records:
            print(json.dumps(data, indent=2, allow_nan=False))
        else:
            show(data)
    except (OSError, ValueError, TypeError, KeyError, AssertionError) as exc:
        raise SystemExit(f"HOLD | {exc} | Aggregate withheld") from exc


if __name__ == "__main__":
    main()
