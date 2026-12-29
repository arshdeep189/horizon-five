"""Render an offline model card directly from recorded statistics."""

from horizon_five.baselines import MODELS
from horizon_five.evaluation import REFERENCES


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.6f}"


def _interval(bounds: list | None) -> str:
    return "Withheld" if bounds is None else f"[{bounds[0]:+.6f}, {bounds[1]:+.6f}]"


def _counts(values: dict) -> str:
    return ", ".join(f"{k} {n}" for k, n in sorted(values.items()))


def render_card(attempt: dict, training: dict, result: dict) -> str:
    """Render each comparison, including sparse groups and unfavorable results."""
    scores = result["scores"]
    pairs = result["comparisons"]
    tag = "Locked synthetic evaluation" if attempt["locked"] else "Rehearsal only"
    lines = [
        f"# Horizon Five · {tag}",
        "**Synthetic data only. No live predictions, trading use or real-market conclusions.**",
        f"Run started {attempt['started_at']} · Simulation seed {attempt['seed']} · "
        f"Protocol `{attempt['lock_sha256']}`",
        "## Intended use",
        "Test one fixed recipe on two fictional securities, ALPHA and BETA. Estimate the "
        "probability of a positive five-session close-to-close price return after split and "
        "bonus adjustment, excluding cash dividends. The decision cutoff is 08:30 IST "
        "before the next session. The reference close precedes the first potential entry.",
        "Training uses 28 March through 26 June 2023 on a simulated exchange clock. "
        "The unused 20-session block contributes no training labels. "
        "Evaluation runs from 26 July through 27 December. Historical context for rolling "
        "features may include the intervening sessions.",
        "The model uses 11 standardized features and L2 logistic regression with C = 1. "
        "The scaler and weights are fitted once. Scores are raw. The fixed threshold of "
        "0.50 is for class reporting only.",
        "## Coverage",
        f"Training used {training['used']} of {training['scheduled']} scheduled rows. "
        f"Disposition counts were {_counts(training['reasons'])}.",
        f"Evaluation scheduled {result['scheduled']} rows. There were {scores['forecasts']} "
        f"forecasts and {scores['scored']} scored outcomes on {scores['dates']} dates, "
        f"including {scores['positives']} positive outcomes.",
        f"Input eligibility · {_counts(result['eligibility'])}. "
        f"Final dispositions · {_counts(result['dispositions'])}.",
        "The final five signal dates lack endpoints inside the evaluation window. "
        "Unknown outcomes stay unscored.",
        "Missing scoring dates · " + (", ".join(result["missing_dates"]) or "none"),
        "## Paired evidence",
        "Each difference is logistic loss minus baseline loss, averaged over eligible stocks "
        "within a date and then equally over dates. Negative values favor logistic regression. "
        "Frequency is the primary reference and momentum is secondary. The 95% ranges use "
        "5,000 paired stationary bootstrap draws with mean length 20 and sensitivity lengths "
        "10 and 40. A range touching zero is inconclusive.",
        "| Benchmark | Log loss Δ | Brier Δ | 20 sessions | 10 sessions | 40 sessions | "
        "20-session result |\n|---|---:|---:|---|---|---|---|",
    ]
    for ref in REFERENCES:
        row = pairs[ref]
        bounds = " | ".join(_interval(row["intervals"][n]) for n in ("20", "10", "40"))
        lines[-1] += f"\n| {ref} | {_number(row['log_loss'])} | {_number(row['brier'])} | "
        lines[-1] += f"{bounds} | {row['decision']} |"
    lines.extend(
        [
            "Intervals are conditional on the fitted model and simulated process. "
            "Gaps in scheduled scoring dates suppress intervals. The five offsets below "
            "use every fifth original signal date and can be mutually dependent.",
            "| Offset | Dates | Δ vs frequency | Δ vs momentum |\n|---|---:|---:|---:|",
        ]
    )
    for a, b in zip(*(pairs[r]["offsets"] for r in REFERENCES), strict=True):
        lines[-1] += f"\n| {a['offset']} | {a['dates']} | {_number(a['delta'])} | "
        lines[-1] += f"{_number(b['delta'])} |"
    lines.extend(
        [
            "## Forecast quality",
            "Losses weight dates equally. Classification, ranking and reliability "
            "diagnostics weight scored rows equally. AP is average precision. PR area "
            "uses trapezoidal integration. A dash indicates an unavailable estimate.",
            "| Model | Log loss | Brier | Accuracy | Balanced | Precision | Recall | "
            "F1 | ROC area | AP | PR area |\n|---|" + "---:|" * 10,
        ]
    )
    for name in MODELS:
        values = scores["models"][name]
        cells = [
            _number(values.get(k))
            for k in (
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
        ]
        lines[-1] += f"\n| {name} | " + " | ".join(cells) + " |"
    raw = scores["models"]["logistic"]
    if "confusion" in raw:
        line = raw["calibration_line"]
        lines.extend(
            [
                f"Logistic confusion matrix (actual rows, predicted columns, 0 then 1) "
                f"`{raw['confusion']}`. Diagnostic calibration status {line['status']}, "
                f"intercept {_number(line.get('intercept'))}, slope {_number(line.get('slope'))}. "
                "This diagnostic never changes the saved forecasts.",
                "| Up probability bin | Rows | Dates | Mean probability | Observed up rate |\n"
                "|---|---:|---:|---:|---:|",
            ]
        )
        for g in raw["reliability"]:
            right = "]" if g["high"] == 1 else ")"
            lines[-1] += f"\n| [{g['low']}, {g['high']}{right} | {g['n']} | {g['dates']} | "
            lines[-1] += f"{_number(g['mean_p'])} | {_number(g['positive_rate'])} |"
    lines.extend(
        [
            "## Descriptive logistic slices",
            "Confidence is the larger of p and 1 − p. LOW is below 60%, MID is "
            "60% to below 70%, HIGH is at least 70%. Market regimes use the trailing "
            "60-session index return with ±5% boundaries included in sideways. "
            "An asterisk marks fewer than 20 dates.",
            "| Slice | Rows | Dates | Errors | Accuracy | Mean confidence | "
            "Log loss | Δ vs frequency |\n|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for axis, groups in result["slices"].items():
        for name, g in groups.items():
            star = " *" if g["sparse"] else ""
            lines[-1] += f"\n| {axis} · {name}{star} | {g['n']} | {g['dates']} | {g['errors']} | "
            lines[-1] += f"{_number(g['accuracy'])} | {_number(g['mean_confidence'])} | "
            lines[-1] += f"{_number(g['log_loss'])} | {_number(g['paired']['frequency'])} |"
    lines.extend(
        [
            "## Limitations",
            "This is one simulated path with shared shocks, two stocks, overlapping labels "
            "and no planted predictive effect. The simulation assumes stable identities, "
            "no corporate actions and data available 15 minutes after the close. "
            "Estimates can be noisy, even when a range excludes zero. "
            "There is no evidence here about NSE stocks, execution costs or investable returns. "
            "Changes after inspection require a new protocol and fresh evidence.",
        ]
    )
    return "\n\n".join(lines) + "\n"
