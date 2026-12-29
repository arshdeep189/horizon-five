"""An offline, script-free view of a Phase 14 synthetic run."""

from html import escape

STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f3f5f7;color:#142e3e;font:16px/1.52 system-ui,sans-serif}
main{max-width:1080px;margin:auto;padding:32px 24px}
header,section{padding:26px 32px;margin-bottom:18px;border-radius:16px}
header{background:#132f40;color:white;border-top:5px solid #4bd5ad}
h1,h2,h3,p{margin:0 0 12px}
h1{font-size:clamp(28px,4.2vw,43px);letter-spacing:-1.4px;line-height:1.15}
h2{font-size:24px;letter-spacing:-.6px;line-height:1.28}
h3{font-size:17px;margin-top:20px}
header p{color:#cbdde8;max-width:78ch}
small,.kicker{font-size:12px;font-weight:700;letter-spacing:1.4px;text-transform:uppercase}
.kicker{color:#86ebcc;margin-bottom:16px}
section{background:white;border:1px solid #dce4ea}
p,footer{color:#455f70}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.stat{border-top:1px solid #476272;padding-top:10px;color:#cbdde8;font-size:14px}
.stat b{display:block;font-variant-numeric:tabular-nums;color:white;font-size:26px}
.box{overflow-x:auto;margin:10px 0 16px}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}
th,td{text-align:right;border-bottom:1px solid #e2ebef;padding:9px 10px}
th:first-child,td:first-child{text-align:left}
thead th{font-size:12px;background:#eff4f7;color:#365364}
tbody tr:hover{background:#f4f8fa}
td{font-variant-numeric:tabular-nums}
.good{color:#00654e}.bad{color:#a4401f}.good,.bad{font-weight:700}
.note{background:#fff5dd;color:#694706;border-left:4px solid #d8a43e;padding:12px 16px}
aside{font-size:14px;color:#39576a;margin:12px 0}
summary{cursor:pointer;color:#165f66;font-weight:700;padding:10px 0}
details{border-top:1px solid #dce4ea}
.track{position:relative;height:14px;min-width:130px;background:#edf2f5;border-radius:2px}
.track:before{content:"";position:absolute;left:50%;height:100%;border-left:1px solid #445568}
.track i{position:absolute;top:2px;height:10px}
footer{font-size:13px;overflow-wrap:anywhere;padding:0 10px 16px}
@media(max-width:650px){main{padding:10px}header,section{padding:18px}
.grid{grid-template-columns:1fr 1fr}.stat b{font-size:22px}.stat{font-size:13px}
h2{font-size:21px}th,td{padding:8px}body{font-size:15px}}
@media print{body{background:white}main{padding:0}section{break-inside:avoid}
table{font-size:11px}th,td{padding:4px}header{print-color-adjust:exact}}
"""

NAMES = {
    "logistic": "Logistic",
    "forest": "Random forest",
    "boosting": "XGBoost",
    "logistic_policy": "Logistic · policy",
    "forest_policy": "Random forest · policy",
    "boosting_policy": "XGBoost · policy",
}
SCENARIOS = {"null": "No signal", "planted": "Planted signal", "transfer": "Reversed signal"}


def table(headings, rows):
    heads = "".join(f'<th scope="col">{head}</th>' for head in headings)
    body = []
    for label, *values in rows:
        cells = "".join(f"<td>{v}</td>" for v in values)
        body.append(f'<tr><th scope="row">{escape(str(label))}</th>{cells}</tr>')
    return (
        f'<div class="box" tabindex="0"><table><thead><tr>{heads}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def signed(value):
    if value is None:
        return "—"
    color = "good" if value < 0 else "bad" if value > 0 else ""
    return f'<span class="{color}">{value:+.6f}</span>'


def interval(pair):
    if pair is None:
        return "Unavailable"
    return f"[{pair[0]:+.6f}, {pair[1]:+.6f}]"


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def bar(value, limit):
    width = 49 * abs(value) / limit
    left = 50 - width if value < 0 else 50
    color = "#088270" if value < 0 else "#bc552b"
    return (
        f'<div class="track" aria-hidden="true"><i style="background:{color};'
        f'left:{left:.3f}%;width:{width:.3f}%"></i></div>'
    )


def slices(groups):
    titles = {
        "regime": "Trailing market regime",
        "confidence": "Predicted-class confidence",
        "symbol": "Fictional equity",
        "fold": "Walk-forward fold",
    }
    labels = {"LOW": "50 to <60%", "MID": "60 to <70%", "HIGH": "70 to 100%"}
    parts = []
    for axis, title in titles.items():
        rows = []
        for key, r in groups[axis].items():
            label = labels.get(key, key) + (" *" if r["sparse"] else "")
            rows.append(
                (
                    label,
                    r["n"],
                    r["dates"],
                    r["errors"],
                    percent(r["accuracy"]),
                    percent(r["mean_confidence"]),
                    percent(r["positive_rate"]),
                    percent(r["mean_p"]),
                    signed(r["paired"]["frequency"]),
                )
            )
        parts.append(
            table(
                [
                    title,
                    "Rows",
                    "Dates",
                    "Errors",
                    "Accuracy",
                    "Confidence",
                    "Up rate",
                    "Mean p",
                    "Δ vs freq.",
                ],
                rows,
            )
        )
    return "".join(parts)


def render(meta: dict, run_id: str) -> str:
    """Render numbers from the run itself. No embedded datasets or external requests."""
    ev = meta["evidence"]
    scores = meta["scores"]["overall"]
    models = scores["models"]
    primary = ev["comparisons"]["logistic"]["frequency"]
    folds = primary["fold_means"]
    page = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>Horizon Five · Synthetic evidence</title><style>{STYLE}</style></head>",
        '<body><main><header><div class="kicker">Horizon Five &nbsp; / &nbsp; Research 14'
        " &nbsp; / &nbsp; Synthetic only</div><h1>How stable is the result?</h1>",
        "<p>Five-session direction on two fictional equities. The same development folds "
        "informed model selection. The reserved simulation remains unopened.</p>",
        '<div class="grid">',
    ]
    for label, value in (
        ("Scored forecasts", f"{scores['scored']} / {scores['forecasts']}"),
        ("Scored dates", scores["dates"]),
        ("Logistic log loss", f"{models['logistic']['log_loss']:.6f}"),
        ("Δ vs frequency", f"{primary['delta']:+.6f}"),
    ):
        page.append(f'<div class="stat">{label}<b>{value}</b></div>')
    page.extend(
        [
            "</div></header><section><h2>01 &nbsp; Benchmark comparison</h2>",
            f"<p>Log loss against frequency ({models['frequency']['log_loss']:.6f}) "
            f"and momentum ({models['momentum']['log_loss']:.6f}). Negative differences "
            "favor the model. Each date has equal weight.</p>",
        ]
    )
    limit = max(abs(v["frequency"]["delta"]) for v in ev["comparisons"].values()) or 1
    rows = []
    for key, label in NAMES.items():
        refs = ev["comparisons"][key]
        fr = refs["frequency"]
        rows.append(
            (
                label,
                f"{models[key]['log_loss']:.6f}",
                bar(fr["delta"], limit),
                signed(fr["delta"]),
                signed(refs["momentum"]["delta"]),
                signed(fr["brier"]),
            )
        )
    page.append(
        table(
            [
                "Forecast",
                "Log loss",
                "← Better · 0 · Worse →",
                "Δ vs freq.",
                "Δ vs momentum",
                "Brier Δ vs freq.",
            ],
            rows,
        )
    )
    page.append(
        "<aside>Bars show log loss relative to frequency. Policy rows use sigmoid "
        "calibration with a raw fallback. The frozen candidate is raw logistic regression."
        "</aside></section><section><h2>02 &nbsp; Is one fold driving the result?</h2>"
    )
    rows = [
        (f"Fold {i + 1}", 10, signed(d), signed(primary["leave_one_out"][i]))
        for i, d in enumerate(folds)
    ]
    page.append(table(["Logistic vs frequency", "Dates", "Fold Δ", "Δ without this fold"], rows))
    page.append(
        f'<p class="note">The central 95% of {primary["resamples"]} whole-fold resamples '
        f"falls in <b>{interval(primary['central_95'])}</b>. Four short runs share training "
        "history. This range describes sensitivity and cannot establish significance.</p>"
    )
    page.append(
        "<h3>Every fifth scheduled date</h3><p>Each starting offset keeps "
        "non-overlapping five-session return intervals. The five sets can still depend "
        "on each other.</p>"
    )
    page.append(
        table(
            ["Start offset", "Dates", "Δ vs frequency", "Δ vs momentum"],
            [
                (str(r["offset"]), r["dates"], signed(r["delta"]), signed(m["delta"]))
                for r, m in zip(
                    primary["offsets"],
                    ev["comparisons"]["logistic"]["momentum"]["offsets"],
                    strict=True,
                )
            ],
        )
    )
    page.append(
        "</section><section><h2>03 &nbsp; Where did forecasts fail?</h2>"
        "<p>Raw logistic regression. The market regime uses the last 60 sessions "
        "with boundaries at ±5%. Confidence is the larger of p and 1 − p. "
        "Rates weight rows equally. Loss comparisons weight dates equally.</p>"
        "<aside>* Fewer than 20 distinct dates. A dash means no estimate. A date can "
        "appear in two confidence groups when the two stocks disagree.</aside>"
    )
    page.append(slices(ev["groups"]["logistic"]))
    for name, label in NAMES.items():
        if name != "logistic":
            page.append(
                f"<details><summary>{label}</summary>{slices(ev['groups'][name])}</details>"
            )
    page.append(
        "</section><section><h2>04 &nbsp; Can the method recover a known signal?</h2>"
        "<p>Separate one-feature lab with six stocks and 1,000 scored dates per seed. "
        "Reversal keeps the planted model fixed and changes the outcomes. These runs "
        "test the workflow separately from the 11-feature study.</p>"
    )
    controls = ev["controls"]
    rows = []
    for k, label in SCENARIOS.items():
        r = controls["summary"][k]
        rows.append(
            (
                label,
                signed(r["mean_delta"]),
                f"{r['lower_loss']}/5",
                r["below_zero"],
                r["includes_zero"],
                r["above_zero"],
            )
        )
    page.append(
        table(["Scenario", "Mean Δ", "Lower loss", "Below 0", "Includes 0", "Above 0"], rows)
    )
    page.append(
        "<aside>The last three columns count paired 95% stationary bootstrap intervals "
        "by seed at mean block length 20. Each uses 5,000 draws conditional on the fit. "
        "No interval combines seeds.</aside>"
    )
    for k, label in SCENARIOS.items():
        rows = []
        for item in controls["seeds"]:
            r = item["scenarios"][k]
            rows.append(
                (
                    item["seed"],
                    signed(r["delta"]),
                    *(interval(r["intervals"][s]) for s in ("20", "10", "40")),
                )
            )
        page.append(f"<details><summary>{label} · all five seeds</summary>")
        page.append(table(["Seed", "Mean Δ", "20 sessions", "10 sessions", "40 sessions"], rows))
        page.append("</details>")
    if not controls["direction_check"]:
        page.append(
            '<p class="note">Unexpected control direction. Investigate before proceeding.</p>'
        )
    page.append(
        "</section><footer><b>Synthetic development only.</b> Real training remains "
        "blocked. No NSE performance or trading conclusion follows from these scores."
        f"<br>Source run &nbsp; {escape(run_id)}.json</footer></main></body></html>"
    )
    return "\n".join(page)
