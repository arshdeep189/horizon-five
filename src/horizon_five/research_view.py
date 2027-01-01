"""Present the recorded synthetic result separately from exploratory replay filters."""

from pathlib import Path

import streamlit as st

from horizon_five.replay import STOCKS, read_release, schedule
from horizon_five.research import (
    FOLDS,
    STOCK_FILTERS,
    Band,
    bands,
    read_development,
    read_locked,
)

NAMES = {"logistic": "Logistic", "frequency": "Frequency", "momentum": "Momentum"}
DETAILS = {
    "log_loss": "Log loss",
    "brier": "Brier score",
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
    "average_precision": "Average precision",
    "pr_auc": "PR-AUC (trapezoidal)",
}


def _number(value: float | None, spec: str = ".6f") -> str:
    return "—" if value is None else format(value, spec).replace("-", "−")


HELP = {
    "study": "The locked result records a one-time test. Development uses a separate simulation.",
    "ref": "Frequency uses past outcomes. Momentum uses the direction of recent returns.",
    "chart": "Calibration compares P(up) with the up rate. Confidence compares the "
    "probability of the predicted class with its accuracy.",
    "stock": "Stock filters apply only to the development replay.",
    "fold": "Each fold evaluates later dates after training on earlier observations.",
}


def _controls() -> tuple[bool, str, str, str, int]:
    with st.container(key="filters"):
        first, second, third = st.columns(3)

        def segment(col, label, choices, key):
            return col.segmented_control(
                label,
                choices,
                default=choices[0],
                key="research_" + key,
                help=HELP[key],
                required=True,
                width="stretch",
            )

        study = segment(first, "Evidence", ("Locked study", "Development"), "study")
        ref = segment(second, "Benchmark", ("Frequency", "Momentum"), "ref").lower()
        chart = segment(third, "Logistic diagnostic", ("Calibration", "Confidence"), "chart")
        if study == "Locked study":
            return True, ref, chart, "Both", 0
        left, right = st.columns([1, 2])
        stock = segment(left, "Fictional stock", STOCK_FILTERS, "stock")
        fold = segment(right, "Walk-forward window", FOLDS, "fold")
        return False, ref, chart, stock, FOLDS.index(fold)


def _summary(panel: dict, ref: str, bounds: list | None, stock: str, fold: int) -> str:
    delta = panel["gaps"][ref]
    name = NAMES[ref].lower()
    tag = "Higher loss" if delta > 0 else "Lower loss" if delta < 0 else "Equal loss"
    if bounds:
        role = "Primary" if ref == "frequency" else "Secondary"
        intro = f"Locked study · {role}"
        note = (
            f"95% paired interval<br><strong>{_number(bounds[0], '+.6f')} to "
            f"{_number(bounds[1], '+.6f')}</strong>"
        )
    else:
        intro = f"Development · {stock} · {FOLDS[fold]}"
        note = "Descriptive only. Five-session outcomes overlap."
    values = panel["metrics"]
    return f"""
    <section class="dark studygap">
      <div class="eyebrow">{intro}</div>
      <div class="big">{_number(delta, "+.6f")}</div>
      <div class="expression">Log loss · logistic minus {name}</div>
      <div class="verdict"><span>{tag} for logistic</span></div>
      <div class="line">Logistic regression <b>{values["logistic"]["log_loss"]:.6f}</b></div>
      <div class="line">{NAMES[ref]} <b>{values[ref]["log_loss"]:.6f}</b></div>
      <div class="interval">{note}</div>
    </section>"""


def _band(row: Band) -> str:
    marks = ""
    if row.count:
        a, b = row.estimate, row.observed
        marks = f"""
        <i class="connector" style="left:{min(a, b):.6%};width:{abs(a - b):.6%}"></i>
        <i class="estimate" style="left:{a:.6%}"></i>
        <i class="observed" style="left:{b:.6%}"></i>"""
    unit = "row" if row.count == 1 else "rows"
    date_unit = "date" if row.dates == 1 else "dates"
    return f"""
    <div class="bandrow">
      <span>{row.label}<small>{row.count} {unit} · {row.dates} {date_unit}</small></span>
      <div class="bandtrack" aria-hidden="true">{marks}</div>
      <b>{_number(row.estimate, ".1%")}</b><b>{_number(row.observed, ".1%")}</b>
    </div>"""


def _diagnostic(panel: dict, chart: str) -> str:
    calibration = chart == "Calibration"
    title = "Probability of a rise" if calibration else "Confidence in the predicted class"
    observed = "Up rate" if calibration else "Accuracy"
    rows = bands(panel, chart)
    top = next(g for g in reversed(rows) if g.count)
    if calibration:
        text = (
            f"The price rose in {top.events} of {top.count} cases in the {top.label} band. "
            f"The average estimated probability was {top.estimate:.1%}."
        )
    else:
        text = (
            f"In the {top.label} band, the model got {top.events} of {top.count} right "
            f"({top.observed:.1%}) with mean confidence of {top.estimate:.1%}."
        )
    return f"""
    <section class="card bandchart">
      <div class="line"><h2>{title}</h2><div class="legend">
        <i class="estimate"></i>Estimate<i class="observed"></i>{observed}</div></div>
      <div class="bandrow bandaxis"><span>Band</span>
        <div class="line"><span>0%</span><span>50%</span><span>100%</span></div>
        <span>Estimate</span><span>{observed}</span></div>
      <div class="bandbody">{"".join(_band(row) for row in rows)}</div>
      <div class="fine">{text}</div>
    </section>"""


def _coverage(p: dict) -> str:
    counts = (
        ("Issued", p["forecasts"]),
        ("Scored", p["scored"]),
        ("Excluded", p["forecasts"] - p["scored"]),
        ("Scored dates", p["dates"]),
        ("Up outcomes", p["positives"]),
    )
    return (
        '<div class="hf studycounts">'
        + "".join(f"<div>{name}<b>{n}</b></div>" for name, n in counts)
        + "</div>"
    )


def _results(panel: dict) -> str:
    rows = []
    for key, name in NAMES.items():
        m = panel["metrics"][key]
        rows.append(f"""<tr><td>{name}</td><td>{m["log_loss"]:.4f}</td>
            <td>{m["brier"]:.4f}</td><td>{m["accuracy"]:.1%}</td>
            <td>{_number(m["roc_auc"], ".3f")}</td></tr>""")
    (tn, fp), (fn, tp) = panel["confusion"]
    note = "Lower log loss and Brier scores are better."
    if panel["positives"] in (0, panel["scored"]):
        note = "Only one outcome class occurred. ROC-AUC and two-class metrics are unavailable."
    return f"""
    <div class="hf studyresults">
      <section class="card">
        <h2>Forecast quality</h2>
        <div class="scorewrap"><table><thead><tr><th>Model</th><th>Log loss</th>
          <th>Brier</th><th>Accuracy</th><th>ROC-AUC</th></tr></thead>
          <tbody>{"".join(rows)}</tbody></table></div>
        <div class="fine">{note}</div>
      </section>
      <section class="card">
        <h2>Logistic confusion matrix</h2>
        <table class="cmatrix"><thead><tr><th>Actual</th><th>Predicted flat or down</th>
        <th>Predicted up</th></tr></thead>
        <tbody><tr><td>Flat or down</td><td>{tn}</td><td>{fp}</td></tr>
        <tr><td>Up</td><td>{fn}</td><td>{tp}</td></tr></tbody></table>
        <div class="fine">{tn + tp} correct out of {panel["scored"]} at the 50% threshold.
        A flat return belongs to class 0.</div>
      </section>
    </div>"""


def _fold_table(panels: dict, ref: str, replay: dict) -> None:
    # Both stocks share the same dates and the same exclusive window boundaries.
    signals = schedule(replay, STOCKS[0])
    rows = []
    for i, label in enumerate(FOLDS[1:], 1):
        dates = [s for s in signals if s.fold == i]
        kept = [s.day for s in dates if not s.excluded]
        dropped = [s.day for s in dates if s.excluded]
        p = panels[str(i)]
        m = p["metrics"]
        rows.append(
            {
                "Window": label,
                "Training cutoff": replay["models"][i - 1]["training_cutoff"],
                "Scored signals": f"{kept[0]:%m-%d} – {kept[-1]:%m-%d}",
                "Excluded signals": f"{dropped[0]:%m-%d} – {dropped[-1]:%m-%d}",
                "Scored": p["scored"],
                "Up": p["positives"],
                "Logistic": _number(m["logistic"]["log_loss"]),
                NAMES[ref]: _number(m[ref]["log_loss"]),
                "Difference": _number(p["gaps"][ref], "+.6f"),
            }
        )
    with st.expander("Walk-forward log loss across all four folds"):
        st.write(
            "Each 2023 window uses a fresh fit. Signal dates use MM-DD. The final five signals "
            "per stock stay unscored because their five-session endpoints fall outside the fold."
        )
        st.dataframe(rows, hide_index=True, width="stretch")


def _details(panel: dict, source: dict, locked: bool) -> None:
    with st.expander("Full metrics, scoring rules and provenance"):
        rows = [
            {
                "Metric": label,
                **{name: _number(panel["metrics"][k][key]) for k, name in NAMES.items()},
            }
            for key, label in DETAILS.items()
        ]
        st.dataframe(rows, hide_index=True, width="stretch")
        st.write(
            "Log loss and Brier score weight stocks equally within a date, then dates equally. "
            "Classification, ranking and bins count individual scored rows. Dashes mark "
            "unavailable values. Each bin includes its lower edge. The last includes 100%."
        )
        st.write(
            "Calibration compares mean P(up) with the fraction that rose. Confidence uses "
            "the larger of P(up) and P(flat or down), then checks the predicted class. "
            "Two stocks may share a date across bins. Five-session returns overlap."
        )
        if locked:
            st.write(
                "The published synthetic model card covers a single fixed fit and one "
                "evaluation window from 26 July to 27 December 2023. The last five signal "
                "dates had no endpoint in the window. The paired interval uses 5,000 "
                "stationary bootstrap draws with mean block length 20 dates. It is conditional "
                "on this fitted model and simulation. Frequency is the primary benchmark."
            )
            st.code(f"Receipt   {source['receipt']}\nProtocol  {source['protocol']}", language=None)
        else:
            st.write(
                "Seed 42 uses the same two fictional stocks and 120 forecasts as Prediction "
                "replay. Only outcomes inside each fold count. These filters are descriptive. "
                "The locked study used a different simulation and training schedule."
            )
            st.code(f"Replay  {source['replay']}", language=None)


def render_research(docs: Path) -> None:
    """Keep stock and fold filters confined to the development replay."""
    locked, ref, chart, stock, fold = _controls()
    try:
        if locked:
            source = read_locked(docs)
        else:
            source = read_development(docs)
            replay = read_release(docs)
    except (ValueError, OSError):
        st.error("Research unavailable. Restore the reviewed synthetic files from Git.")
        return
    if locked:
        panel = source["panel"]
        bounds = source["intervals"][ref]
    else:
        panel = source["panels"][stock][str(fold)]
        bounds = None
    summary = _summary(panel, ref, bounds, stock, fold)
    st.html(
        f'<div class="hf stage">{summary}{_diagnostic(panel, chart)}</div>'
        + _coverage(panel)
        + _results(panel)
    )
    if not locked:
        _fold_table(source["panels"][stock], ref, replay)
    _details(panel, source, locked)
