"""Horizon Five · synthetic research explorer. Run from the repository root."""

import csv
import io
import sys
from importlib.util import find_spec
from math import ceil, floor
from pathlib import Path
from statistics import fmean

import streamlit as st

# A dashboard-only checkout has no installed research package. In development
# and wheel tests, keep using the installed package.
if find_spec("horizon_five") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from horizon_five.dashboard import METRICS, SIGNALS, Experiment, explore
from horizon_five.quality_view import render_quality
from horizon_five.replay_view import render_replay
from horizon_five.research_view import render_research

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/arshdeep189/horizon-five"
STUDIES = {"Model selection": "selection", "Recalibration": "recalibration"}
SIGNAL_NAMES = {"null": "None", "weak": "Weak", "strong": "Strong"}


def number(value: float) -> str:
    return f"{value:+.6f}".replace("-", "−")


def reset_demo() -> None:
    """Return this visitor to the original replay with the outcome hidden."""
    st.session_state.workspace = "Prediction replay"
    st.session_state.reset_replay = True


def header() -> None:
    st.html(ROOT / "dashboard.css")
    with st.container(
        key="masthead", horizontal=True, vertical_alignment="center", gap="small", wrap=False
    ):
        st.html(f"""
        <div class="hf mast">
          <div class="brand">
            <span class="mark" aria-hidden="true"></span>Horizon Five
          </div>
          <div class="tools"><span class="tag">Synthetic data</span>
          <a href="{REPO}" target="_blank" rel="noopener noreferrer"
             aria-label="Horizon Five on GitHub (opens in a new tab)">GitHub ↗</a></div>
        </div>
        """)
        st.button(
            "Reset",
            key="reset_demo",
            type="tertiary",
            icon=":material/restart_alt:",
            help="Return to the original replay and hide the outcome in this session.",
            on_click=reset_demo,
        )


def takeaway(e: Experiment) -> str:
    name = "Selection" if e.study == "selection" else "Recalibration"
    if e.wins > len(e.paths) / 2 and e.mean > 0:
        return (
            f"{name} won {e.wins} of {len(e.paths)} simulations, "
            "but larger setbacks outweighed those gains."
        )
    direction = "lower" if e.mean < 0 else "higher"
    return (
        f"{name} lowered loss in {e.wins} of {len(e.paths)} simulations. "
        f"Average loss was {direction} than for {e.names[1].lower()}."
    )


def result(e: Experiment) -> str:
    """Only the two preregistered comparisons receive an interval."""
    if e.interval:
        low, high = e.interval
        note = f"95% interval &nbsp; {number(low)} to {number(high)}"
        status = "Inconclusive"
        if high < 0:
            status = "Lower loss"
        elif low > 0:
            status = "Higher loss"
    else:
        note = "No preregistered interval for this view"
        status = "Descriptive"
    return f"""
    <section class="hf dark">
      <div class="eyebrow">Mean loss difference</div>
      <div class="big">{number(e.mean)}</div>
      <div class="expression">{e.names[0]} − {e.names[1].lower()}</div>
      <div class="verdict"><span>{status}</span></div>
      <div class="detail">{takeaway(e)}</div>
      <div class="interval">{note}</div>
    </section>"""


def chart(e: Experiment) -> str:
    """Draw signed, zero-anchored bars. Sort for inspection without changing the mean."""
    paths = sorted(e.paths, key=lambda p: p.difference)
    step = 0.001 * ceil((paths[-1].difference - paths[0].difference) / 0.004)
    low = floor(min(0, paths[0].difference) / step)
    high = ceil(max(0, paths[-1].difference) / step)

    def level(y: float) -> float:
        return 100 * (y / step - low) / (high - low)

    grid = ""
    for i in range(low, high + 1):
        label = f"{step * i:+.3f}".replace("-", "−") if i else "0"
        grid += (
            f'<div class="axis {"base" if not i else ""}" style="bottom:{level(i * step)}%">'
            f"<span>{label}</span></div>"
        )
    bars = ""
    for p in paths:
        d = p.difference
        size = abs(level(d) - level(0))
        bottom = level(min(d, 0))
        label = f"Seed {p.seed} · {number(d)}"
        bars += f"""
          <div class="slot" tabindex="0" role="img" aria-label="{label}">
            <div class="bar {"win" if d < 0 else "loss"}"
              style="bottom:{bottom}%;height:{size}%"></div>
            <span>{p.seed % 100:02d}</span><b>{label}</b>
          </div>"""
    return f"""
    <section class="hf card plot">
      <div class="line"><h2>Loss difference by simulation</h2>
      <div class="legend"><i></i>Lower loss<i></i>Higher loss</div></div>
      <div class="graph">{grid}{bars}</div>
      <div class="foot">Seed suffix · sorted by difference · negative favors
      {e.names[0].lower()}</div>
    </section>"""


def methods(e: Experiment) -> str:
    scores = [tuple(p[1:4]) for p in e.paths]
    table = ""
    for name, column in zip(e.names, zip(*scores, strict=True), strict=True):
        wins = sum(a < p.reference for a, p in zip(column, e.paths, strict=True))
        cell = "Reference" if name == e.names[1] else f"{wins} / {len(scores)}"
        table += f"<tr><td>{name}</td><td>{fmean(column):.6f}</td><td>{cell}</td></tr>"
    return f"""
    <section class="hf card">
      <h2>Method scores</h2>
      <div class="fine">Wins count simulations with lower loss than {e.names[1].lower()}.</div>
      <table><thead><tr><th>Method</th><th>{e.metric}</th><th>Wins</th></tr></thead>
      <tbody>{table}</tbody></table>
      <div class="fine">Lower scores are better. Means use all 20 simulations.</div>
    </section>"""


def decisions(e: Experiment) -> str:
    selection = e.study == "selection"
    title = "Model choices" if selection else "Calibration decisions"
    rows = ""
    for name, n in e.decisions:
        rows += f"""
          <div class="choice"><span>{name}</span>
          <div><div style="width:{n}%"></div></div><strong>{n}</strong></div>"""
    note = ""
    if not selection:
        note = (
            "A positive slope allowed the sigmoid adjustment. Otherwise the model "
            "kept its original probability. Both outcomes contribute to the policy score."
        )
    return f"""
    <section class="hf card choices">
      <h2>{title}</h2>
      <div class="fine">100 decisions across 20 simulations and 5 walk-forward folds.</div>
      <div class="tracks">{rows}</div><div class="fine">{note}</div>
    </section>"""


def details(e: Experiment) -> None:
    with st.expander("How to read this experiment"):
        if e.study == "selection":
            st.write(
                "Before each evaluation fold, two earlier validation windows determined "
                "which of eight configurations to use. The reference keeps the same "
                "11-feature logistic recipe with C = 1. Both are refitted in each fold."
            )
        else:
            st.write(
                "Each fold compares raw logistic probabilities with a sigmoid fitted on a "
                "later, separate calibration block. When its slope was nonpositive, "
                "the policy used raw probabilities. Those fallbacks stay in the results."
            )
        st.write(
            "Signal strength controls how much recent simulated volume influences future "
            "price moves. Each simulation has 12 fictional stocks and 975 scored dates. "
            "The five folds use later periods for evaluation and exclude the final five "
            "signal dates of each fold from scoring. Each method has 234,000 scored "
            "stock-dates in this view. The studies use different seeds."
        )
        st.write(
            "Log loss penalizes confident mistakes heavily. Brier score measures squared "
            "probability error. Historical frequency estimates the positive rate from "
            "training labels with smoothing. The mean difference uses unrounded paired "
            "scores, with equal weight per stock within date, then date, then simulation."
        )
        st.write(
            "Only weak-signal log loss was the primary comparison in each study. "
            "Its 95% interval uses 5,000 bootstrap draws of whole paired simulations. "
            "An interval spanning zero leaves the direction unresolved. Other views are "
            "descriptive. No NSE data, trading performance or live signals appear here."
        )
        st.markdown(
            f"[Study report]({REPO}/blob/74b6141/docs/{e.study}-results.md) · "
            f"[Registered protocol]({REPO}/blob/74b6141/docs/{e.study}-protocol.json)"
        )
        st.code(f"Protocol  {e.protocol}\nReceipt   {e.receipt}", language=None)
    with st.expander("Simulation records and CSV export"):
        data = e.records()
        st.caption(
            f"Policy = {e.names[0]} · Reference = {e.names[1]} · Difference = policy − reference"
        )
        st.dataframe(
            data,
            column_order=["seed", "policy", "reference", "frequency", "difference"],
            hide_index=True,
            column_config={
                key: st.column_config.NumberColumn(format="%.8f")
                for key in ("policy", "reference", "frequency", "difference")
            },
        )
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
        metric = e.metric.lower().replace(" ", "-")
        st.download_button(
            "Download 20 synthetic records",
            out.getvalue(),
            file_name=f"synthetic-{e.study}-{e.signal}-{metric}.csv",
            mime="text/csv",
            on_click="ignore",
        )


def comparison() -> None:
    with st.container(key="filters"):
        left, middle, right = st.columns([1, 1, 1])
        study = left.selectbox(
            "Study",
            list(STUDIES),
            key="study",
            help="Compare model selection with fixed logistic, or recalibration with raw scores.",
        )
        signal = middle.segmented_control(
            "Signal strength",
            SIGNALS,
            format_func=SIGNAL_NAMES.get,
            default="weak",
            required=True,
            width="stretch",
            key="signal",
            help="How strongly we made past volume influence future returns in the simulation.",
        )
        metric = right.segmented_control(
            "Scoring metric",
            METRICS,
            default=METRICS[0],
            required=True,
            width="stretch",
            key="metric",
            help="Lower is better. Log loss penalizes confident mistakes especially heavily.",
        )
    try:
        e = explore(ROOT / "docs", STUDIES[study], signal, metric)
    except (OSError, ValueError):
        st.error("Study file unavailable or changed. Restore the reviewed summary from Git.")
        return
    st.html(
        f'<div class="hf stage">{result(e)}{chart(e)}</div>'
        f'<div class="hf pair">{methods(e)}{decisions(e)}</div>'
    )
    details(e)


def main() -> None:
    st.set_page_config(page_title="Horizon Five · Research", page_icon="◒", layout="wide")
    header()
    workspace = st.segmented_control(
        "Workspace",
        (
            "Prediction replay",
            "Explain forecast",
            "Forecast comparison",
            "Research",
            "Data quality",
        ),
        default="Prediction replay",
        required=True,
        key="workspace",
        label_visibility="collapsed",
    )
    summary = {
        "Prediction replay": (
            "Choose a fictional stock and date. Reveal the next five closes to check the forecast."
        ),
        "Explain forecast": (
            "See how 11 inputs shaped this forecast. Change one input to explore its effect."
        ),
        "Forecast comparison": (
            "Compare two methods across 20 simulations. A negative difference favors the first."
        ),
        "Research": (
            "Pooled logistic log loss was lower than both benchmarks in development and "
            "higher in the locked simulation."
        ),
        "Data quality": ("Introduce a fault in a temporary copy and see which checks catch it."),
    }[workspace]
    title = "Research &amp; evaluation" if workspace == "Research" else workspace
    st.html(f'<div class="hf intro"><h1>{title}</h1><div>{summary}</div></div>')
    if workspace == "Forecast comparison":
        comparison()
    elif workspace == "Research":
        render_research(ROOT / "docs")
    elif workspace == "Data quality":
        render_quality(ROOT / "docs")
    else:
        render_replay(ROOT / "docs", explaining=workspace == "Explain forecast")
    st.caption(
        "Synthetic studies only. No live NSE forecasts.   ·   "
        f"[Source code]({REPO})   ·   [Research limits]({REPO}/blob/main/docs/market-review.md)"
    )


if __name__ == "__main__":
    main()
