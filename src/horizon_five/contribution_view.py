"""Read-only explanation of a single synthetic forecast with its own fold weights."""

from datetime import date
from math import fsum
from pathlib import Path

import streamlit as st

from horizon_five.contributions import Explanation, decompose, read_evidence
from horizon_five.replay import Signal

LABELS = {
    "log_return_1": ("Return · 1 session", "Log change from the previous close."),
    "log_return_5": ("Return · 5 sessions", "Log change over the last five sessions."),
    "log_return_20": ("Return · 20 sessions", "Log change over the last 20 sessions."),
    "lag_return_1": ("Previous return", "One-session log return ending at the previous close."),
    "sma_distance_20": (
        "SMA distance · 20",
        "Closing price divided by its 20-session average, minus one.",
    ),
    "rsi_centered_14": (
        "Centered RSI · 14",
        "RSI minus 50, divided by 50. A value of zero means RSI is 50.",
    ),
    "volatility_20": (
        "Volatility · 20",
        "Sample standard deviation of the last 20 daily log returns.",
    ),
    "atr_ratio_14": ("ATR ratio · 14", "Average true range divided by the closing price."),
    "relative_volume_20": (
        "Relative volume · 20",
        "Volume divided by the average over the prior 20 sessions.",
    ),
    "market_return_5": ("Market · 5 sessions", "Five-session log return of the fictional index."),
    "market_return_20": (
        "Market · 20 sessions",
        "Twenty-session log return of the fictional index.",
    ),
}


def _signed(value: float) -> str:
    return f"{value:+.3f}".replace("-", "−")


def _summary(symbol: str, signal: Signal, result: Explanation) -> str:
    higher = fsum(max(0, t.contribution) for t in result.terms)
    lower = fsum(min(0, t.contribution) for t in result.terms)
    return f"""
    <section class="dark forecast scorecard">
      <div class="eyebrow">{symbol} · {signal.day:%d %b %Y}</div>
      <div class="big">{signal.probability:.1%}</div>
      <div class="expression">Probability of a rise over five sessions</div>
      <div class="scorelines">
        <div class="line">Intercept <b>{_signed(result.intercept)}</b></div>
        <div class="line">Positive contributions <b>{_signed(higher)}</b></div>
        <div class="line">Negative contributions <b>{_signed(lower)}</b></div>
        <div class="line">Final log-odds <b>{_signed(result.score)}</b></div>
      </div>
      <div class="interval">At all 11 training means, the estimate is
        <strong>{result.baseline:.1%}</strong>.</div>
    </section>"""


def _chart(result: Explanation, breakdown: str) -> str:
    if breakdown == "Groups":
        rows = [(k.capitalize(), v) for k, v in result.groups]
        note = "Each bar sums a group’s contributions. Opposing inputs can cancel out."
    else:
        rows = [(LABELS[t.name][0], t.contribution) for t in result.terms]
        note = "Bars add to the intercept in log-odds. They are not percentage points."
    rows.sort(key=lambda pair: abs(pair[1]), reverse=True)
    peak = abs(rows[0][1]) or 1.0
    bars = []
    for label, amount in rows:
        width = abs(amount) / peak * 50
        side = "raise" if amount >= 0 else "lower"
        bars.append(f"""
        <div class="driver {side}">
          <span>{label}</span>
          <div aria-hidden="true"><i style="width:{width:.6f}%"></i></div>
          <b>{_signed(amount)}</b>
        </div>""")
    return f"""
    <section class="card drivers">
      <div class="line"><h2>Contributions to the score</h2>
        <div class="legend"><i></i>Raises <i></i>Lowers</div></div>
      <div class="driverlist {breakdown.lower()}">{"".join(bars)}</div>
      <div class="fine">{note}</div>
    </section>"""


def _inspect(result: Explanation) -> None:
    terms = {t.name: t for t in result.terms}
    ranked = sorted(terms, key=lambda k: abs(terms[k].contribution), reverse=True)
    with st.container(key="inspect", border=True):
        left, right = st.columns([1, 2], gap="large")
        with left:
            name = st.selectbox(
                "Inspect one input",
                ranked,
                key="inspect_feature",
                format_func=lambda k: LABELS[k][0],
            )
            st.html(f'<div class="hf"><div class="fine">{LABELS[name][1]}</div></div>')
        t = terms[name]
        adjusted = result.at_mean(name)
        delta = 100 * (adjusted - result.probability)
        with right:
            st.html(f"""
            <div class="hf sensitivity">
              <h2>What if this input were at its training mean?</h2>
              <div class="compare">{result.probability:.1%} <span>→</span> {adjusted:.1%}
                <b>{delta:+.2f} percentage points</b></div>
              <div class="fine">Observed <strong>{t.value:.4f}</strong> ·
                Training mean <strong>{t.mean:.4f}</strong> ·
                Standardized value <strong>{t.z:+.3f}</strong> ×
                Weight <strong>{t.weight:+.3f}</strong> = <strong>{_signed(t.contribution)}</strong>
                log-odds</div>
            </div>""")
        st.caption(
            "Only this input changes. The other ten stay fixed, even when they are correlated. "
            "This illustrates the fitted model’s sensitivity and cannot establish causation."
        )


def _details(result: Explanation, signal: Signal, model: dict) -> None:
    with st.expander("Calculation and model details"):
        st.write(
            "Subtract the training mean from each input and divide by its training scale. "
            "Multiply by its weight, sum the contributions and add the intercept. "
            "The sigmoid converts this score to the original raw probability."
        )
        st.latex(r"p(\mathrm{up})=\frac{1}{1+e^{-s}}")
        records = [
            {
                "Input": t.name,
                "Observed": t.value,
                "Mean": t.mean,
                "Scale": t.scale,
                "Standardized": t.z,
                "Weight": t.weight,
                "Contribution": t.contribution,
            }
            for t in result.terms
        ]
        st.dataframe(
            records,
            hide_index=True,
            width="stretch",
            column_config={
                key: st.column_config.NumberColumn(format="%.6f")
                for key in records[0]
                if key != "Input"
            },
        )
        st.caption(
            f"Fold {signal.fold} / 4 · Training cutoff "
            f"{date.fromisoformat(model['training_cutoff']):%d %b %Y} · "
            f"{model['fit_rows']} training rows · Raw logistic regression · Synthetic seed 42"
        )
        st.code(f"Model     {model['version']}\nSnapshot  {signal.snapshot}", language=None)


def render_explanation(
    docs: Path, symbol: str, signal: Signal, model: dict, breakdown: str
) -> None:
    """Never render a partial explanation if the evidence differs from the release."""
    try:
        result = decompose(read_evidence(docs), signal, model)
    except (ValueError, OSError):
        st.error("Explanation unavailable. Restore the reviewed synthetic evidence from Git.")
        return
    st.html(
        f'<div class="hf stage">{_summary(symbol, signal, result)}{_chart(result, breakdown)}</div>'
    )
    if signal.excluded:
        st.caption("Outside this fold’s scoring window. This issued forecast remains unscored.")
    _inspect(result)
    _details(result, signal, model)
