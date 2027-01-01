"""Presentation of already-issued synthetic forecasts. No estimator or provider imports."""

from collections import Counter
from datetime import date
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from horizon_five.contribution_view import render_explanation
from horizon_five.replay import STOCKS, WINDOWS, Frame, Price, project, read_release, schedule

TEAL = "#087f75"
VIOLET = "#7964ce"


def price_chart(frame: Frame) -> go.Figure:
    """Use consecutive session positions. Do not create weekend candles or future ticks."""
    last = len(frame.prices) - 1
    displayed = frame.prices + frame.revealed
    fig = go.Figure()

    def trace(points: tuple[Price, ...], offset: int, name: str, color: str) -> None:
        fig.add_scatter(
            x=list(range(offset, offset + len(points))),
            y=[p.close for p in points],
            customdata=[p.day.strftime("%d %b %Y") for p in points],
            mode="lines+markers",
            line={"color": color, "width": 2.5, "dash": "dash" if offset else "solid"},
            marker={"size": [0] * (len(points) - 1) + [8], "color": color},
            name=name,
            hovertemplate="%{customdata}<br>" + name + "  <b>%{y:.3f}</b><extra></extra>",
        )

    trace(frame.prices, 0, "Close", TEAL)
    if frame.revealed:
        trace((frame.prices[-1], *frame.revealed), last, "Later close", VIOLET)
        fig.add_vline(x=last, line_color="#98a5b9", line_dash="dot", line_width=1)
    end = len(displayed) - 1
    ticks = [round(i * end / 4) for i in range(5)]
    fig.update_layout(
        template="none",
        height=216,
        margin={"t": 10, "r": 24, "l": 46, "b": 32},
        showlegend=False,
        hovermode="closest",
        hoverdistance=-1,
        hoverlabel={"bgcolor": "#122c45", "font_color": "white"},
        font={"family": "sans-serif", "size": 11, "color": "#526681"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={
            "tickvals": ticks,
            "ticktext": [displayed[i].day.strftime("%d %b") for i in ticks],
            "range": [-0.4, end + 0.4],
            "showgrid": False,
            "zeroline": False,
            "fixedrange": True,
        },
        yaxis={
            "nticks": 5,
            "gridcolor": "#e2e9f1",
            "zeroline": False,
            "fixedrange": True,
        },
    )
    return fig


def _reset() -> None:
    st.session_state.show_outcome = False


def _step(target: str) -> None:
    st.session_state.signal_date = target
    _reset()


def _filters(data: dict, *, explaining: bool) -> tuple[str, date, int | str]:
    restarting = st.session_state.pop("reset_replay", False)
    if restarting:
        st.session_state.stock = STOCKS[0]
        st.session_state.window = WINDOWS[-1]
        _reset()
    with st.container(key="filters"):
        left, middle, right = st.columns([1, 1.3, 1], vertical_alignment="bottom")
        symbol = left.segmented_control(
            "Fictional stock",
            STOCKS,
            default=None if restarting else STOCKS[0],
            required=True,
            width="stretch",
            key="stock",
            on_change=_reset,
        )
        signals = schedule(data, symbol)
        dates = [s.day.isoformat() for s in signals]
        default = max(i for i, s in enumerate(signals) if not s.excluded)
        if restarting:
            st.session_state.signal_date = dates[default]
        with middle.container(
            horizontal=True, vertical_alignment="bottom", wrap=False, gap="xxsmall"
        ):
            stamp = st.selectbox(
                "Signal close",
                dates,
                index=0 if "signal_date" in st.session_state else default,
                key="signal_date",
                help="Inputs stop at this close. The decision follows at 08:30 IST "
                "before the next simulated session.",
                on_change=_reset,
                format_func=lambda d: date.fromisoformat(d).strftime("%d %b %Y"),
            )
            i = dates.index(stamp)
            st.button(
                "←",
                key="previous",
                help="Previous session",
                disabled=i == 0,
                on_click=_step,
                args=(dates[max(0, i - 1)],),
            )
            st.button(
                "→",
                key="next",
                help="Next session",
                disabled=i == len(dates) - 1,
                on_click=_step,
                args=(dates[min(len(dates) - 1, i + 1)],),
            )
        if explaining:
            breakdown = right.segmented_control(
                "Breakdown",
                ("Features", "Groups"),
                default="Features",
                required=True,
                width="stretch",
                key="breakdown",
                help="Group related inputs to see their combined effect on log-odds.",
            )
            return symbol, date.fromisoformat(stamp), breakdown
        window = right.segmented_control(
            "Chart sessions",
            WINDOWS,
            default=None if restarting else WINDOWS[-1],
            required=True,
            width="stretch",
            key="window",
            help="Only the chart changes. Every forecast uses 60 sessions of history.",
        )
    return symbol, date.fromisoformat(stamp), window


def _prediction(frame: Frame) -> None:
    p = frame.signal.probability
    direction = "Up" if frame.signal.up else "Flat or down"
    forecast, chart = st.columns([0.35, 0.65])
    with forecast:
        st.html(f"""
        <div class="hf"><section class="dark forecast">
          <div class="eyebrow">{frame.symbol} · Probability of a rise</div>
          <div class="big">{p:.1%}</div>
          <div class="expression">Over the next five trading sessions</div>
          <div class="balance"><div style="width:{p * 100:.6f}%"></div></div>
          <div class="split"><span>Up {p:.1%}</span><span>Flat or down {1 - p:.1%}</span></div>
          <div class="call">Predicted class <strong>{direction}</strong></div>
          <div class="interval">Raw logistic estimate · 50% threshold</div>
        </section></div>""")
    with chart.container(key="price", border=True, gap="xxsmall"):
        close = frame.prices[-1].close
        later = '<span class="later">Later closes</span>' if frame.revealed else ""
        st.html(f"""
        <div class="hf line"><h2>{frame.symbol} · Closing price</h2>
        <span class="anchor">{frame.signal.day:%d %b} &nbsp; <strong>{close:.2f}</strong></span>
        </div>""")
        st.plotly_chart(
            price_chart(frame),
            theme=None,
            width="stretch",
            config={"displayModeBar": False, "scrollZoom": False},
            alt=f"{frame.symbol} simulated closing prices through "
            f"{(frame.revealed or frame.prices)[-1].day}. Signal close {close:.2f}.",
        )
        st.html(f"""
        <div class="hf chartnote"><span class="known">Through signal close</span>
        {later}<span>Simulated price units</span></div>""")


def _result(frame: Frame) -> None:
    signal = frame.signal
    change = frame.change
    label = f"Fifth close · {signal.endpoint:%d %b}"
    if signal.excluded:
        note = "Outside this fold. Forecast retained and excluded from scoring."
    elif change is None:
        note = "Reveal the next five closes to check this prediction."
    else:
        actual = "Up" if change > 0 else "Flat or down"
        verdict = "Match" if signal.up == (change > 0) else "Miss"
        note = f"{actual} &nbsp; {change:+.2%} &nbsp; · &nbsp; {frame.revealed[-1].close:.2f} units"
        note += f" &nbsp; <b>{verdict}</b>"
    st.html(f'<div class="hf outcome"><strong>{label}</strong><span>{note}</span></div>')


def _history(frame: Frame) -> None:
    counts = Counter(p.status for p in frame.prior)
    scored = counts["Match"] + counts["Miss"]
    st.html(f"""
    <div class="hf line"><h2>Earlier forecasts · {frame.symbol}</h2>
      <span class="asof">As of {frame.signal.day:%d %b %Y} close</span></div>""")
    if not frame.prior:
        st.caption("This is the first forecast for this stock. Step forward to see its history.")
        return
    st.caption(
        f"{scored} scored · {counts['Match']} matches · {counts['Miss']} misses · "
        f"{counts['Pending']} pending · {counts['Excluded']} excluded at fold boundaries"
    )
    rows = []
    for record in frame.prior:
        s = record.signal
        actual = None
        if record.change is not None:
            actual = "Up" if record.change > 0 else "Flat or down"
        rows.append(
            {
                "Signal": s.day.isoformat(),
                "Fold": s.fold,
                "P(up)": s.probability * 100,
                "Predicted": "Up" if s.up else "Flat or down",
                "Fifth close": s.endpoint.isoformat(),
                "Return": None if record.change is None else record.change * 100,
                "Actual": actual,
                "Status": record.status,
            }
        )
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        height=min(315, 39 + 36 * len(rows)),
        placeholder="—",
        column_config={
            "P(up)": st.column_config.NumberColumn(format="%.2f%%"),
            "Return": st.column_config.NumberColumn(format="%+.2f%%"),
        },
    )


def _details(frame: Frame) -> None:
    model = frame.model
    with st.expander("Model, timing and provenance"):
        st.write(
            f"Fold {frame.signal.fold} of 4 · {model['fit_rows']} training examples. "
            f"Training signals ran from {model['training_start']} to "
            f"{model['last_fit_signal']}. The latest training outcome was observed on "
            f"{model['training_cutoff']}. The separate calibration window was unused."
        )
        st.write(
            "Each model fits a scaler and L2 logistic regression (C = 1) using eleven "
            "features. The chart range only changes the display. The input window stays "
            "at 60 sessions. Raw probabilities have no calibration guarantee."
        )
        st.write(
            "The target compares the fifth subsequent close with the signal close. "
            "A tie is class 0. The simulated decision follows the signal close, so this "
            "price change is not an executable return. The last five signals of each fold "
            "are never scored. Revealing the current outcome leaves earlier records as of "
            "the signal date."
        )
        st.write(
            "Development seed 42 · Two fictional equities with shared market shocks. "
            "This retrospective replay is separate from the locked evaluation, model "
            "comparison experiments and NSE data."
        )
        st.code(
            f"Generated (UTC)  {frame.generated_at}\n"
            f"Model version    {model['version']}\n"
            f"Training data    {model['training_snapshot_id']}\n"
            f"Signal inputs    {frame.signal.snapshot}",
            language=None,
        )


def render_replay(docs: Path, *, explaining: bool = False) -> None:
    """The selected symbol and date own the reveal state within the visitor's session."""
    try:
        data = read_release(docs)
    except (OSError, ValueError):
        st.error("Replay unavailable. Restore the reviewed synthetic forecast file from Git.")
        return
    symbol, day, window = _filters(data, explaining=explaining)
    if isinstance(window, str):
        signal = next(s for s in schedule(data, symbol) if s.day == day)
        render_explanation(docs, symbol, signal, data["models"][signal.fold - 1], window)
        return
    show = st.session_state.get("show_outcome", False)
    frame = project(data, symbol, day, window=window, reveal=show)
    _prediction(frame)
    with st.container(key="result", border=True):
        left, right = st.columns([1, 2], vertical_alignment="center")
        left.toggle(
            "Reveal outcome",
            key="show_outcome",
            disabled=frame.signal.excluded,
            help="The last five forecasts in each fold remain visible. Their outcomes "
            "fall outside the scoring window and stay hidden.",
        )
        with right:
            _result(frame)
    cutoff = date.fromisoformat(frame.model["training_cutoff"])
    st.html(f"""<div class="hf timing">
    <span>Signal close <b>{day:%d %b %Y}</b></span>
    <span>Decision <b>{frame.cutoff:%d %b · %H:%M} IST</b></span>
    <span>Training cutoff <b>{cutoff:%d %b %Y}</b></span>
    <span>Fold <b>{frame.signal.fold} / 4</b></span></div>""")
    _history(frame)
    _details(frame)
