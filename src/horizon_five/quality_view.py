"""Streamlit data-quality workspace for the synthetic development replay."""

import json
from datetime import date
from pathlib import Path

import streamlit as st

from horizon_five.data.calendar import CALENDAR_ID, forecast_cutoff
from horizon_five.quality import CASES, PANEL, Audit, Release, inspect, load_release
from horizon_five.replay import RELEASE, STOCKS
from horizon_five.research import DEVELOPMENT

NOTES = {
    "Original data": (
        "All six closes are present. The endpoint stays inside the fold, so the original "
        "forecast can be scored."
    ),
    "Missing stock bar": (
        "The fifth close is missing for this stock. Using the next available row would "
        "extend the horizon to six sessions. Leave the outcome unknown."
    ),
    "Missing equity session": (
        "Both stocks lost the same session. The independent calendar catches the gap "
        "even when the two histories agree. The benchmark stays separate."
    ),
    "Duplicate replaces a bar": (
        "A second copy of the fourth bar replaces the fifth. The total row count looks "
        "right, but one stock-date is missing. The validator rejects the duplicate first."
    ),
    "High below close": (
        "The fifth close exceeds the reported high. Every date is present, but the "
        "candle is impossible. Check the source before computing a return."
    ),
    "Zero volume": (
        "A zero share count passes the structural check. Our target rule still withholds "
        "the outcome because the fifth close has zero trading volume."
    ),
}


def _controls(source: Release) -> tuple[str, date, str]:
    with st.container(key="filters"):
        first, second, third = st.columns([1.25, 1, 1])
        case = first.selectbox(
            "Validation case",
            CASES,
            key="quality_case",
            help="Change a temporary copy of the inputs. Saved forecasts and scores stay fixed.",
        )
        stock = second.segmented_control(
            "Fictional stock",
            STOCKS,
            default=STOCKS[0],
            required=True,
            width="stretch",
            key="quality_stock",
        )
        days = [s.day.isoformat() for s in source.signals[stock] if not s.excluded]
        stamp = third.selectbox(
            "Signal close",
            days,
            index=days.index("2023-06-14"),
            key="quality_date",
            format_func=lambda d: date.fromisoformat(d).strftime("%d %b %Y"),
            help="Only the 40 dates with an endpoint inside their original fold are selectable.",
        )
    return stock, date.fromisoformat(stamp), case


def _status(test: Audit, expected: int) -> str:
    label = "Original panel" if test.case == CASES[0] else "Test copy"
    return f"""
    <section class="dark qstatus">
      <div class="eyebrow">{label} · Stock-date coverage</div>
      <div class="big">{test.distinct} <span>/ {expected}</span></div>
      <div class="expression">Distinct stock-dates present</div>
      <div class="qflag {test.status.lower()}">{test.status}</div>
      <div class="line">Equity rows <b>{test.rows}</b></div>
      <div class="line">Missing stock-dates <b>{test.missing}</b></div>
      <div class="line">Duplicate rows <b>{test.duplicates}</b></div>
      <div class="line">Invalid price ranges <b>{test.invalid_ranges}</b></div>
      <div class="line">Zero-volume rows <b>{test.zero_volume}</b></div>
    </section>"""


def _trace(test: Audit) -> str:
    nodes = []
    for i, (day, state) in enumerate(test.timeline):
        label = "Signal" if i == 0 else f"t + {i}"
        style = "present" if state == "Present" else "flagged"
        nodes.append(f"""
          <div class="qnode {style}">
            <span>{label}</span><i></i>
            <b>{day:%d %b}</b><small>{state}</small>
          </div>""")
    last = test.signal.endpoint
    return f"""
    <section class="card qtrace">
      <div class="line"><h2>Five-session window</h2>
        <span class="asof">{test.stock} · Fold {test.signal.fold} of 4</span></div>
      <div class="qrail">{"".join(nodes)}</div>
      <div class="qnote"><strong>Scheduled endpoint · {last:%d %b %Y}</strong>
      <div>{NOTES[test.case]}</div></div>
      <div class="fine">Tests change a temporary copy. The saved forecasts stay unchanged.</div>
    </section>"""


def _coverage(source: Release, test: Audit) -> str:
    signals = source.signals[test.stock]
    rows = []
    for i in range(1, len(source.models) + 1):
        dates = [s for s in signals if s.fold == i]
        tiles = []
        for s in dates:
            state = "excluded" if s.excluded else "scored"
            selected = " selected" if s.day == test.signal.day else ""
            tiles.append(f'<i class="qcell {state}{selected}" title="{s.day:%d %b} · {state}"></i>')
        rows.append(f"""
        <div class="qwindow">
          <span>Fold {i}</span><div>{"".join(tiles)}</div>
          <span>{dates[0].day:%d %b} – {dates[-1].day:%d %b}</span>
        </div>""")
    total = sum(len(x) for x in source.signals.values())
    lost = sum(s.excluded for items in source.signals.values() for s in items)
    return f"""
    <section class="card qfolds">
      <div class="line"><h2>Original replay coverage</h2>
        <div class="legend"><i></i>Scored <i></i>Excluded</div></div>
      <div class="fine">{total} forecasts · {total - lost} scored · {lost} excluded</div>
      <div class="qwindows">{"".join(rows)}</div>
      <div class="fine">Each tile represents one signal date for both stocks. The last five
      dates in each fold lack an endpoint inside that fold. The outline marks your selection.</div>
    </section>"""


def _readiness() -> str:
    return """
    <section class="card qhold">
      <div class="line"><h2>NSE research</h2><span>On hold</span></div>
      <div class="fine">The public demo uses fictional stocks. No real stock has passed
      the study’s data checks.</div>
      <div class="qitems">
        <div>Daily price and volume units</div>
        <div>Corporate actions and dated identities</div>
        <div>Calendar and benchmark coverage</div>
        <div>Publication times and revisions</div>
        <div>Permissions for each intended use</div>
      </div>
      <div class="fine">These checks remain open under the
      <a href="https://github.com/arshdeep189/horizon-five/blob/main/docs/market-review.md"
      target="_blank" rel="noopener noreferrer">31 Dec 2026 review</a>.</div>
    </section>"""


def audit_record(source: Release, test: Audit) -> dict:
    """Allowlist public provenance and the selected diagnostic. No prices or outcomes."""
    model = source.models[test.signal.fold - 1]
    return {
        "scope": "synthetic_development_diagnostic",
        "seed": 42,
        "revision": source.revision,
        "calendar": CALENDAR_ID,
        "sessions": len(source.benchmark),
        "expected_equity_rows": len(source.bars),
        "panel_sha256_lf": PANEL,
        "replay_sha256_lf": RELEASE,
        "development_sha256_lf": DEVELOPMENT,
        "model_version": model["version"],
        "training_cutoff": model["training_cutoff"],
        "snapshot": test.signal.snapshot,
        "fold": test.signal.fold,
        "signal": test.signal.day.isoformat(),
        "decision": forecast_cutoff(test.signal.day).isoformat(),
        "endpoint": test.signal.endpoint.isoformat(),
        "status": test.status,
        "test": {
            "case": test.case,
            "stock": test.stock,
            "rows": test.rows,
            "distinct": test.distinct,
            "missing": test.missing,
            "duplicates": test.duplicates,
            "invalid_ranges": test.invalid_ranges,
            "zero_volume": test.zero_volume,
            "rule": test.rule,
        },
        "sessions_checked": [[d.isoformat(), state] for d, state in test.timeline],
    }


def _details(source: Release, test: Audit) -> None:
    with st.expander("Data sources, checks and audit download"):
        st.write(
            "Seed 42 produced two fictional equity series and a separate MARKET index. "
            "The replay maps them to 164 scheduled sessions from 2 January to 30 August "
            "2023. Simulated share volumes were multiplied by 30 before eligibility checks."
        )
        st.write(
            "Each decision uses 60 equity sessions through the signal close, a stable "
            "identity and a synthetic history with no corporate actions. The cutoff is "
            "08:30 IST before the next session. The outcome requires the fifth scheduled "
            "close. An unavailable outcome stays unknown."
        )
        st.write(
            "The app checks the three public file digests, equity bars, index dates and "
            "values, replay closes and scored counts by stock and fold. The test below "
            "covers one copy of the equity panel. It never retrains or rescores a model."
        )
        record = audit_record(source, test)
        text = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2)
        st.code(text, language="json")
        st.download_button(
            "Download synthetic audit",
            text,
            file_name="horizon-five-synthetic-audit.json",
            mime="application/json",
            on_click="ignore",
        )


def render_quality(docs: Path) -> None:
    """Only an intact baseline may be used for simulated data-quality failures."""
    try:
        source = load_release(docs)
    except (ValueError, OSError):
        st.error("Data quality unavailable. Restore the reviewed synthetic files from Git.")
        return
    stock, day, case = _controls(source)
    test = inspect(source, stock, day, case)
    st.html(
        f'<div class="hf stage">{_status(test, len(source.bars))}{_trace(test)}</div>'
        f'<div class="hf qbottom">{_coverage(source, test)}{_readiness()}</div>'
    )
    _details(source, test)
