"""Offline structural and provenance review for the fixed January engineering pilot."""

import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from quantlens.data.upstox import NIFTY_INDEX

from horizon_five.data.audit import audit_archive
from horizon_five.data.benchmark import validate_benchmark
from horizon_five.data.calendar import sessions
from horizon_five.data.history import END, PILOT_CALENDAR, START
from horizon_five.data.snapshots import Snapshot, SnapshotSpec, load_snapshot
from horizon_five.data.universe import CANDIDATES, Decision, history_reasons
from horizon_five.data.upstox import PILOT_SYMBOLS
from horizon_five.data.validation import validate_panel


def audited_head(root: Path) -> Snapshot:
    """Replay the unique head of an idle private archive after integrity checks."""
    if any(p.is_symlink() or p.is_junction() for p in (root.parent, root, root / "catalog.sqlite")):
        raise ValueError("Unexpected pilot path")
    if audit_archive(root).unreferenced_files:
        raise ValueError("Review unreferenced files first")
    with closing(
        sqlite3.connect((root / "catalog.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        heads = db.execute("""
            SELECT snapshot_id FROM snapshots AS s WHERE NOT EXISTS
            (SELECT 1 FROM snapshots AS c WHERE c.parent_id=s.snapshot_id)
        """).fetchall()
    if len(heads) != 1:
        raise ValueError("No unique pilot snapshot")
    return load_snapshot(root, heads[0][0])


def assess_pilot(root: Path, expected: SnapshotSpec) -> tuple[Decision, ...]:
    """Audit the January archive without returning prices or authorizing training."""
    state = audited_head(root)
    m = state.manifest
    if (
        expected.panel.source != "upstox.v3.historical-candle"
        or expected.panel.is_synthetic
        or expected.panel.calendar != PILOT_CALENDAR
        or expected.panel.universe != "nse-eq-january-pilot-v1"
        or expected.benchmark_key != NIFTY_INDEX
        or expected.query_start != START
        or expected.query_end != END
        or m["equities"]["spec"] != asdict(expected.panel)
        or any(state.equities.attrs.get(k) != v for k, v in m["equities"]["spec"].items())
        or m["benchmark"]["spec"] != expected.index_spec()
        or m["terms_ref"] != expected.terms_ref
        or m["terms_reviewed_on"] != expected.terms_reviewed_on.isoformat()
        or m["query_start"] != START.isoformat()
        or m["query_end"] != END.isoformat()
        or m["symbols"] != sorted(PILOT_SYMBOLS)
    ):
        raise ValueError("Expected the original January pilot scope and declarations")
    days = sessions(START, END)
    validate_benchmark(state.benchmark, days)
    validate_panel(state.equities, sessions=days, symbols=PILOT_SYMBOLS)
    decisions = []
    for symbol in CANDIDATES:
        if symbol not in PILOT_SYMBOLS:
            decisions.append(Decision(symbol, END, ("NOT_ACQUIRED",)))
            continue
        # No time-stamped identity chain or vintage proof is bound to this archive.
        problems = ["IDENTITY_HISTORY", "POINT_IN_TIME"]
        problems.extend(history_reasons(len(days)))
        if (state.equities.xs(symbol, level="symbol").volume == 0).any():
            problems.append("ZERO_VOLUME")
        declarations = {
            "ACTIONS": expected.panel.actions,
            "PRICE_BASIS": expected.panel.price_basis,
            "VOLUME_BASIS": expected.panel.volume_basis,
            "INDEX_BASIS": expected.benchmark_basis,
        }
        problems.extend(code for code, value in declarations.items() if value == "unverified")
        decisions.append(Decision(symbol, END, tuple(problems)))
    return tuple(decisions)
