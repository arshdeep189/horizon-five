"""Fictional H1 records only, including a temporary archive for read-only checks."""

import runpy
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from horizon_five.data import development
from horizon_five.data.calendar import sessions
from horizon_five.data.history import _EQUITY_KEYS
from horizon_five.data.market_review import (
    HEADER,
    Comparison,
    Membership,
    Scope,
    compare_request,
    pilot_scope,
    reconcile,
)
from horizon_five.data.snapshots import save_snapshot
from horizon_five.data.universe import CANDIDATES
from horizon_five.data.upstox import PILOT_SYMBOLS
from horizon_five.data.validation import PanelError

DAYS = sessions(development.START, development.END)
CLI = Path(__file__).resolve().parents[1] / "examples" / "check_market_review.py"
NAMES = "TCS,INFY,ICICIBANK,HDFCBANK,ITC,HINDUNILVR,RELIANCE,ONGC,MARUTI,M&M,SUNPHARMA,DRREDDY"
FIELDS = "date,symbol,isin,open,high,low,close,volume,source_id"
SECRET = "FICTIONAL_PRIVATE_SOURCE"


def test_frozen_universe_and_same_size_substitution():
    assert tuple(NAMES.split(",")) == CANDIDATES
    assert compare_request(", ".join(reversed(CANDIDATES)).lower()) == Membership((), ())
    assert compare_request(NAMES.replace("MARUTI", "OTHER")) == Membership(("MARUTI",), ("OTHER",))


@pytest.mark.parametrize("text", ["", "TCS, tcs", "TCS,,INFY", "TCS,", "TCS,NIFTY 50", "M＆M"])
def test_invalid_lists(text):
    with pytest.raises(ValueError):
        compare_request(text)


def test_calendar_ceiling_is_independent_of_observed_bars():
    assert pilot_scope() == Scope(122, date(2023, 3, 28), date(2023, 6, 22), 58)
    assert len(PILOT_SYMBOLS) * pilot_scope().windows_per_stock == 174


@pytest.fixture
def bars():
    index = pd.MultiIndex.from_product([DAYS, sorted(PILOT_SYMBOLS)], names=["date", "symbol"])
    return pd.DataFrame(
        dict(open=100.0, high=106.0, low=96.0, close=100.01, volume=12345), index=index
    )


def line(i, symbol="TCS", *, close="100.0100", volume="12345", tag=SECRET):
    isin = _EQUITY_KEYS[symbol].split("|")[1]
    return f"{DAYS[i].date()},{symbol},{isin},100,106,96,{close},{volume},{tag}"


def complete():
    return [FIELDS, *(line(i, s) for s in PILOT_SYMBOLS for i in reversed(range(122)))]


def test_daily_join_is_by_identity_and_date_and_does_not_change_input(bars):
    before = bars.copy(deep=True)
    assert ",".join(HEADER) == FIELDS
    assert reconcile(bars, complete()) == tuple(
        Comparison(s, 0, 0, 0, 0, 122, 58) for s in PILOT_SYMBOLS
    )
    pd.testing.assert_frame_equal(before, bars)


def test_price_share_and_missing_counts_partition_calendar(bars):
    rows = [
        FIELDS,
        line(9, close="100.01000001"),
        line(4, volume="12346"),
        line(7, close="99", volume="12344"),
        line(1),
    ]
    tcs, bank, energy = reconcile(bars, rows)
    assert tcs == Comparison("TCS", 118, 1, 1, 1, 1, 0)
    for check in (bank, energy):
        assert check.missing == 122 and check.agree == check.windows == 0


@pytest.mark.parametrize(
    ("i", "replacement", "windows"),
    [
        (0, None, 57),
        (59, None, 0),
        # Signals 59..63 precede row 64. Signal 59 also needs its close as t+5.
        (64, None, 4),
        (64, line(64, volume="12346"), 5),
        (64, line(64, close="100.02"), 4),
        (121, None, 57),
        (121, line(121, volume="12346"), 58),
        (121, line(121, close="100"), 57),
    ],
)
def test_preserve_exchange_clock_and_check_only_close_at_endpoint(bars, i, replacement, windows):
    rows = [line(n) for n in range(122)]
    rows[i] = replacement
    assert reconcile(bars, [FIELDS, *filter(None, rows)])[0].windows == windows


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [FIELDS],
        [FIELDS + ",extra", line(0)],
        [FIELDS, line(0) + ",extra"],
        [FIELDS, line(0), line(0)],
        [FIELDS, line(0).replace("TCS", "INFY")],
        [FIELDS, line(0).replace("INE467B01029", "INE090A01021")],
        [FIELDS, line(0).replace("2023-01-02", "2023-01-26")],
        [FIELDS, line(0).replace("2023-01-02", "2023-07-03")],
        [FIELDS, line(0).replace("2023-01-02", "2024-01-02")],
        [FIELDS, line(0, tag="")],
        [FIELDS, line(0, tag="U.p-StoX.v3")],
        [FIELDS, line(0), line(1, tag="second-source")],
        [FIELDS, line(0, volume="0")],
        [FIELDS, line(0, volume="12345.0")],
        [FIELDS, line(0, volume="-1")],
        [FIELDS, line(0, close="1e2")],
        [FIELDS, line(0, close="inf")],
        [FIELDS, line(0, close="NaN")],
        [FIELDS, line(0, close="107")],
        [FIELDS, line(0).replace(",96,", ",0,")],
    ],
)
def test_reject_bad_references_without_echoing_values(bars, rows):
    with pytest.raises(ValueError) as exc:
        reconcile(bars, rows)
    assert SECRET not in str(exc.value)


def test_archive_coverage_and_share_units_are_checked_before_comparison(bars):
    with pytest.raises(PanelError, match="missing"):
        reconcile(bars.iloc[1:], complete())
    bars.iloc[0, 4] = 0
    with pytest.raises(ValueError, match="volume"):
        reconcile(bars, complete())


@pytest.fixture
def cli(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(CLI.parent))
    monkeypatch.setattr(development, "fetch_daily_candles", Mock(side_effect=AssertionError))
    env = runpy.run_path(str(CLI))["main"].__globals__
    env.update(PRIVATE=tmp_path, check_paths=Mock(return_value=0))
    yield env
    development.fetch_daily_candles.assert_not_called()


def test_default_ci_and_request_modes_cannot_open_archive(cli, capsys):
    cli["replay"] = Mock(side_effect=AssertionError)
    main = cli["main"]
    assert main([]) == 0
    message = capsys.readouterr().out
    assert "174 across pilot" in message and "HOLD" in message and "57, 58, 57" in message
    assert main(["--symbols", NAMES]) == 0
    assert main(["--symbols", NAMES.replace("MARUTI", SECRET)]) == 1
    assert main(["--symbols", NAMES.replace("MARUTI", "OTHER")]) == 1
    assert main(["--symbols", "TCS,TCS"]) == 1
    assert main(["--reference"]) == 2 and main(["--private", "--live"]) == 2
    message = capsys.readouterr().out
    assert "Missing MARUTI" in message and "OTHER" not in message and SECRET not in message
    cli["check_paths"].assert_not_called()
    cli["replay"].assert_not_called()


def test_stop_on_git_or_archive_failure(cli, capsys):
    cli["check_paths"].return_value = 1
    cli["replay"] = Mock(side_effect=RuntimeError(SECRET))
    assert cli["main"](["--private"]) == 1
    cli["replay"].assert_not_called()
    cli["check_paths"].return_value = 0
    assert cli["main"](["--private"]) == 1
    assert SECRET not in capsys.readouterr().out


def test_offline_archive_and_independent_reference_stay_read_only(cli, bars, tmp_path, capsys):
    root = tmp_path / "h1-2023"
    root.mkdir()
    save_snapshot(
        root,
        bars,
        bars.xs("TCS", level="symbol").drop(columns="volume"),
        spec=development.SPEC,
        sessions=DAYS,
        symbols=PILOT_SYMBOLS,
        observed_at=datetime(2026, 12, 28, tzinfo=UTC),
    )
    ref = tmp_path / "h1-reference.csv"
    main = cli["main"]
    args = ["--private", "--reference"]
    assert main(args) == 1
    for invalid in (SECRET, "x" * (256 * 1024 + 1)):
        ref.write_text(invalid, encoding="utf-8")
        assert main(args) == 1
    assert main(["--private"]) == 0
    assert "No external reference requested" in capsys.readouterr().out
    ref.write_text("\n".join(complete()), encoding="utf-8-sig")

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    assert main(args) == 0
    assert snapshot() == before
    output = capsys.readouterr().out
    assert "366" in output and output.count("Windows 58") == 3 and "HOLD" in output
    assert all(private not in output for private in (SECRET, "12345", "100.01"))
