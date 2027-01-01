"""Exercise the complete synthetic dashboard grid without any private run folders."""

import json
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from horizon_five import quality, quality_view
from horizon_five.data.calendar import fifth_session
from horizon_five.quality import CASES, DAYS, inspect, load_release
from horizon_five.quality_view import audit_record
from horizon_five.replay import STOCKS, read_release

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DAY = date(2023, 6, 14)
FILES = ("quality-panel.json", "forecast-replay.json", "research-development.json")


@pytest.mark.parametrize("stock", STOCKS)
@pytest.mark.parametrize(
    "case,status,rule,rows,missing,duplicates,invalid,zero,last",
    [
        (CASES[0], "Passed", "valid", 328, 0, 0, 0, 0, "Present"),
        (CASES[1], "Rejected", "missing", 327, 1, 0, 0, 0, "Missing"),
        (CASES[2], "Rejected", "missing", 326, 2, 0, 0, 0, "Missing"),
        (CASES[3], "Rejected", "duplicate", 328, 1, 1, 0, 0, "Missing"),
        (CASES[4], "Rejected", "range", 328, 0, 0, 1, 0, "Invalid"),
        (CASES[5], "Review", "valid", 328, 0, 0, 0, 1, "Zero vol."),
    ],
)
def test_all_scorable_dates(
    stock, case, status, rule, rows, missing, duplicates, invalid, zero, last
):
    source = load_release(DOCS)
    initial = source.bars.copy(deep=True)
    benchmark = source.benchmark.copy(deep=True)
    signals = [s for s in source.signals[stock] if not s.excluded]
    assert Counter(s.fold for s in signals) == {1: 10, 2: 10, 3: 10, 4: 10}
    for s in signals:
        result = inspect(source, stock, s.day, case)
        assert (result.status, result.rule) == (status, rule)
        assert (result.rows, result.distinct) == (rows, 328 - missing)
        assert (result.missing, result.duplicates) == (missing, duplicates)
        assert (result.invalid_ranges, result.zero_volume) == (invalid, zero)
        assert result.signal == s and result.timeline[0] == (s.day, "Present")
        assert result.timeline[-1] == (fifth_session(s.day), last)
        assert len(result.timeline) == 6
        assert result.timeline[-2][1] == ("Duplicate" if duplicates else "Present")
    pd.testing.assert_frame_equal(initial, source.bars)
    pd.testing.assert_series_equal(benchmark, source.benchmark)


def test_fixed_horizon_and_misleading_observed_row():
    source = load_release(DOCS)
    original = source.bars.xs("ALPHA", level="symbol").close
    start = pd.Timestamp(DAY)
    end = pd.Timestamp("2023-06-21")
    assert original[end] > original[start]
    damaged = original.drop(index=end)
    observed = damaged.loc[start:].iloc[5]
    assert observed < original[start]
    result = inspect(source, "ALPHA", DAY, CASES[1])
    assert result.timeline[-1] == (end.date(), "Missing")
    # The fifth scheduled close can also cross a weekday holiday.
    holiday = inspect(source, "BETA", date(2023, 8, 10), CASES[0])
    assert holiday.signal.endpoint == date(2023, 8, 18)
    assert date(2023, 8, 15) not in dict(holiday.timeline)


def test_reject_excluded_days_and_unknown_controls():
    source = load_release(DOCS)
    for symbol in STOCKS:
        for s in source.signals[symbol]:
            if s.excluded:
                with pytest.raises(ValueError, match="scoring window"):
                    inspect(source, symbol, s.day, CASES[0])
    with pytest.raises(ValueError, match="Unknown"):
        inspect(source, "TCS", DAY, CASES[0])
    with pytest.raises(ValueError, match="Unknown"):
        inspect(source, "ALPHA", DAY, "../runs")


@pytest.mark.parametrize("broken", FILES)
def test_dependencies_fail_closed_and_accept_crlf(tmp_path, broken):
    for name in FILES:
        raw = (DOCS / name).read_bytes().replace(b"\r\n", b"\n")
        (tmp_path / name).write_bytes(raw.replace(b"\n", b"\r\n"))
    assert len(load_release(tmp_path).benchmark) == len(DAYS) == 164
    (tmp_path / broken).write_bytes(b"{}")
    with pytest.raises(ValueError):
        load_release(tmp_path)
    (tmp_path / broken).unlink()
    with pytest.raises(ValueError):
        load_release(tmp_path)


@pytest.mark.parametrize("defect", ["scope", "zero", "gap", "price", "calendar"])
def test_data_rules_still_hold_after_digest_check(monkeypatch, defect):
    sample = json.loads((DOCS / FILES[0]).read_bytes())
    if defect == "scope":
        sample["scope"] = "other"
    elif defect == "zero":
        sample["equities"][0][-1] = 0
    elif defect == "gap":
        sample["benchmark"].pop()
    elif defect == "price":
        sample["benchmark"][0][1] = -1
    elif defect == "calendar":
        sample["benchmark"][3][0] = sample["benchmark"][2][0]
    monkeypatch.setattr(quality, "_reviewed", lambda *_: sample)
    with pytest.raises(ValueError, match="calendar|volume|benchmark"):
        load_release(DOCS)


def test_detect_replay_or_scoring_drift(monkeypatch):
    records = read_release(DOCS)
    monkeypatch.setattr(quality, "read_release", lambda _: records)
    records["close"]["BETA"][0] += 0.1
    with pytest.raises(ValueError, match="closes"):
        load_release(DOCS)
    records = read_release(DOCS)
    records["forecasts"].pop()
    with pytest.raises(ValueError, match="schedule"):
        load_release(DOCS)
    records = read_release(DOCS)
    counts = quality.read_development(DOCS)
    counts["panels"]["ALPHA"]["2"]["scored"] += 1
    monkeypatch.setattr(quality, "read_development", lambda _: counts)
    with pytest.raises(ValueError, match="coverage"):
        load_release(DOCS)


def test_only_public_diagnostics_in_report():
    source = load_release(DOCS)
    result = inspect(source, "ALPHA", DAY, CASES[3])
    doc = json.loads(json.dumps(audit_record(source, result), allow_nan=False))
    assert doc["scope"] == "synthetic_development_diagnostic"
    assert doc["decision"] == "2023-06-15T08:30:00+05:30"
    assert doc["endpoint"] == "2023-06-21"
    assert doc["sessions_checked"][-1] == ["2023-06-21", "Missing"]
    assert doc["test"]["duplicates"] == doc["test"]["missing"] == 1
    assert doc["test"]["rows"] == 328 and doc["test"]["distinct"] == 327
    assert doc["model_version"] == source.models[0]["version"]
    assert doc["training_cutoff"] < doc["signal"]
    assert not (
        {"probability", "prices", "close", "target", "forecast", "outcome"}
        & (doc.keys() | doc["test"].keys())
    )


def start():
    a = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    a.segmented_control(key="workspace").set_value("Data quality").run()
    return a


def page(app):
    assert not app.exception
    return "".join(item.value for item in app.html)


def test_user_controls_and_independent_sessions():
    a, b = start(), start()
    assert "Original panel" in page(a) and "21 Jun 2023" in page(a)
    assert "On hold" in page(a) and "120 forecasts" in page(a)
    assert len(a.selectbox(key="quality_date").options) == 40
    for case in CASES:
        a.selectbox(key="quality_case").select(case).run()
        assert quality_view.NOTES[case] in page(a)
        assert json.loads(a.code[0].value)["test"]["case"] == case
        assert "80 scored" in page(a) and "40 excluded" in page(a)
    a.selectbox(key="quality_case").select(CASES[3]).run()
    a.segmented_control(key="quality_stock").set_value("BETA").run()
    a.selectbox(key="quality_date").select("2023-08-23").run()
    assert "BETA · Fold 4" in page(a) and "Rejected" in page(a)
    assert "30 Aug 2023" in page(a)
    b.run()
    assert "Original panel" in page(b) and "ALPHA · Fold 1" in page(b)
    a.selectbox(key="quality_case").select(CASES[0]).run()
    assert "Passed" in page(a) and "Rejected" not in page(a)
    a.segmented_control(key="workspace").set_value("Prediction replay").run()
    assert "79.6%" in page(a) and not a.toggle[0].value


def test_invalid_release_removes_prior_audit_and_download(monkeypatch):
    a = start()
    assert a.get("download_button")

    def fail(_):
        raise OSError("sensitive path")

    monkeypatch.setattr(quality_view, "load_release", fail)
    a.run()
    assert a.error and "sensitive" not in a.error[0].value
    assert "Passed" not in page(a) and not a.code and not a.get("download_button")
    a.segmented_control(key="workspace").set_value("Research").run()
    assert "+0.232141" in page(a) and not a.error
