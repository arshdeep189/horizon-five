"""Verify the dashboard against the committed, synthetic-only study records."""

from collections import Counter
from itertools import product
from pathlib import Path
from statistics import fmean

import pytest
from streamlit.testing.v1 import AppTest

from horizon_five.dashboard import METRICS, SIGNALS, explore

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
APP = ROOT / "streamlit_app.py"
STUDIES = ("selection", "recalibration")


@pytest.mark.parametrize("study,signal,metric", list(product(STUDIES, SIGNALS, METRICS)))
def test_all_views_pair_the_same_seeds_and_export_exact_scores(study, signal, metric):
    view = explore(DOCS, study, signal, metric)
    first = 161001 if study == "selection" else 162001
    assert [p.seed for p in view.paths] == list(range(first, first + 20))
    assert sum(count for _, count in view.decisions) == 100
    assert view.ties == 0
    rows = view.records()
    assert len(rows) == 20
    assert view.wins == sum(p.policy < p.reference for p in view.paths)
    assert view.mean == pytest.approx(fmean(p.policy - p.reference for p in view.paths), abs=1e-14)
    assert (view.interval is not None) == (signal == "weak" and metric == "Log loss")
    for p, row in zip(view.paths, rows, strict=True):
        assert p.difference == pytest.approx(p.policy - p.reference, abs=1e-14)
        assert row["scope"] == "synthetic development"
        assert row["seed"] == p.seed and row["difference"] == p.difference
        assert row["study"] == study and row["signal"] == signal and row["metric"] == metric
        assert row["receipt"] == view.receipt and row["protocol"] == view.protocol
    rows[0]["seed"] = -1
    assert view.records()[0]["seed"] == first


@pytest.mark.parametrize(
    "study,mean,low,high,wins",
    [
        ("selection", 0.000150, -0.001060, 0.001610, 13),
        ("recalibration", 0.001507, -0.000199, 0.003372, 6),
    ],
)
def test_registered_intervals_match_published_reports(study, mean, low, high, wins):
    view = explore(DOCS, study, "weak", "Log loss")
    assert [round(v, 6) for v in (view.mean, *view.interval)] == [mean, low, high]
    assert view.wins == wins
    report = (DOCS / f"{study}-results.md").read_text(encoding="utf-8")
    assert view.receipt in report and view.protocol in report
    assert f"[{low:+.6f}, {high:+.6f}]" in report


def test_all_fallbacks_and_model_decisions_count():
    counts = Counter()
    for signal in SIGNALS:
        counts.update(dict(explore(DOCS, "recalibration", signal, "Log loss").decisions))
    assert counts == {"Sigmoid fitted": 209, "Raw fallback": 91}
    view = explore(DOCS, "selection", "weak", "Log loss")
    assert view.decisions[0] == ("Relative volume only", 46)
    assert view.names == ("Selected model", "Fixed logistic", "Historical frequency")
    assert sum(p.frequency < p.reference for p in view.paths) == 16


@pytest.mark.parametrize(
    "study,signal,metric",
    [
        ("../private", "weak", "Log loss"),
        ("selection", "real", "Log loss"),
        ("selection", "null", "Returns"),
    ],
)
def test_allowlist_is_checked_before_reading(tmp_path, study, signal, metric):
    with pytest.raises(ValueError, match="Unknown"):
        explore(tmp_path, study, signal, metric)


def test_accept_windows_line_endings_and_reject_changed_evidence(tmp_path):
    args = ("selection", "weak", "Log loss")
    with pytest.raises(ValueError, match="local"):
        explore(tmp_path, *args)
    path = tmp_path / "selection-by-seed.json"
    raw = (DOCS / path.name).read_bytes().replace(b"\r\n", b"\n")
    path.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert explore(tmp_path, *args) == explore(DOCS, *args)
    path.write_bytes(raw.replace(b"161001", b"161000"))
    with pytest.raises(ValueError, match="changed"):
        explore(tmp_path, *args)


def start():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.segmented_control(key="workspace").set_value("Forecast comparison").run()
    assert not app.exception and not app.error
    return app


def html(app):
    return "".join(element.value for element in app.html)


def test_two_visitors_can_change_filters_independently():
    first, second = start(), start()
    assert "Synthetic data" in html(first) and "+0.000150" in html(first)
    first.selectbox(key="study").select("Recalibration").run()
    assert "+0.001507" in html(first) and "Inconclusive" in html(first)
    assert "Raw fallback" in html(first)
    first.segmented_control(key="signal").set_value("strong").run()
    first.segmented_control(key="metric").set_value("Brier score").run()
    assert "Descriptive" in html(first) and "95% interval" not in html(first)
    assert "+0.001535" in html(first) and html(first).count('class="slot"') == 20
    assert not first.exception and len(first.dataframe[0].value) == 20
    second.run()
    assert "+0.000150" in html(second) and "Inconclusive" in html(second)
    assert second.selectbox(key="study").value == "Model selection"
    assert second.segmented_control(key="signal").value == "weak"
    assert second.segmented_control(key="metric").value == "Log loss"
    assert "Raw fallback" not in html(second)


def test_bad_evidence_removes_old_scores_and_does_not_echo_paths(monkeypatch):
    def unavailable(*args):
        raise OSError("sensitive local path")

    app = start()
    monkeypatch.setattr("horizon_five.dashboard.explore", unavailable)
    app.run()
    assert app.error and not app.exception
    assert "sensitive" not in app.error[0].value
    assert not app.dataframe and "+0.000150" not in html(app)
