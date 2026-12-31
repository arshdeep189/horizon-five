"""Test the signed contributions, identity checks and Streamlit replay controls."""

from dataclasses import replace
from datetime import date
from math import fsum, nan
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit
from streamlit.testing.v1 import AppTest

from horizon_five import contribution_view, contributions
from horizon_five.contributions import decompose, read_evidence
from horizon_five.explain import GROUPS
from horizon_five.features import FEATURES
from horizon_five.replay import STOCKS, read_release, schedule

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REPLAY = read_release(DOCS)
DEMO = schedule(REPLAY, "ALPHA")[-6]
MODEL = REPLAY["models"][DEMO.fold - 1]


def test_whole_release_matches_independent_vector_calculation():
    e = read_evidence(DOCS)
    assert set(e) == {"replay", "models", "groups", "inputs"}
    assert e["groups"] == {key: list(names) for key, names in GROUPS.items()}
    assert len(e["models"]) == 4
    seen = set()
    excluded = 0
    for stock in STOCKS:
        for s in schedule(REPLAY, stock):
            seen.add(s.snapshot)
            excluded += s.excluded
            m = e["models"][s.fold - 1]
            assert m["calibration"] is None and m["is_synthetic"]
            assert date.fromisoformat(m["training_cutoff"]) < s.day
            assert all(v > 0 for v in m["scale"])
            result = decompose(e, s, REPLAY["models"][s.fold - 1])
            assert tuple(t.name for t in result.terms) == FEATURES
            z = (np.array(e["inputs"][s.snapshot]) - m["mean"]) / m["scale"]
            weights = np.array(m["coefficients"])
            score = m["intercept"] + weights @ z
            assert result.score == pytest.approx(score, abs=1e-13)
            assert result.baseline == pytest.approx(expit(m["intercept"]), abs=1e-13)
            assert result.probability == pytest.approx(s.probability, abs=1e-13)
            assert result.probability == pytest.approx(expit(score), abs=1e-13)
            for i, term in enumerate(result.terms):
                zeroed = z.copy()
                zeroed[i] = 0
                expected = expit(m["intercept"] + weights @ zeroed)
                assert result.at_mean(term.name) == pytest.approx(expected, abs=1e-13)
            for label, total in result.groups:
                indexes = [FEATURES.index(name) for name in GROUPS[label]]
                assert total == pytest.approx(weights[indexes] @ z[indexes], abs=1e-13)
            assert fsum(v for _, v in result.groups) + result.intercept == pytest.approx(score)
    assert len(seen) == 120 and set(e["inputs"]) == seen
    assert excluded == 40


def test_one_input_at_a_time_keeps_the_original_forecast_and_ignores_outcomes():
    e = read_evidence(DOCS)
    result = decompose(e, DEMO, MODEL)
    assert result.at_mean("rsi_centered_14") == pytest.approx(0.89539438)
    assert result.at_mean("relative_volume_20") == pytest.approx(0.68155164)
    assert result.probability == pytest.approx(0.79604913)
    other = replace(DEMO, endpoint=date.max, excluded=True)
    assert decompose(e, other, MODEL) == result
    with pytest.raises(KeyError):
        result.at_mean("outcome")


def test_pin_handles_windows_newlines_and_rejects_missing_or_changed_data(tmp_path):
    p = tmp_path / "forecast-explanations.json"
    with pytest.raises(ValueError, match="Missing"):
        read_evidence(tmp_path)
    raw = (DOCS / p.name).read_bytes().replace(b"\r\n", b"\n")
    p.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert read_evidence(tmp_path) == read_evidence(DOCS)
    p.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="Unexpected"):
        read_evidence(tmp_path)


def test_release_binding(monkeypatch):
    monkeypatch.setattr(contributions, "RELEASE", "different")
    with pytest.raises(ValueError, match="Different replay"):
        read_evidence(DOCS)


def test_wrong_model_scaler_or_window():
    e = read_evidence(DOCS)
    with pytest.raises(ValueError, match="Mismatched"):
        decompose(e, DEMO, REPLAY["models"][0])
    with pytest.raises(ValueError, match="Mismatched"):
        decompose(e, replace(DEMO, day=date.fromisoformat(MODEL["valid_signals"][1])), MODEL)
    with pytest.raises(ValueError, match="Mismatched"):
        decompose(e, DEMO, dict(MODEL, training_snapshot_id="other"))
    e["models"][-1]["scale"][0] *= 1.1
    with pytest.raises(ValueError, match="Mismatched"):
        decompose(e, DEMO, MODEL)


def test_wrong_inputs_or_probability():
    e = read_evidence(DOCS)
    with pytest.raises(ValueError, match="invalid signal"):
        decompose(e, replace(DEMO, snapshot="unknown"), MODEL)
    with pytest.raises(ValueError, match="reproduce"):
        decompose(e, replace(DEMO, probability=0.8), MODEL)
    x = e["inputs"][DEMO.snapshot]
    x[0] += 0.01
    with pytest.raises(ValueError, match="reproduce"):
        decompose(e, DEMO, MODEL)
    x[0] = nan
    with pytest.raises(ValueError, match="invalid signal"):
        decompose(e, DEMO, MODEL)
    del x[0]
    with pytest.raises(ValueError, match="zip"):
        decompose(e, DEMO, MODEL)


def test_no_group_can_double_count_a_feature():
    e = read_evidence(DOCS)
    e["groups"]["trend"].append("log_return_1")
    with pytest.raises(ValueError, match="one group"):
        decompose(e, DEMO, MODEL)


def app():
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()


def page(a):
    assert not a.exception
    return "".join(x.value for x in a.html)


def test_explanation_ui_resets_reveal_and_keeps_date_and_stock():
    a = app()
    a.segmented_control(key="stock").set_value("BETA").run()
    a.selectbox(key="signal_date").select("2023-06-12").run()
    a.toggle(key="show_outcome").set_value(True).run()
    a.segmented_control(key="workspace").set_value("Explain forecast").run()
    assert "BETA · 12 Jun 2023" in page(a) and not a.toggle
    assert "Later closes" not in page(a)
    a.button(key="next").click().run()
    assert "BETA · 13 Jun 2023" in page(a)
    a.segmented_control(key="workspace").set_value("Prediction replay").run()
    assert a.selectbox(key="signal_date").value == "2023-06-13"
    assert a.segmented_control(key="stock").value == "BETA"
    assert not a.toggle(key="show_outcome").value


def test_explore_terms_groups_and_unscored_forecast_across_sessions():
    a, b = app(), app()
    for session in (a, b):
        session.segmented_control(key="workspace").set_value("Explain forecast").run()
    assert "79.6%" in page(a) and "89.5%" in page(a)
    assert page(a).count('class="driver ') == 11
    assert len(a.dataframe[0].value) == 11
    assert "63.2%" in page(a) and "+9.93 percentage points" in page(a)
    a.selectbox(key="inspect_feature").select("relative_volume_20").run()
    assert "68.2%" in page(a) and "79.6%" in page(a)
    a.segmented_control(key="breakdown").set_value("Groups").run()
    assert page(a).count('class="driver ') == 5
    assert "68.2%" in page(a) and "79.6%" in page(a) and "Trend" in page(a)
    a.button(key="next").click().run()
    assert "ALPHA · 24 Aug" in page(a)
    assert any("unscored" in c.value for c in a.caption) and not a.toggle
    b.run()
    assert "89.5%" in page(b) and "23 Aug 2023" in page(b)
    assert b.segmented_control(key="breakdown").value == "Features"


def test_missing_evidence_fails_locally_without_leaking_paths(monkeypatch):
    a = app()
    a.segmented_control(key="workspace").set_value("Explain forecast").run()
    assert "79.6%" in page(a)

    def fail(_):
        raise OSError("sensitive path")

    monkeypatch.setattr(contribution_view, "read_evidence", fail)
    a.run()
    assert a.error and "sensitive" not in a.error[0].value
    assert "79.6%" not in page(a) and not a.dataframe
    a.segmented_control(key="workspace").set_value("Prediction replay").run()
    assert not a.error and "79.6%" in page(a)
