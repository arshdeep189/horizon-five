"""Time boundaries, provenance and UI isolation for the public synthetic replay."""

from collections import Counter
from copy import deepcopy
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from horizon_five import replay_view
from horizon_five.inference import SCHEDULE
from horizon_five.pilot import DAYS, PLANS, SYMBOLS, development_pilot, receipt
from horizon_five.replay import Previous, project, read_release, schedule
from horizon_five.replay_view import price_chart
from horizon_five.targets import build_targets

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
START = date(2023, 6, 6)
LATEST = date(2023, 8, 23)


@pytest.fixture(scope="module")
def data():
    return read_release(DOCS)


def test_all_forecasts_against_original_session_clock_and_target_builder(data):
    assert data["scope"] == "synthetic_development" and data["seed"] == 42
    assert [m["fit_rows"] for m in data["models"]] == [50, 80, 110, 140]
    assert len({m["version"] for m in data["models"]}) == 4
    assert len(data["forecasts"]) == len({f[4] for f in data["forecasts"]}) == 120
    pilot = development_pilot()
    keys = pd.MultiIndex.from_product(
        [pd.to_datetime([d for _, d in SCHEDULE]), SYMBOLS], names=["date", "symbol"]
    )
    labels = build_targets(
        pilot.bars,
        forecasts=keys,
        available_at=pd.Series(
            [receipt(t.date()) for t, _ in pilot.bars.index], index=pilot.bars.index
        ),
        books=pilot.books,
        as_of=receipt(DAYS[-1].date()),
    )
    tally = Counter()
    for symbol in SYMBOLS:
        signals = schedule(data, symbol)
        assert [(s.fold, s.day) for s in signals] == list(SCHEDULE)
        for i, s in enumerate(signals):
            frame = project(data, symbol, s.day, reveal=True)
            key = pd.Timestamp(s.day), symbol
            label = labels.loc[key]
            plan = PLANS[s.fold - 1]
            assert s.endpoint == label.label_end.date()
            assert 0 < s.probability < 1
            assert frame.prices[-1].close == pytest.approx(pilot.bars.loc[key, "close"])
            assert frame.model["fold_id"] == s.fold
            assert date.fromisoformat(frame.model["training_cutoff"]) < plan.calibration
            assert plan.evaluation <= s.day < plan.stop
            assert len(frame.prior) == i
            if s.endpoint >= plan.stop:
                assert s.excluded and frame.revealed == () and frame.change is None
                tally["excluded"] += 1
            else:
                assert not s.excluded and len(frame.revealed) == 5
                assert frame.revealed[-1].day == s.endpoint
                assert frame.change == pytest.approx(label.forward_return)
                assert int(frame.change > 0) == label.target
                tally["scored"] += 1
    assert tally == {"scored": 80, "excluded": 40}


@pytest.mark.parametrize("symbol", SYMBOLS)
@pytest.mark.parametrize("window", (20, 40, 60))
def test_chart_and_history_do_not_see_future(data, symbol, window):
    hidden = project(data, symbol, LATEST, window=window)
    changed = deepcopy(data)
    # Remove every later price and probability. The as-of view must still be identical.
    cut = changed["sessions"].index(LATEST.isoformat()) + 1
    for prices in changed["close"].values():
        del prices[cut:]
    changed["forecasts"] = [p for p in changed["forecasts"] if p[0] <= LATEST.isoformat()]
    assert hidden == project(changed, symbol, LATEST, window=window)
    assert len(hidden.prices) == window and hidden.prices[-1].day == LATEST
    assert hidden.change is None and hidden.revealed == ()
    assert len(hidden.prior) == 54
    assert all(p.signal.day < LATEST for p in hidden.prior)
    assert all(p.signal.endpoint <= LATEST for p in hidden.prior if p.change is not None)
    assert sum(p.status == "Pending" for p in hidden.prior) == 4
    assert sum(p.status == "Excluded" for p in hidden.prior) == 15
    shown = project(data, symbol, LATEST, window=window, reveal=True)
    assert hidden.signal == shown.signal and hidden.prior == shown.prior
    assert hidden.prices == shown.prices and hidden.model == shown.model
    fig = price_chart(hidden)
    assert len(fig.data) == 1 and len(fig.data[0].x) == window
    assert fig.data[0].customdata[-1] == "23 Aug 2023"
    reveal_fig = price_chart(shown)
    assert tuple(reveal_fig.data[0].y) == tuple(fig.data[0].y)
    assert len(reveal_fig.data[1].y) == 6 and reveal_fig.data[1].y[0] == hidden.prices[-1].close


def test_known_first_signal_and_holiday(data):
    first = project(data, "ALPHA", START)
    assert first.signal.probability == pytest.approx(0.8349612089872666)
    assert first.signal.up and not first.prior
    assert first.cutoff.isoformat() == "2023-06-07T08:30:00+05:30"
    assert first.model["last_fit_signal"] == "2023-05-08"
    assert first.model["training_cutoff"] == "2023-05-15"
    assert first.signal.endpoint == date(2023, 6, 13)
    after = project(data, "BETA", date(2023, 6, 28), reveal=True)
    assert after.cutoff.date() == date(2023, 6, 30)
    assert after.signal.endpoint == date(2023, 7, 6)
    assert date(2023, 6, 29) not in {p.day for p in after.revealed}


def test_ties_and_threshold_are_distinct(data):
    copy = deepcopy(data)
    copy["forecasts"][0][3] = 0.5
    prices = copy["close"]["ALPHA"]
    i = copy["sessions"].index(START.isoformat())
    prices[i + 5] = prices[i]
    frame = project(copy, "ALPHA", START, reveal=True)
    assert frame.change == 0 and frame.signal.up
    assert Previous(frame.signal, frame.change).status == "Miss"


def test_boundary_keeps_prediction_even_when_later_close_exists(data):
    forecast = project(data, "ALPHA", date(2023, 6, 20), reveal=True)
    assert forecast.signal.endpoint == PLANS[0].stop
    assert forecast.signal.excluded and forecast.change is None
    assert forecast.signal.probability > 0
    later = project(data, "ALPHA", PLANS[0].stop)
    assert later.prior[4].status == "Excluded" and later.prior[4].change is None
    assert later.prior[5].change is not None


@pytest.mark.parametrize("kwargs", [{"window": 0}, {"window": 20.0}, {"reveal": "False"}])
def test_reject_unsupported_controls(data, kwargs):
    with pytest.raises(ValueError):
        project(data, "ALPHA", START, **kwargs)


def test_reject_real_names_and_unavailable_dates(data):
    with pytest.raises(ValueError):
        project(data, "TCS", START)
    with pytest.raises(ValueError):
        project(data, "ALPHA", date(2024, 1, 1))


def test_release_integrity_and_windows_endings(data, tmp_path):
    path = tmp_path / "forecast-replay.json"
    with pytest.raises(ValueError, match="Missing"):
        read_release(tmp_path)
    original = (DOCS / path.name).read_bytes().replace(b"\r\n", b"\n")
    path.write_bytes(original.replace(b"\n", b"\r\n"))
    assert read_release(tmp_path) == data
    path.write_bytes(original.replace(b"ALPHA", b"OMEGA"))
    with pytest.raises(ValueError, match="Unexpected"):
        read_release(tmp_path)


def start():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    assert not app.exception and not app.error
    return app


def page(app):
    assert not app.exception
    return "".join(e.value for e in app.html)


def test_reveal_and_session_isolation():
    a, b = start(), start()
    assert "79.6%" in page(a) and "Synthetic data" in page(a)
    before = a.dataframe[0].value.copy()
    assert len(before) == 54 and "+2.11%" not in page(a)
    a.toggle(key="show_outcome").set_value(True).run()
    assert "+2.11%" in page(a) and "Later closes" in page(a)
    pd.testing.assert_frame_equal(before, a.dataframe[0].value)
    a.segmented_control(key="window").set_value(20).run()
    assert "+2.11%" in page(a) and "79.6%" in page(a)
    a.segmented_control(key="stock").set_value("BETA").run()
    assert "54.8%" in page(a) and not a.toggle[0].value
    b.run()
    assert "79.6%" in page(b) and b.segmented_control(key="window").value == 60
    assert not b.toggle[0].value and "Later closes" not in page(b)


def test_step_reveals_no_future_values_or_excluded_labels():
    app = start()
    app.toggle[0].set_value(True).run()
    app.button(key="next").click().run()
    assert app.toggle[0].disabled and not app.toggle[0].value
    assert "Outside this fold" in page(app) and "+2.11%" not in page(app)
    app.button(key="previous").click().run()
    assert not app.toggle[0].value and not app.toggle[0].disabled
    app.selectbox(key="signal_date").select("2023-06-06").run()
    assert app.button(key="previous").disabled and not app.dataframe
    assert "83.5%" in page(app)
    app.selectbox(key="signal_date").select("2023-08-30").run()
    assert app.button(key="next").disabled and app.toggle[0].disabled
    assert app.dataframe[0].value["Return"].isna().sum() == 19


def test_missing_replay_is_local_to_its_workspace(monkeypatch):
    app = start()

    def missing(_):
        raise OSError("sensitive path")

    monkeypatch.setattr(replay_view, "read_release", missing)
    app.run()
    assert app.error and not app.exception and not app.dataframe
    assert "sensitive" not in app.error[0].value and "79.6%" not in page(app)
    app.segmented_control(key="workspace").set_value("Forecast comparison").run()
    assert "+0.000150" in page(app) and not app.error
