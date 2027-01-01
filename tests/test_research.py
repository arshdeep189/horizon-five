"""Reconcile public study summaries independently of the stored development scores."""

import runpy
from collections import Counter
from itertools import product
from math import log
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from horizon_five import research, research_view
from horizon_five.replay import STOCKS, read_release
from horizon_five.research import STOCK_FILTERS, bands, read_development, read_locked

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CHECK = ROOT / "examples" / "check_research.py"


def training_rates(data, model):
    """Rebuild smoothed benchmark rates using closes and the last mature fit signal."""
    sessions = data["sessions"]
    start = sessions.index(model["training_start"])
    stop = sessions.index(model["last_fit_signal"]) + 1
    assert sessions[stop + 4] == model["training_cutoff"] < model["valid_signals"][0]
    observations = [
        (prices[i] > prices[i - 5], int(prices[i + 5] > prices[i]))
        for prices in data["close"].values()
        for i in range(start, stop)
    ]
    assert len(observations) == model["fit_rows"]
    rates = {}
    for sign in (None, False, True):
        y = [target for up, target in observations if sign is None or up == sign]
        rates[sign] = (sum(y) + 1) / (len(y) + 2)
    return rates


@pytest.mark.parametrize("stock,fold", list(product(STOCK_FILTERS, range(5))))
def test_recompute_every_filtered_panel_from_replay_closes(stock, fold):
    data = read_release(DOCS)
    panel = read_development(DOCS)["panels"][stock][str(fold)]
    rates = [training_rates(data, m) for m in data["models"]]
    rows = []
    issued = 0
    for stamp, symbol, window, p, _ in data["forecasts"]:
        if stock not in ("Both", symbol) or fold not in (0, window):
            continue
        issued += 1
        i = data["sessions"].index(stamp)
        stop = data["models"][window - 1]["valid_signals"][1]
        if i + 5 >= len(data["sessions"]) or data["sessions"][i + 5] >= stop:
            continue
        prices = data["close"][symbol]
        ref = rates[window - 1]
        rows.append(
            {
                "date": stamp,
                "target": int(prices[i + 5] > prices[i]),
                "logistic": p,
                "frequency": ref[None],
                "momentum": ref[prices[i] > prices[i - 5]],
            }
        )
    assert panel["forecasts"] == issued
    assert panel["scored"] == len(rows)
    assert panel["positives"] == sum(r["target"] for r in rows)
    counts = Counter(r["date"] for r in rows)
    assert len(counts) == panel["dates"] == (10 if fold else 40)
    assert set(counts.values()) == {len(STOCKS) if stock == "Both" else 1}
    # Every date has the same count. A raw row mean is an independent cross-check here.
    losses = {}
    for name, metrics in panel["metrics"].items():
        losses[name] = fmean(-log(r[name] if r["target"] else 1 - r[name]) for r in rows)
        assert metrics["log_loss"] == pytest.approx(losses[name], abs=5.1e-7)
        brier = fmean((r[name] - r["target"]) ** 2 for r in rows)
        assert metrics["brier"] == pytest.approx(brier, abs=5.1e-7)
        correct = fmean((r[name] >= 0.5) == r["target"] for r in rows)
        assert metrics["accuracy"] == pytest.approx(correct, abs=5.1e-7)
    for name, gap in panel["gaps"].items():
        assert gap == pytest.approx(losses["logistic"] - losses[name], abs=5.1e-7)
    assert panel["confusion"] == [
        [sum(r["target"] == y and (r["logistic"] >= 0.5) == pred for r in rows) for pred in (0, 1)]
        for y in (0, 1)
    ]
    for diagnostic in ("Calibration", "Confidence"):
        buckets = bands(panel, diagnostic)
        for i, b in enumerate(buckets):
            values = []
            for r in rows:
                p = r["logistic"]
                if diagnostic == "Calibration":
                    key = min(4, int(5 * p))
                    estimate, event = p, r["target"]
                else:
                    estimate = max(p, 1 - p)
                    key = int(estimate >= 0.6) + int(estimate >= 0.7)
                    event = (p >= 0.5) == r["target"]
                if key == i:
                    values.append((r["date"], estimate, event))
            assert b.count == len(values)
            assert b.dates == len({d for d, _, _ in values})
            assert b.events == sum(v[2] for v in values)
            if values:
                assert b.estimate == pytest.approx(fmean(v[1] for v in values), abs=5.1e-7)
            else:
                assert b.estimate is b.observed is None


def test_preserve_locked_loss_direction_counts_and_scope():
    frozen = read_locked(DOCS)
    p = frozen["panel"]
    assert frozen["receipt"] == "0c977ac6b305b256d814278d823571e5f4cd2105b6bedf2ecdbafbc9fba18999"
    assert frozen["protocol"] == read_release(DOCS)["protocol"]
    assert set(frozen) == {"receipt", "protocol", "seed", "panel", "intervals"}
    assert (p["forecasts"], p["scored"], p["dates"], p["positives"]) == (210, 200, 100, 100)
    assert p["gaps"] == {"frequency": 0.232141, "momentum": 0.227837}
    assert frozen["intervals"]["frequency"] == [0.130788, 0.328953]
    assert frozen["intervals"]["momentum"] == [0.132253, 0.318811]
    for ref, (low, high) in frozen["intervals"].items():
        assert 0 < low < p["gaps"][ref] < high
        assert p["metrics"]["logistic"]["log_loss"] - p["metrics"][ref]["log_loss"] == (
            pytest.approx(p["gaps"][ref])
        )
    assert p["confusion"] == [[51, 49], [69, 31]]
    bins, groups = bands(p, "Calibration"), bands(p, "Confidence")
    assert sum(x.count for x in bins) == sum(x.count for x in groups) == 200
    assert sum(x.events for x in bins) == 100
    assert sum(x.events for x in groups) == 82
    assert (bins[-1].events, bins[-1].count) == (6, 17)
    assert (groups[-1].events, groups[-1].count) == (38, 101)
    with pytest.raises(ValueError, match="diagnostic"):
        bands(p, "unknown")


@pytest.mark.parametrize(
    "study,reader", [("locked", read_locked), ("development", read_development)]
)
def test_reject_changed_or_missing_evidence_but_accept_crlf(tmp_path, study, reader):
    with pytest.raises(ValueError, match="Missing"):
        reader(tmp_path)
    for name in (f"research-{study}.json", "forecast-replay.json"):
        raw = (DOCS / name).read_bytes().replace(b"\r\n", b"\n")
        (tmp_path / name).write_bytes(raw.replace(b"\n", b"\r\n"))
    assert reader(tmp_path) == reader(DOCS)
    (tmp_path / f"research-{study}.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Changed"):
        reader(tmp_path)


def test_refuse_another_replay(monkeypatch):
    monkeypatch.setattr(research, "RELEASE", "different")
    with pytest.raises(ValueError, match="version mismatch"):
        read_development(DOCS)


def test_readonly_comparison_checks_identity_and_all_displayed_fields():
    # Synthetic stand-in with the same nested keys as the stored offline summary.
    check = runpy.run_path(str(CHECK))["verify_locked"]
    public = read_locked(DOCS)
    p = public["panel"]
    models = {k: dict(v) for k, v in p["metrics"].items()}
    models["logistic"].update(confusion=p["confusion"], reliability=p["reliability"])
    scores = {
        **p,
        "models": models,
        "paired": {"logistic": {ref: {"log_loss": diff} for ref, diff in p["gaps"].items()}},
    }
    result = SimpleNamespace(
        receipt_id=public["receipt"],
        attempt={"seed": public["seed"], "locked": True, "lock_sha256": public["protocol"]},
        summary={
            "scores": scores,
            "slices": {"confidence": p["confidence"]},
            "missing_dates": [],
            "comparisons": {k: {"intervals": {"20": v}} for k, v in public["intervals"].items()},
        },
    )
    check(result, public)
    models["logistic"]["accuracy"] = 0.9
    with pytest.raises(ValueError, match="aggregates differ"):
        check(result, public)
    result.receipt_id = "other"
    with pytest.raises(ValueError, match="incomplete"):
        check(result, public)


def app():
    a = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()
    a.segmented_control(key="workspace").set_value("Research").run()
    return a


def choose(a, key, value):
    a.segmented_control(key=f"research_{key}").set_value(value).run()


def page(a):
    assert not a.exception
    return "".join(block.value for block in a.html)


def test_locked_default_filters_and_empty_bins():
    a = app()
    assert "+0.232141" in page(a) and "6 of 17" in page(a) and "0.130788" in page(a)
    assert len(a.dataframe) == 1
    choose(a, "ref", "Momentum")
    assert "+0.227837" in page(a) and "+0.132253" in page(a)
    choose(a, "chart", "Confidence")
    assert "38 of 101" in page(a) and "80.2%" in page(a)
    choose(a, "study", "Development")
    assert "−0.109257" in page(a) and "95% paired" not in page(a)
    assert len(a.dataframe) == 2
    first = a.dataframe[0].value.iloc[0]
    assert first["Training cutoff"] == "2023-05-15"
    assert first["Scored signals"] == "06-06 – 06-19"
    assert first["Excluded signals"] == "06-20 – 06-26"
    choose(a, "chart", "Calibration")
    choose(a, "fold", "Fold 1")
    assert "Only one outcome class" in page(a)
    assert "0 rows" in page(a) and "—" in page(a)
    choose(a, "stock", "ALPHA")
    choose(a, "fold", "Fold 3")
    assert "+0.077832" in page(a)
    assert "1 row · 1 date" in page(a)
    choose(a, "study", "Locked study")
    assert "+0.227837" in page(a) and "+0.077832" not in page(a)
    assert all(w.key not in {"research_fold", "research_stock"} for w in a.segmented_control)


def test_sessions_and_missing_evidence_are_isolated(monkeypatch):
    a, b = app(), app()
    choose(a, "study", "Development")
    choose(a, "stock", "BETA")
    assert "−0.172114" in page(a) and "+0.232141" in page(b)

    def fail(_):
        raise OSError("private path")

    monkeypatch.setattr(research_view, "read_locked", fail)
    b.run()
    assert b.error and "private path" not in b.error[0].value
    assert "+0.232141" not in page(b) and not b.dataframe
    a.run()
    assert "−0.172114" in page(a) and not a.error
    b.segmented_control(key="workspace").set_value("Prediction replay").run()
    assert "79.6%" in page(b) and not b.error
