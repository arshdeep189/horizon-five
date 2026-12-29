"""Only development data may be generated in these checks."""

from dataclasses import replace
from math import exp, fsum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from horizon_five import final_study as study
from horizon_five import locked
from horizon_five.baselines import MODELS
from horizon_five.data.market import generate_market
from horizon_five.evidence import CLOCK, UNIVERSE, read_lock
from horizon_five.final_study import EVALUATE, FIT, SCORABLE
from horizon_five.model_card import render_card
from horizon_five.pilot import SYMBOLS

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def panel():
    return study.align(generate_market(244, seed=42, universe=UNIVERSE), 42)


@pytest.fixture(scope="module")
def rehearsal():
    events = []

    def guarded(n, *, seed, **kwargs):
        assert seed == 42 and n == 244
        events.append("generate")
        return generate_market(n, seed=seed, **kwargs)

    original = study._outcomes
    fit = study.fit_baselines
    publish = locked._write

    def outcomes(data, keys, stop):
        events.append(f"labels-{stop}")
        return original(data, keys, stop)

    def train(block):
        events.append("fit")
        assert block.y.index.get_level_values("date").max() == FIT[-6]
        return fit(block)

    def write(path, data):
        events.append(path.name)
        return publish(path, data)

    with (
        patch.object(locked, "generate_market", guarded),
        patch.object(study, "_outcomes", outcomes),
        patch.object(study, "fit_baselines", train),
        patch.object(locked, "_write", write),
    ):
        result = locked.rehearse(ROOT)
    assert events[:10] == [
        "attempt.json",
        "generate",
        "labels-119",
        "training.json",
        "fit",
        "model.json",
        "forecasts.json",
        "labels-244",
        "outcomes.json",
        "summary.json",
    ]
    assert events.count("fit") == events.count("generate") == 1
    return result


@pytest.fixture(scope="module")
def ledger(rehearsal):
    def indexed(table):
        df = pd.DataFrame(table["rows"])
        df["date"] = pd.to_datetime(df.date)
        return df.set_index(["date", "symbol"])

    return indexed(rehearsal.forecasts).join(indexed(rehearsal.outcomes))


def test_clock_and_permissions(rehearsal):
    lock = read_lock(ROOT / "docs")
    assert rehearsal.attempt["seed"] == 42 != lock["reserved_simulation"]["seed"]
    assert not rehearsal.attempt["locked"] and not rehearsal.attempt["p4_trading_use"]
    assert (len(FIT), len(EVALUATE), len(SCORABLE)) == (60, 105, 100)
    assert rehearsal.training["scheduled"] == 120
    assert rehearsal.training["reasons"] == {"USED": 110, "OVERLAP": 10}
    assert rehearsal.model["latest_label_end"] == "2023-06-26"
    assert rehearsal.model["last_signal"] == "2023-06-19"
    assert rehearsal.model["calibration"] == "raw"
    assert rehearsal.model["parameters"] == lock["candidate"]["parameters"]
    assert rehearsal.summary["dispositions"] == {"USED": 200, "OVERLAP": 10}
    assert rehearsal.summary["scores"]["dates"] == 100
    assert (
        "Rehearsal only" in rehearsal.card and "Locked synthetic evaluation" not in rehearsal.card
    )


def test_purge_and_no_labels_in_forecasts(rehearsal, ledger):
    assert not {"target", "forward_return", "mature_at", "status", "reason"}.intersection(
        rehearsal.forecasts["rows"][0]
    )
    assert ledger.index.equals(pd.MultiIndex.from_product([EVALUATE, SYMBOLS]))
    assert ledger.iloc[-10:][list(MODELS)].notna().all().all()
    assert ledger.iloc[-10:][["target", "forward_return", "mature_at"]].isna().all().all()
    assert ledger.iloc[-10:].reason.eq("OVERLAP").all()
    assert ledger.iloc[-6:].status.eq("OUTSIDE_CALENDAR").all()
    assert ledger.iloc[-11].endpoint == "2023-12-27"
    assert ledger.iloc[-10].endpoint == "2023-12-28"
    assert pd.isna(ledger.iloc[-1].endpoint)
    assert rehearsal.forecasts["rows"][-1]["endpoint"] is None
    assert "2023-11-12" in set(r["date"] for r in rehearsal.forecasts["rows"])


def test_independent_training_and_raw_forecast(panel, rehearsal, ledger):
    model = rehearsal.model
    closes = panel.bars.close.unstack().to_numpy()
    labels = closes[64:119] > closes[59:114]
    assert model["frequency"] == pytest.approx((labels.sum() + 1) / (labels.size + 2))
    sign = closes[59:114] > closes[54:109]
    for value in (False, True):
        group = labels[sign == value]
        assert model["momentum"][str(value)] == pytest.approx((group.sum() + 1) / (group.size + 2))
    for day in (EVALUATE[0], EVALUATE[-1]):
        x = panel.history(day).features().values
        for key, row in x.iterrows():
            logit = model["intercept"] + fsum(
                (a - b) / c * w
                for a, b, c, w in zip(
                    row, model["mean"], model["scale"], model["coefficients"], strict=True
                )
            )
            assert ledger.at[key, "logistic"] == pytest.approx(1 / (1 + exp(-logit)), abs=1e-12)
    expected = (closes[144:244] > closes[139:239]).ravel()
    np.testing.assert_array_equal(ledger.target.dropna(), expected)


def test_future_bars_cannot_change_a_signal(panel):
    t = EVALUATE[44]
    modified = replace(panel, bars=panel.bars.copy(), market=panel.market.copy())
    modified.bars.loc[modified.bars.index.get_level_values("date") > t, "close"] *= 10
    modified.market.loc[modified.market.index > t] *= 10
    before = panel.history(t)
    after = modified.history(t)
    assert before.bars.index.get_level_values("date").max() == t
    assert len(before.benchmark) == 60
    pd.testing.assert_frame_equal(before.features().values, after.features().values)


def test_metrics_match_sklearn_and_preserve_both_signs(rehearsal, ledger):
    y = ledger.dropna(subset=["target"])
    summary = rehearsal.summary
    for name in MODELS:
        actual = summary["scores"]["models"][name]
        assert actual["log_loss"] == pytest.approx(log_loss(y.target, y[name]))
        assert actual["brier"] == pytest.approx(brier_score_loss(y.target, y[name]))
        assert actual["roc_auc"] == pytest.approx(roc_auc_score(y.target, y[name]))
    for ref, pair in summary["comparisons"].items():
        diff = log_loss(y.target, y.logistic) - log_loss(y.target, y[ref])
        assert pair["log_loss"] == pytest.approx(diff)
        assert all(x["dates"] == 20 for x in pair["offsets"])
        assert set(pair["intervals"]) == {"10", "20", "40"}
        assert pair["decision"] == study.verdict(pair["intervals"]["20"])
    for groups in summary["slices"].values():
        assert sum(g["n"] for g in groups.values()) == 200


@pytest.mark.parametrize(
    "bounds,status",
    [
        (None, "WITHHELD"),
        ([-1, -0.01], "LOWER_LOSS"),
        ([0, 0.01], "INCONCLUSIVE"),
        ([-0.1, 0], "INCONCLUSIVE"),
        ([0.01, 0.1], "HIGHER_LOSS"),
    ],
)
def test_verdict_includes_boundaries(bounds, status):
    assert study.verdict(bounds) == status


def test_missing_date_suppresses_intervals_without_compressing_offsets(ledger, panel):
    sample = ledger.copy()
    sample.loc[SCORABLE[12], "target"] = np.nan
    sample.loc[SCORABLE[12], "reason"] = "MISSING_ENDPOINT"
    stats = study._summarize(sample, panel.market, 42)
    assert stats["missing_dates"] == [SCORABLE[12].date().isoformat()]
    for row in stats["comparisons"].values():
        assert row["decision"] == "WITHHELD"
        assert not any(row["intervals"].values())
        assert [v["dates"] for v in row["offsets"]] == [20, 20, 19, 20, 20]
    sample.loc[SCORABLE[12], "reason"] = "USED"
    with pytest.raises(ValueError, match="mask"):
        study._summarize(sample, panel.market, 42)


def test_no_outcomes_stays_unavailable(ledger, panel, rehearsal):
    sample = ledger.assign(reason="PENDING", target=np.nan)
    stats = study._summarize(sample, panel.market, 42)
    assert len(stats["missing_dates"]) == 100
    assert stats["comparisons"]["frequency"]["log_loss"] is None
    assert stats["scores"]["scored"] == 0
    assert "Withheld" in render_card(rehearsal.attempt, rehearsal.training, stats)


def test_invalid_panel_and_extra_dates(rehearsal):
    with pytest.raises(ValueError, match="panel"):
        study.align(generate_market(244, seed=42, universe=UNIVERSE), 40)
    daily = {CLOCK[244].date().isoformat(): {"log_loss": 0.0}}
    with pytest.raises(ValueError, match="boundary"):
        study._uncertainty(
            {"paired": {"logistic": {ref: {"daily": daily} for ref in ("momentum", "frequency")}}},
            42,
        )


def test_no_substitute_candidate_or_partial_forecast(panel, monkeypatch):
    x, audit = study._features(panel, FIT[:10])
    monkeypatch.setattr(study, "_features", lambda *args: (x, audit))
    bad = SimpleNamespace(pipeline=None, logistic_status="SINGLE_CLASS")
    monkeypatch.setattr(study, "fit_baselines", lambda _: bad)
    saved = {}
    with pytest.raises(ValueError, match="SINGLE_CLASS"):
        study._train(panel, saved.__setitem__)
    assert set(saved) == {"training"}
    bad.predict = lambda x: pd.DataFrame(0.5, index=x.index[:-1], columns=MODELS)
    with pytest.raises(ValueError, match="Incomplete"):
        study._forecast(panel, bad, saved.__setitem__)
    monkeypatch.setattr(
        study,
        "_features",
        lambda *args: (x.iloc[:0], audit.where(audit.ne("READY"), "LOW_LIQUIDITY")),
    )
    empty = study._forecast(panel, bad, saved.__setitem__)
    assert len(empty) == 20 and empty.logistic.isna().all()
