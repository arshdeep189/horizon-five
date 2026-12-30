"""Phase 16E.1 tests. All generated markets are engineering fixtures."""

import json
import runpy
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horizon_five.data.controls import reference_probability
from horizon_five.data.market import generate_market
from horizon_five.expansion import protocol, scenarios
from horizon_five.expansion.clock import SYMBOLS, UNIVERSE, Clock, grid
from horizon_five.expansion.matrix import build_matrix
from horizon_five.expansion.panel import prepare_panel
from horizon_five.expansion.protocol import CLOCK, COUNT, SCENARIOS, verify_protocol
from horizon_five.expansion.scenarios import count_feature, engineering_markets
from horizon_five.features import FEATURES

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "paired-protocol.json"
A, B = SYMBOLS[:2]


@pytest.fixture(scope="module")
def paths():
    return engineering_markets()


def test_registered_plan_and_denominators():
    assert verify_protocol(PLAN) == protocol.PROTOCOL_ID
    spec = json.loads(PLAN.read_text(encoding="utf-8"))
    assert spec["seeds"] == list(range(160001, 160021))
    assert spec["engineering_seed_excluded"] == 42
    assert spec["evidence"]["bootstrap"]["seed"] == 160700
    assert spec["evidence"]["bootstrap"]["draws"] == 5000
    assert spec["models"]["logistic"] == list(FEATURES)
    assert spec["models"]["count_logistic"] == ["high_volume_count_5"]
    assert spec["models"]["required"] == [
        "frequency",
        "momentum",
        "half",
        "logistic",
        "count_logistic",
    ]
    assert spec["folds_half_open"] == [
        {
            "fit": [59, end],
            "calibration": [end, end + 200],
            "evaluation": [end + 200, end + 400],
        }
        for end in range(1300, 2101, 200)
    ]
    assert [(c.name, c.folds, c.fit_source) for c in SCENARIOS] == [
        ("null", 5, "null"),
        ("weak", 5, "weak"),
        ("strong", 5, "strong"),
        ("disappearance", 1, "strong"),
        ("reversal", 1, "strong"),
    ]
    blocks = [
        b for c in SCENARIOS for b in CLOCK.blocks() if b.role == "evaluation" and b.fold <= c.folds
    ]
    assert len(blocks) * len(spec["seeds"]) == 340
    assert sum(len(b.scorable) for b in blocks) * len(SYMBOLS) * 20 == 795600


def test_windows_checkouts_have_same_identity(tmp_path):
    copy = tmp_path / "protocol.json"
    copy.write_bytes(PLAN.read_text(encoding="utf-8").replace("\n", "\r\n").encode())
    assert verify_protocol(copy) == protocol.PROTOCOL_ID


@pytest.mark.parametrize(
    "before, after",
    [
        ("160001", "160020"),
        ("0.0015", "0.0025"),
        ("1501", "1500"),
        ('"C": 1.0', '"C": 0.5'),
        ('"draws": 5000', '"draws": 50'),
    ],
)
def test_plan_edits_fail_closed(tmp_path, before, after):
    source = PLAN.read_text(encoding="utf-8")
    assert before in source
    copy = tmp_path / "protocol.json"
    copy.write_text(source.replace(before, after, 1), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol file"):
        verify_protocol(copy)


def test_runtime_changes_fail_even_if_file_unchanged(monkeypatch):
    monkeypatch.setattr(protocol, "SWITCH", 1502)
    with pytest.raises(ValueError, match="Runtime"):
        verify_protocol(PLAN)


def test_command_cannot_select_a_study_seed(monkeypatch):
    script = ROOT / "examples" / "check_paired.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--seed", "160001"])
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(script), run_name="__main__")
    assert caught.value.code == 2


def test_engineering_generator_calls_only_seed_42(monkeypatch):
    seen = []
    original = scenarios.generate_control_market

    def guard(*args, **kwargs):
        assert kwargs["seed"] == 42
        seen.append(kwargs["effect"])
        return original(*args, **kwargs)

    monkeypatch.setattr(scenarios, "generate_control_market", guard)
    assert list(engineering_markets()) == [c.name for c in SCENARIOS]
    assert seen == [0.0, 0.0015, 0.006]


@pytest.mark.parametrize(
    "case, initial, later",
    [
        ("null", 0.0, 0.0),
        ("weak", 0.0015, 0.0015),
        ("strong", 0.006, 0.006),
        ("disappearance", 0.006, 0.0),
        ("reversal", 0.006, -0.006),
    ],
)
def test_independent_price_level_reconstruction(paths, case, initial, later):
    original = paths["null"]
    path = paths[case]
    pd.testing.assert_series_equal(original.benchmark, path.benchmark, check_exact=True)
    pd.testing.assert_series_equal(original.bars.volume, path.bars.volume, check_exact=True)
    pd.testing.assert_frame_equal(original.bars.iloc[:60], path.bars.iloc[:60], check_exact=True)
    assert path.sectors == UNIVERSE
    assert list(path.bars.columns) == ["open", "high", "low", "close", "volume"]
    for symbol in SYMBOLS:
        raw = original.bars.xs(symbol, level="symbol")
        observed = path.bars.xs(symbol, level="symbol")
        signed = np.where(raw.volume.to_numpy() > 100000, 1.0, -1.0)
        # Recover levels from scratch by sequential addition. No strong-path correction here.
        log_shift = np.zeros(2500)
        for day in range(5, 2500):
            effect = initial if day <= 1500 else later
            log_shift[day] = log_shift[day - 1] + effect * signed[day - 5]
        ratio = observed.iloc[:, :4].to_numpy() / raw.iloc[:, :4].to_numpy()
        np.testing.assert_allclose(
            np.log(ratio), np.repeat(log_shift[:, None], 4, axis=1), rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("case, difference", [("disappearance", -0.006), ("reversal", -0.012)])
def test_change_occurs_on_receiving_open_and_keeps_earlier_features(paths, case, difference):
    strong = prepare_panel(CLOCK, paths["strong"])
    altered = prepare_panel(CLOCK, paths[case])
    pd.testing.assert_frame_equal(strong.bars.loc[:1500], altered.bars.loc[:1500], check_exact=True)
    sign = np.where(strong.bars.loc[1496].volume > 100000, 1, -1)
    jump = np.log(altered.bars.loc[1501].open / strong.bars.loc[1501].open)
    np.testing.assert_allclose(jump, difference * sign, rtol=0, atol=1e-12)
    base = build_matrix(strong).values
    switched = build_matrix(altered).values
    pd.testing.assert_frame_equal(base.loc[:1500], switched.loc[:1500], check_exact=True)
    assert not base.loc[1501].equals(switched.loc[1501])
    pd.testing.assert_frame_equal(count_feature(strong), count_feature(altered), check_exact=True)


def test_five_day_shift_is_determined_by_observed_count(paths):
    strong = prepare_panel(CLOCK, paths["strong"])
    counts = count_feature(strong)
    assert counts.index.equals(grid(59, 2500))
    assert counts.columns.tolist() == [COUNT] and COUNT not in FEATURES
    assert set(counts[COUNT]) == set(range(6))
    base = prepare_panel(CLOCK, paths["null"])

    def forward(p):
        prices = p.bars.close.unstack("symbol")
        return np.log(prices.shift(-5) / prices).iloc[59:-5].to_numpy().ravel()

    predicted_shift = 0.006 * (2 * counts.loc[:2494, COUNT] - 5)
    np.testing.assert_allclose(forward(strong) - forward(base), predicted_shift, rtol=0, atol=1e-12)


def test_count_ties_exits_and_future_isolation():
    c = Clock(75)
    path = generate_market(c.size, seed=42, universe=UNIVERSE)
    path.bars["volume"] = 100000
    path.bars.loc[(c.dates[55], A), "volume"] = 100001
    path.bars.loc[(c.dates[59], B), "volume"] = 100001
    p = prepare_panel(c, path)
    before = count_feature(p)
    assert before.at[(59, A), COUNT] == 1 and before.at[(60, A), COUNT] == 0
    assert before.at[(59, B), COUNT] == 1 and before.at[(63, B), COUNT] == 1
    assert before.at[(64, B), COUNT] == 0
    path.bars.loc[c.dates[61] :, "volume"] = 200000
    after = count_feature(prepare_panel(c, path))
    pd.testing.assert_frame_equal(before.loc[:60], after.loc[:60], check_exact=True)
    assert after.at[(65, A), COUNT] == 5


def test_incomplete_grid_must_stop():
    c = Clock(65)
    path = generate_market(c.size, seed=42, universe=UNIVERSE)
    p = prepare_panel(c, path)
    bad = p.eligibility.copy()
    bad.iloc[0] = pd.NA
    for changed in (
        prepare_panel(c, path, holds={(59, A): "MISSING_EVIDENCE"}),
        replace(p, bars=p.bars.iloc[::-1]),
        replace(p, eligibility=bad),
        replace(p, eligibility=p.eligibility.iloc[1:]),
    ):
        with pytest.raises(ValueError, match="complete eligible"):
            count_feature(changed)


def test_theory_is_a_diagnostic():
    assert [reference_probability(k, effect=0.0) for k in range(6)] == [0.5] * 6
    assert reference_probability(4, effect=0.0015) == pytest.approx(0.5534, abs=0.00005)
    assert reference_probability(4, effect=0.006) == pytest.approx(0.7042, abs=0.00005)


def test_switch_paths_have_independent_storage():
    paths = engineering_markets()
    changed = paths["reversal"]
    before = paths["strong"].bars.iloc[0, 0]
    changed.bars.iloc[0, 0] = 0.0
    changed.sectors[A] = "altered"
    changed.benchmark.iloc[0] = 0.0
    for name in ("strong", "disappearance"):
        assert paths[name].bars.iloc[0, 0] == before
        assert paths[name].benchmark.iloc[0] > 0
        assert paths[name].sectors[A] == UNIVERSE[A]
