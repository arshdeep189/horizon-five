"""Exercise public navigation, session boundaries and synthetic release failures."""

import runpy
import tomllib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
CHECK = runpy.run_path(str(ROOT / "examples/check_demo.py"))
PAGES = (
    ("Prediction replay", "forecast-replay", "79.6%"),
    ("Explain forecast", "forecast-explanations", "89.5%"),
    ("Forecast comparison", "selection-by-seed", "+0.000150"),
    ("Research", "research-locked", "+0.232141"),
    ("Data quality", "quality-panel", "Original panel"),
)


def start(root: Path = ROOT) -> AppTest:
    return AppTest.from_file(str(root / "streamlit_app.py"), default_timeout=30).run()


def page(app: AppTest) -> str:
    assert not app.exception
    assert any("No live NSE forecasts" in node.value for node in app.caption)
    html = "".join(node.value for node in app.html)
    assert "Synthetic data" in html
    return html


def check_reset(app: AppTest) -> None:
    app.button(key="reset_demo").click().run()
    assert not app.error and not app.warning
    assert app.segmented_control(key="workspace").value == "Prediction replay"
    assert app.segmented_control(key="stock").value == "ALPHA"
    assert app.selectbox(key="signal_date").value == "2023-08-23"
    assert app.segmented_control(key="window").value == 60
    assert not app.toggle(key="show_outcome").value
    assert "79.6%" in page(app) and "Later closes" not in page(app)
    app.run()
    assert "79.6%" in page(app) and "+2.11%" not in page(app)


@pytest.mark.parametrize("workspace", [row[0] for row in PAGES])
def test_reset_from_each_workspace(workspace):
    app = start()
    app.segmented_control(key="stock").set_value("BETA").run()
    app.selectbox(key="signal_date").select("2023-06-13").run()
    app.segmented_control(key="window").set_value(20).run()
    app.toggle(key="show_outcome").set_value(True).run()
    assert "Later closes" in page(app)
    app.segmented_control(key="workspace").set_value(workspace).run()
    assert not app.error and workspace.split()[0] in page(app)
    check_reset(app)
    app.button(key="previous").click().run()
    assert app.selectbox(key="signal_date").value == "2023-08-22"
    assert "Later closes" not in page(app)


def test_reset_clears_only_the_current_visitors_state():
    first, second = start(), start()
    second.segmented_control(key="stock").set_value("BETA").run()
    second.toggle(key="show_outcome").set_value(True).run()
    first.segmented_control(key="workspace").set_value("Data quality").run()
    first.selectbox(key="quality_case").select("Duplicate replaces a bar").run()
    assert "Rejected" in page(first)
    check_reset(first)
    first.segmented_control(key="workspace").set_value("Data quality").run()
    assert "Original panel" in page(first) and "Rejected" not in page(first)
    second.run()
    assert "54.8%" in page(second) and "Later closes" in page(second)


@pytest.mark.parametrize(("workspace", "asset", "marker"), PAGES)
def test_modified_public_file_fails_locally_and_reset_recovers(tmp_path, workspace, asset, marker):
    CHECK["stage"](tmp_path)
    evidence = tmp_path / "docs" / f"{asset}.json"
    original = evidence.read_bytes()
    evidence.write_bytes(original + b" ")
    app = start(tmp_path)
    if workspace != "Prediction replay":
        app.segmented_control(key="workspace").set_value(workspace).run()
    assert app.error and marker not in page(app)
    assert str(tmp_path) not in app.error[0].value
    assert not app.get("download_button")
    evidence.write_bytes(original)
    check_reset(app)


def test_public_copy_uses_only_explicit_inputs(tmp_path):
    CHECK["stage"](tmp_path)
    paths = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()}
    assert paths == set(CHECK["PUBLIC"])
    assert len([p for p in paths if p.startswith("docs/")]) == 7
    assert not any(p.startswith(("private/", "runs/", ".git/")) for p in paths)
    assert {Path(p).name for p in paths if "/data/" in p} == {
        "__init__.py",
        "calendar.py",
        "validation.py",
    }
    config = tomllib.loads((tmp_path / ".streamlit/config.toml").read_text(encoding="utf-8"))
    assert config["client"]["showErrorDetails"] == "none"
    assert not config["browser"]["gatherUsageStats"]
