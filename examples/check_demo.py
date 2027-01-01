"""Exercise the public dashboard from a temporary, explicitly selected set of files."""

import argparse
import sys
from contextlib import chdir
from importlib.util import find_spec
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "__init__",
    "dashboard",
    "replay",
    "replay_view",
    "contributions",
    "contribution_view",
    "research",
    "research_view",
    "quality",
    "quality_view",
    "data/__init__",
    "data/calendar",
    "data/validation",
)
EVIDENCE = (
    "forecast-replay",
    "forecast-explanations",
    "selection-by-seed",
    "recalibration-by-seed",
    "research-development",
    "research-locked",
    "quality-panel",
)
PUBLIC = (
    ".streamlit/config.toml",
    "requirements.txt",
    "streamlit_app.py",
    "dashboard.css",
    *(f"src/horizon_five/{module}.py" for module in MODULES),
    *(f"docs/{name}.json" for name in EVIDENCE),
)
TRAINING = ("sklearn", "xgboost", "quantlens")


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


def stage(folder: Path) -> None:
    """Never traverse the repository or include a directory of unreviewed contents."""
    for relative in PUBLIC:
        source = ROOT / relative
        require(source.resolve() == source and source.is_file(), f"Check {relative}")
        target = folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, target)


def verify(app, *markers: str) -> None:
    require(not app.exception and not app.error, "Workspace did not load cleanly")
    html = "".join(node.value for node in app.html)
    require(all(m in html for m in ("Synthetic data", *markers)), "Unexpected dashboard result")
    require(any("No live NSE forecasts" in c.value for c in app.caption), "Missing disclosure")


def exercise(folder: Path) -> None:
    """Run only against staged files. Each AppTest has its own visitor state."""
    from streamlit import get_option
    from streamlit.testing.v1 import AppTest

    require(get_option("client.showErrorDetails") == "none", "Check public error display")
    entry = str(folder / "streamlit_app.py")
    start = perf_counter()
    first = AppTest.from_file(entry, default_timeout=45).run()
    verify(first, "79.6%")
    print(f"PASS | Prediction replay | First render {perf_counter() - start:.3f} s")
    second = AppTest.from_file(entry, default_timeout=45).run()
    second.segmented_control(key="stock").set_value("BETA").run()
    second.toggle(key="show_outcome").set_value(True).run()
    verify(second, "54.8%", "Later closes")
    start = perf_counter()
    for name, marker in (
        ("Explain forecast", "89.5%"),
        ("Forecast comparison", "+0.000150"),
        ("Research", "+0.232141"),
        ("Data quality", "Original panel"),
    ):
        first.segmented_control(key="workspace").set_value(name).run()
        verify(first, marker)
        if name == "Forecast comparison":
            first.selectbox(key="study").select("Recalibration").run()
            verify(first, "+0.001507")
        if name == "Research":
            first.segmented_control(key="research_study").set_value("Development").run()
            verify(first, "\u22120.069411")
        print(f"PASS | {name}")
    first.selectbox(key="quality_case").select("Missing stock bar").run()
    verify(first, "Rejected", "Leave the outcome unknown")
    first.button(key="reset_demo").click().run()
    verify(first, "79.6%")
    require(not first.toggle(key="show_outcome").value, "Reset left the outcome visible")
    second.run()
    verify(second, "54.8%", "Later closes")
    print(f"PASS | Two independent sessions and reset | Checks {perf_counter() - start:.3f} s")

    for name, module in tuple(sys.modules.items()):
        require(name not in TRAINING, "A training dependency was imported")
        if name == "horizon_five" or name.startswith("horizon_five."):
            path = Path(module.__file__).resolve()
            require(
                path.is_relative_to(folder) and path.relative_to(folder).as_posix() in PUBLIC,
                "Unexpected module outside the demo",
            )
    require(
        all((folder / p).read_bytes() == (ROOT / p).read_bytes() for p in PUBLIC),
        "A staged file changed during the check",
    )
    print(f"PASS | {len(EVIDENCE)} synthetic files | No training or provider modules loaded")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--minimal",
        action="store_true",
        help="Require an environment with no research package or training stack.",
    )
    args = parser.parse_args()
    if args.minimal:
        for package in ("horizon_five", *TRAINING):
            require(find_spec(package) is None, f"Unexpected installed package: {package}")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        stage(folder)
        # In the full development environment, prefer this copy over the editable
        # install. The minimal CI job exercises the entry point's own import path.
        if find_spec("horizon_five") is not None:
            sys.path.insert(0, str(folder / "src"))
        with chdir(folder):
            exercise(folder)


if __name__ == "__main__":
    main()
