"""Check that the installed Horizon Five package matches this checkout."""

import tomllib
from importlib.metadata import version
from pathlib import Path

import horizon_five


def test_installed_package_matches_project() -> None:
    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as config:
        project = tomllib.load(config)["project"]

    assert horizon_five.__name__ == project["name"].replace("-", "_")
    assert version(project["name"]) == project["version"]
