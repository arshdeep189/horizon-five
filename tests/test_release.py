"""Run the release check offline against disposable Git indexes and invented markers."""

import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECK = runpy.run_path(str(ROOT / "examples/check_demo.py"))
SCRIPT = "examples/check_release.py"


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, capture_output=True, check=True, timeout=15)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    CHECK["stage"](tmp_path)
    (tmp_path / "examples").mkdir()
    for script in (
        SCRIPT,
        "examples/check_demo.py",
        "examples/check_data_boundary.py",
        ".gitignore",
    ):
        shutil.copyfile(ROOT / script, tmp_path / script)
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "core.autocrlf", "false")
    git(tmp_path, "add", ".")
    return tmp_path


def check(root: Path, *, ok: bool = False) -> str:
    result = subprocess.run(
        [sys.executable, SCRIPT], cwd=root, capture_output=True, text=True, timeout=45
    )
    assert result.returncode == (0 if ok else 1)
    assert not result.stderr
    assert ("PASS | 24 public files" if ok else "FAIL |") in result.stdout
    return result.stdout


def test_local_crlf_and_untracked_file_are_compatible(repo):
    path = repo / "dashboard.css"
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    (repo / ".env").write_text("api_key=" + "x" * 30)
    check(repo, ok=True)


@pytest.mark.parametrize(
    "value",
    [
        "-----BEGIN " + "PRIVATE KEY-----",
        "eyJ" + ".".join(["x" * 12] * 3),
        "github_pat_" + "x" * 40,
        "ghp_" + "x" * 36,
        "Authorization: Bearer " + "x" * 24,
        'UPSTOX_ACCESS_TOKEN = "' + "x" * 28 + '"',
        '{"api_key": "' + "x" * 24 + '"}',
    ],
)
def test_only_staged_bytes_scanned_and_no_details_printed(repo, value):
    note = repo / "invented note.md"
    note.write_text(value, encoding="utf-8")
    git(repo, "add", note.name)
    note.write_text("local correction", encoding="utf-8")
    message = check(repo)
    assert "Possible credential" in message
    assert value not in message and note.name not in message


def test_public_input_must_be_tracked(repo):
    git(repo, "rm", "--cached", "docs/quality-panel.json")
    check(repo)


def test_public_input_must_match_the_index(repo):
    path = repo / "docs/forecast-replay.json"
    path.write_bytes(path.read_bytes() + b" ")
    check(repo)


@pytest.mark.parametrize(
    "extra",
    ["scikit-learn==1.7.2", "streamlit==1.69.0", "--extra-index-url https://example.invalid"],
)
def test_demo_only_pins(repo, extra):
    with (repo / "requirements.txt").open("a", encoding="utf-8") as handle:
        handle.write("\n" + extra + "\n")
    git(repo, "add", "requirements.txt")
    check(repo)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ('showErrorDetails = "none"', 'showErrorDetails = "full"'),
        ("gatherUsageStats = false", "gatherUsageStats = true"),
        ("[theme]", "[server]\nenableStaticServing = true\n[theme]"),
    ],
)
def test_risky_settings_rejected(repo, before, after):
    config = repo / ".streamlit/config.toml"
    raw = config.read_text(encoding="utf-8")
    assert before in raw
    config.write_text(raw.replace(before, after), encoding="utf-8")
    git(repo, "add", ".streamlit/config.toml")
    check(repo)


def test_reserved_paths_also_fail_the_release(repo):
    private = repo / "private"
    private.mkdir()
    (private / "fixture.json").write_text("{}")
    git(repo, "add", "-f", "private/fixture.json")
    assert "reserved path" in check(repo)
