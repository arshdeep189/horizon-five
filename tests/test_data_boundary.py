"""Offline Git checks in disposable repositories containing only invented files."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path("examples/check_data_boundary.py")


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, timeout=15)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    (tmp_path / "examples").mkdir()
    for file in (SCRIPT, Path(".gitignore")):
        shutil.copyfile(ROOT / file, tmp_path / file)
    _git(tmp_path, "add", ".gitignore", SCRIPT.as_posix())
    return tmp_path


def _check(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(root / SCRIPT)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_public_source_and_untracked_local_files_are_allowed(repo: Path) -> None:
    for path in ("src/horizon_five/data/providers.py", ".env.example", ".env", "private/raw.json"):
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fixture", encoding="utf-8")
    _git(repo, "add", "--all")
    result = _check(repo)
    assert result.returncode == 0
    assert "PASS | 10 ignore probes" in result.stdout


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        ".streamlit/secrets.toml",
        "private/fixture with spaces.json",
        "models/fixture.bin",
        "exports/test.json",
        "docs/fixture.parquet",
        "docs/pilot.sqlite3",
        "docs/sample.key",
        "docs/labels.npy",
    ],
)
def test_forced_add_fails_without_echoing_private_details(repo: Path, path: str) -> None:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("SYNTHETIC_MARKER", encoding="utf-8")
    _git(repo, "add", "-f", "--", path)
    result = _check(repo)
    assert result.returncode == 1
    assert "1 reserved path" in result.stdout
    assert path not in result.stdout + result.stderr
    assert "SYNTHETIC_MARKER" not in result.stdout + result.stderr


def test_global_or_local_excludes_cannot_replace_repository_rule(repo: Path) -> None:
    rules = repo / ".gitignore"
    rules.write_text(rules.read_text().replace("/private/", ""), encoding="utf-8")
    _git(repo, "add", ".gitignore")
    (repo / ".git/info/exclude").write_text("/private/\n", encoding="utf-8")
    assert _check(repo).returncode == 1


def test_untracked_ignore_file_cannot_protect_a_new_clone(repo: Path) -> None:
    _git(repo, "rm", "--cached", ".gitignore")
    assert (repo / ".gitignore").is_file()
    assert _check(repo).returncode == 1


def test_fails_closed_without_git_checkout(tmp_path: Path) -> None:
    (tmp_path / "examples").mkdir()
    shutil.copyfile(ROOT / SCRIPT, tmp_path / SCRIPT)
    result = _check(tmp_path)
    assert result.returncode == 1
    assert "FAIL" in result.stdout


def test_unstaged_repair_cannot_hide_broken_staged_ignore_rules(repo: Path) -> None:
    rules = repo / ".gitignore"
    good = rules.read_text(encoding="utf-8")
    rules.write_text(good.replace("/private/", ""), encoding="utf-8")
    _git(repo, "add", ".gitignore")
    rules.write_text(good, encoding="utf-8")
    assert _check(repo).returncode == 1
    _git(repo, "add", ".gitignore")
    assert _check(repo).returncode == 0
