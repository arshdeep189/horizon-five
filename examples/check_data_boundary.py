"""Check Git paths before a private data pilot. No credentials or provider calls."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_DIRS = ("private", "data", "cache", "artifacts", "models", "exports", "runs")
PROBES = (
    ".env",
    ".env.local",
    ".streamlit/secrets.toml",
    *(f"{folder}/boundary-probe.json" for folder in PRIVATE_DIRS),
)


def _git(*args: str, stdin: bytes = b"") -> bytes:
    """Read Git metadata locally. Keep diagnostics and any private paths off stdout."""
    result = subprocess.run(
        ["git", *args], cwd=ROOT, input=stdin, capture_output=True, timeout=15, check=False
    )
    if result.returncode:
        raise RuntimeError("Git check failed. Check the checkout and repository ignore rules.")
    return result.stdout


def _check_rules() -> None:
    # Git checks the working tree. An unstaged repair must not mask a broken index.
    rules = ROOT / ".gitignore"
    staged = _git("show", ":.gitignore").replace(b"\r\n", b"\n")
    if rules.is_symlink() or rules.read_bytes().replace(b"\r\n", b"\n") != staged:
        raise RuntimeError("Working and staged ignore rules differ")
    # Git emits four NUL-delimited fields per match. Require a positive rule from
    # the repository itself, even if a developer's global ignore file masks a gap.
    probes = b"".join(name.encode() + b"\0" for name in PROBES)
    output = _git("check-ignore", "--no-index", "-v", "-z", "--stdin", stdin=probes)
    fields = iter(output.split(b"\0")[:-1])
    protected = {
        path
        for source, _, pattern, path in zip(fields, fields, fields, fields, strict=True)
        if source == b".gitignore" and not pattern.startswith(b"!")
    }
    if protected != {name.encode() for name in PROBES}:
        raise RuntimeError("A required path lacks a repository .gitignore rule.")


def _reserved(path: str) -> bool:
    """Match reserved roots without blocking the package's src/horizon_five/data."""
    parts = path.casefold().split("/")
    name = parts[-1]
    return (
        parts[0] in PRIVATE_DIRS
        or name == ".env"
        or (name.startswith(".env.") and name != ".env.example")
        or parts[-2:] == [".streamlit", "secrets.toml"]
        or name.endswith(
            (".key", ".pem", ".parquet", ".joblib", ".pkl", ".csv", ".db", ".npy", ".npz")
        )
        or ".sqlite" in name
    )


def main() -> int:
    """Return nonzero on a missing rule, a staged/tracked private path or Git failure."""
    try:
        if _git("rev-parse", "--show-prefix").strip():
            raise RuntimeError("Run from a project with its own repository")
        entries = _git("ls-files", "--cached", "-z").split(b"\0")
        if b".gitignore" not in entries:
            raise RuntimeError("The repository needs a tracked .gitignore")
        _check_rules()
        blocked = sum(
            _reserved(path.decode("utf-8", "surrogateescape")) for path in entries if path
        )
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError):
        print("FAIL | Could not verify repository rules. Check Git and the staged .gitignore.")
        return 1
    if blocked:
        print(
            f"FAIL | {blocked} reserved path(s) in the Git index. Inspect locally before sharing."
        )
        return 1
    print(f"PASS | {len(PROBES)} ignore probes | 0 reserved paths in the Git index")
    print("Path check only. Review staged content separately.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
