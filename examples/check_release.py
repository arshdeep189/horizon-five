"""Review the Git index locally before publishing the synthetic dashboard."""

import re
import subprocess
import tomllib
from io import BytesIO
from pathlib import Path

import check_data_boundary as boundary
from check_demo import PUBLIC, ROOT

# POSIX ERE for git grep. Keep matching text, paths and Git diagnostics private.
MARKERS = (
    r"-----BEGIN ([A-Z0-9]+ )*PRIVATE KEY-----",
    r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}",
    r"(gh[pousr]_|github_pat_)[A-Za-z0-9_]{30,}",
    r"Bearer[[:space:]]+[A-Za-z0-9._~-]{20,}",
    r"""(access_token|api_key|client_secret|secret_key)["']?[[:space:]]*[:=][[:space:]]*"""
    r"""["']?[A-Za-z0-9._~-]{20,}""",
)
PACKAGES = {"streamlit", "plotly", "pandas", "numpy"}


def _scan() -> bool:
    """Read staged blobs only. A Git failure must never count as a clean scan."""
    args = ["git", "grep", "--cached", "-a", "-i", "-E", "-l", "-z"]
    for pattern in MARKERS:
        args.extend(["-e", pattern])
    result = subprocess.run([*args, "--"], cwd=ROOT, capture_output=True, timeout=30, check=False)
    if result.returncode not in (0, 1) or result.stderr:
        raise RuntimeError("Git content check failed")
    return result.returncode == 1


def _public_inputs() -> None:
    """Require regular tracked files matching the local demo, including Windows checkouts."""
    entries = boundary._git("ls-files", "--stage", "-z", "--", *PUBLIC)
    regular = {}
    for record in entries.split(b"\0"):
        if not record:
            continue
        header, name = record.split(b"\t", 1)
        mode, oid, stage = header.split()
        if stage != b"0" or mode not in (b"100644", b"100755"):
            raise ValueError("Expected a regular file")
        regular[name.decode("utf-8")] = oid
    if set(regular) != set(PUBLIC):
        raise ValueError("Missing public file")
    # One batch avoids launching a separate Git process per asset on Windows.
    request = b"".join(regular[name] + b"\n" for name in PUBLIC)
    stream = BytesIO(boundary._git("cat-file", "--batch", stdin=request))
    for name in PUBLIC:
        source = ROOT / name
        if source.resolve() != source or not source.is_file():
            raise ValueError("Expected a local file")
        oid, kind, size = stream.readline().split()
        if oid != regular[name] or kind != b"blob":
            raise ValueError("Unexpected Git object")
        staged = stream.read(int(size))
        if len(staged) != int(size) or stream.read(1) != b"\n":
            raise ValueError("Incomplete Git object")
        if staged.replace(b"\r\n", b"\n") != source.read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError("Public input differs from the index")


def _settings(root: Path) -> None:
    """Check direct demo dependencies and the privacy settings shipped with the app."""
    manifest = (root / "requirements.txt").read_text(encoding="utf-8")
    pins = []
    for line in manifest.splitlines():
        line = line.partition("#")[0].strip()
        if line:
            match = re.fullmatch(r"([a-z]+)==\d+\.\d+\.\d+", line)
            if not match:
                raise ValueError("Expected one exact package pin per line")
            pins.append(match[1])
    if set(pins) != PACKAGES or len(pins) != len(PACKAGES):
        raise ValueError("Unexpected demo dependencies")
    with (root / ".streamlit/config.toml").open("rb") as handle:
        config = tomllib.load(handle)
    if (
        config.get("client", {}).get("showErrorDetails") != "none"
        or config.get("browser", {}).get("gatherUsageStats") is not False
        or config.get("server", {}).get("enableStaticServing", False) is not False
    ):
        raise ValueError("Unexpected demo settings")


def main() -> int:
    """No network, training, private archive access or file changes."""
    if boundary.main():
        return 1
    try:
        if not _scan():
            print("FAIL | Possible credential in Git index. Inspect locally before sharing.")
            return 1
        print("PASS | No configured credential markers in the Git index")
        _public_inputs()
        _settings(ROOT)
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, AttributeError):
        print("FAIL | Check Git, staged demo files, requirements and Streamlit settings.")
        return 1
    print(f"PASS | {len(PUBLIC)} public files match the index | Demo settings verified")
    print("Review the staged diff locally. This check cannot detect every secret.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
