"""Replay both versions of the Phase 5.1 correction, offline in a temporary directory."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from check_catalog import SPEC, SYMBOLS, correction_case

from horizon_five.data.storage import StorageError, load_panel, save_panel


def main() -> None:
    sessions, original, corrected = correction_case()
    print("SYNTHETIC | Temporary SQLite + Parquet | No network")
    with TemporaryDirectory() as folder:
        root = Path(folder)
        ids = []
        for day, frame in enumerate((original, original.copy(), corrected)):
            entry = save_panel(
                root,
                frame,
                spec=SPEC,
                sessions=sessions,
                symbols=SYMBOLS,
                observed_at=datetime(2023, 2, 1, 12, tzinfo=UTC) + timedelta(days=day),
            )
            ids.append(entry.version_id)
        if ids[0] != ids[1] or ids[0] == ids[2] or len(list(root.glob("*.parquet"))) != 2:
            raise RuntimeError("Unexpected number of stored versions")
        print("PASS | 3 observations | 2 Parquet files")
        for key, price in ((ids[0], 99.75), (ids[2], 100.25)):
            restored = load_panel(root, key, sessions=sessions, symbols=SYMBOLS)
            value = restored.loc[(sessions[-1], "ALPHA"), "close"]
            if value != price:
                raise RuntimeError("Replayed the wrong close")
            print(f"PASS | {key[:12]} | ALPHA final close {value:.2f}")

        # Deliberate damage only to the temporary synthetic copy.
        (root / f"{ids[2]}.parquet").write_bytes(b"corrupt demo")
        try:
            load_panel(root, ids[2], sessions=sessions, symbols=SYMBOLS)
        except StorageError as exc:
            if str(exc) != "File checksum mismatch":
                raise
            print("PASS | Damaged file rejected")
        else:
            raise RuntimeError("Corrupted file accepted")
    print("PASS | Temporary files removed")


if __name__ == "__main__":
    main()
