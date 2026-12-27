# Phase 5.2 · Immutable equity panel storage

## Offline drill

Run in an activated Python 3.13 environment from the repository root.

```powershell
python -m pip install -e ".[dev]"
python -m pip check
python examples/check_storage.py
python -m pytest -q tests/test_storage.py
```

The drill uses the [Phase 5.1 synthetic correction](catalog.md) and a temporary directory. It opens a new SQLite connection for each save and load. Three observations produce two Parquet files. Reopening the original ALPHA panel gives 99.75 and reopening the correction gives 100.25. The example deliberately damages only its temporary revised file and checks that retrieval fails. It removes the directory on exit. No credentials or live data are needed.

## What is saved?

For a persistent experiment, pass an existing dedicated local directory under the ignored project root `private/` to `save_panel`. Keep the entire directory together. The directory must be trusted and support same-directory hard links, for example on local NTFS. A filesystem without hard links should fail the write. Avoid shared or synchronized folders.

| Object | Role |
| --- | --- |
| `catalog.sqlite` | Holds the two existing catalog tables. An additional `panel_files` table maps each saved full version ID to its expected file checksum. A metadata-only registration has no associated file until the actual bars are saved. |
| `<version_id>.parquet` | A complete validated equity panel with one row per session and symbol. Original and revised panels coexist. |
| Temporary file | Holds a staged write in the same folder. It is flushed, synced and checked before publication. |

[Apache Parquet](https://parquet.apache.org/docs/overview/) groups values by column. The [PyArrow](https://arrow.apache.org/docs/python/parquet.html) writer uses Zstandard compression. The stored fields are date (date32), symbol (string), open, high, low and close (float64), and volume (int64). No arbitrary DataFrame attributes are serialized. A write must preserve the original logical version ID through a full round trip. Incompatible or lossy conversions fail. Archive the data as supplied without guessing adjustments.

## Two integrity checks

The **version ID** identifies the ordered values and declared panel specification. It remains the same across repeat reads and equivalent representations. The **file checksum** identifies the exact stored bytes, including encoding and compression. An equivalent re-encoding can retain the first identity while changing the second.

Call `load_panel(root, version_id, sessions=..., symbols=...)` with the full 64-character ID, an independent schedule and the expected universe. The 12 characters in the demo are display prefixes. The reader checks the recorded file checksum before parsing, checks the schema, recomputes the logical ID, then validates the session and symbol coverage. A missing or damaged registered file stops the operation. Restore from a verified backup and investigate. The app never automatically replaces the suspect file.

## Failure and recovery

SQLite serializes writers with an immediate transaction. Repeating a save verifies the existing object and records only a new observation when appropriate. The writer publishes a new object with a hard link that cannot replace an existing destination. No application update or delete API is provided. External changes remain possible. Catalog and file checks detect accidental damage assuming a trusted catalog.

SQLite and the filesystem do not share a transaction. If a process stops after file publication but before the catalog commit, an unregistered file may remain. A retry can adopt it only if its bytes exactly match a newly verified write. Different bytes cause a failure. An interruption can also leave temporary files. Keep private backups. This is application-level immutability, with no guarantee against intentional modification or device failure.

The current implementation buffers a whole equity panel in memory and verifies all columns. Use modest panels. This step excludes benchmark bundles, parent links, manifests and incremental sync. The reader still needs the independent calendar and universe. No experiment is authorized for real-data training by storage success alone.
