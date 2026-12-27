# Phase 5.3 · Replaying the inputs to an experiment

A snapshot identifies one equity panel, one price benchmark and the context needed to interpret them. Save the full snapshot ID with the experiment. Keep the entire local archive, including its SQLite catalog and Parquet files, in a separate backup.

## Reproduce the correction drill

Run from the repository root with the Python 3.13 environment activated. The example uses a temporary local directory and fictional data. It opens fresh connections for replay and removes the directory on exit.

```powershell
python examples/check_snapshots.py
python -m pytest -q tests/test_snapshots.py
```

Both ALPHA and the fictional index start at 100. A six-session series spans five close-to-close intervals. Relative performance in percentage points is the stock's percentage return minus the index's percentage return over those same intervals.

| Read | Snapshot | Equity file | Benchmark file | ALPHA return | Index return | Relative |
| --- | --- | --- | --- | ---: | ---: | ---: |
| First | A | E1 | I1 | −0.25% | +1.00% | −1.25 pp |
| Same data again | A | E1 | I1 | −0.25% | +1.00% | −1.25 pp |
| ALPHA corrected | B | E2 | I1 | +0.25% | +1.00% | −0.75 pp |
| Index corrected | C | E2 | I2 | +0.25% | −0.50% | +0.75 pp |

The first correction changes the five-session stock label. The second changes relative performance while the label stays positive. These are retrospective outcomes. Neither five-session result was available at the first close.

## How the archive fits together

```mermaid
flowchart TB
    A["A · original"] -->|stock correction| B["B · revised stock"]
    B -->|index correction| C["C · revised index"]
    A --> E1["Equities E1"]
    A --> I1["Index I1"]
    B --> I1
    B --> E2["Equities E2"]
    C --> E2
    C --> I2["Index I2"]
```

A, B and C are display aliases. Actual IDs are full SHA-256 digests. The lineage arrows show revision order. Each child records its immediate parent's ID. An identical refresh with the current ID as parent keeps that ID. Reverting to earlier values after a correction creates a new lineage entry but reuses matching files.

| Stored item | Contents |
| --- | --- |
| `panel_versions` and `panel_files` | Existing [equity catalog](catalog.md) and [immutable OHLCV objects](parquet.md) |
| `benchmark_files` | Logical version and file checksum for a separate date-indexed OHLC price index. No invented volume. |
| `snapshots` | Canonical JSON manifest, both version IDs and optional parent reference |
| `snapshot_observations` | UTC receipt times, keyed by snapshot and instant. Retrying one event adds no duplicate. |

The manifest includes provider, synthetic flag, exact ordered session dates, sorted stock symbols, inclusive query bounds, versioned calendar, universe and corporate action declarations, price and volume conventions, benchmark identifier, terms reference and review date. It records row counts, component versions and both physical checksums. Arbitrary DataFrame attributes stay out of the manifest. Use stable non-secret identifiers in the explicit specification.

The snapshot ID covers the exact canonical JSON, including checksums and lineage. A different encoding can change an archive checksum even with identical logical prices. The catalog keeps later observation times outside the digest. The receipt time describes when the complete batch was observed and does not prove when individual values originally became available.

## API

`save_snapshot` accepts a trusted existing directory, a complete validated equity panel, an OHLC benchmark, a `SnapshotSpec`, an independent exchange schedule and universe, an aware receipt timestamp and an optional parent ID. It returns the full snapshot ID. See [the working example](../examples/check_snapshots.py). The caller must supply the correct independent schedule. A benchmark with a missing, duplicate or unexpected session stops the write. The snapshot format assumes one source and calendar for both inputs.

To inspect a stored version, supply the archive root and full ID. The example below assumes an existing private archive and a saved experiment record.

```python
from pathlib import Path

from horizon_five.data.snapshots import load_snapshot

replay = load_snapshot(Path("private/archive"), experiment["snapshot_id"])
stocks = replay.equities
index = replay.benchmark
metadata = replay.manifest
receipt_times = replay.observations_utc
```

Replay checks the manifest digest, catalog links, the immediate parent record when present, both pinned file checksums, decoded logical identities, schemas and calendar alignment. It never fetches newer values. A successful replay can still contain unverified adjustments. Receipt history is a separate catalog log. It is outside the manifest's checksum.

## Operational limits

- Use an existing local directory supporting hard links, such as a private folder on NTFS. File and catalog checks assume trusted local storage. Never publish the private archive.
- Writers use one SQLite transaction for the snapshot and its component registrations. A failure can leave unregistered files on disk. Only a byte-identical retry may adopt them. Back up the catalog and objects together when writers are idle.
- Snapshots contain complete, in-memory panels. The [sync layer](sync.md) can fetch new and revised dates incrementally. Dynamic index membership, historical price verification and model training remain separate work. Reproducing an ML run will also require the code, environment, model settings and seeds.
