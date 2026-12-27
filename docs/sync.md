# Phase 5 · Incremental reads and the offline replay audit

## Reproduce the experiment

Run in the activated Python 3.13 environment from the repository root. These commands use invented data and temporary local archives. The provider integration tests substitute fictional API responses.

```powershell
python examples/check_sync.py
python -m pytest -q tests/test_sync.py tests/test_pilot_panel.py
python -m coverage run -m pytest -q
python -m coverage report -m
```

Two equities and a price index have 25 fictional weekday sessions. The three-session overlap is a demonstration choice. It is independent of the five-session prediction horizon.

| Step | Sessions requested | What the source changed | Result |
| --- | --- | --- | --- |
| Bootstrap | 1–20 | Original series | Snapshot A |
| Extend to 25 | 18–25 | Session 20, ALPHA close 99.75 to 100.25 | Snapshot B |
| Refresh | 23–25 | Session 4, index close 100 to 99.50 | Reuse B. The correction is outside the request. |
| Reconcile | 1–25 | The same older correction | Snapshot C. The equity file from B is reused. |

The extension requests five new sessions and revisits three old ones. It reads 8 of 25 sessions per instrument, a 68% reduction in dates for this step. A shorter range can still require the same number of HTTP calls. The final full read is intentional. It checks earlier history for revisions.

ALPHA closed at 100 on session 15. The return five sessions later changes from −0.25% to +0.25% after the correction. The original label still belongs to the original snapshot. This is an illustration of revision risk, with no model fitting.

## Sync contract

Pass a trusted, existing archive folder to `sync_snapshot` with a provider, a [snapshot specification](snapshots.md), independently established sessions and symbols, and the full ID to extend. The demo includes a complete [range provider](../examples/check_sync.py). Each inclusive request returns a `Window` containing exactly the expected equity OHLCV rows and index OHLC dates. Both frames must identify the source and synthetic status. The index must carry its instrument key.

| Setting | Behavior |
| --- | --- |
| No base ID | Read the supplied schedule in full. |
| Base ID and default overlap | Verify the base, then read missing sessions plus the final three cached sessions. Earlier and later extensions are supported. |
| `overlap=0` | Fetch only absent sessions. With full coverage, return the base without a request or a new observation. Original query bounds remain in effect. |
| `reconcile=True` | Fetch the complete target schedule and compare every cached row. Use after a known revision or a suspected change in historical data. |
| Changed basis, policy, universe or existing calendar | Stop before fetching. Re-establish the correct specification and start an independent series. |

The planner groups consecutive positions on the supplied schedule and splits at year boundaries. An exchange holiday never consumes an overlap slot. A missing response row aborts the refresh even if the old file contains an earlier value for the same date. Coverage is checked before merging. Neither forward filling nor an inner join hides a gap.

The provider controls authentication, pacing and bounded retries. The caller passes no secrets in the specification. The default receipt clock is UTC after fetching. A simulated clock is used only in the exercise. The base is explicit, so callers can branch deliberately and cannot silently overwrite another branch.

## What is recorded?

A successful sync adds a `sync_batches` entry inside the [SQLite transaction](catalog.md). The record includes the base ID, resulting snapshot ID, receipt time, mode, overlap, inclusive request ranges, session counts and retry counts when the adapter exposes them. Unavailable retry counts are recorded as null. Failed calls add no successful observation. An exact replay at the same UTC instant is idempotent. Conflicting reports at the same instant are rejected.

An equity revision counts one existing date and stock pair even if several OHLCV fields changed. An index revision counts one date. New dates are counted separately. Comparing old and new rows uses exact values. The report distinguishes the fetched dates from cached dates inherited by the new snapshot. Its receipt time records assembly of the refreshed dataset. It does not imply every row was re-observed then.

Incremental reads reduce acquisition work. The current [Parquet layer](parquet.md) still writes a complete immutable file for each changed component. Unchanged components are reused. The implementation requires local hard links, keeps panels in memory and has no automatic deletion policy.

## Audit before trusting a replay

Run `audit_archive(root)` on an idle archive. No provider argument or credential is used.

1. Check SQLite integrity and foreign keys. Verify every registered snapshot, including earlier versions beyond the latest snapshot.
2. Reopen the referenced Parquet files, verify checksums, reconstruct logical IDs and validate sessions, symbols, row counts, zero-volume totals and observation links.
3. Rebuild each logged request plan. Recompute changes from the stored base and result. Reject inconsistent counts and changes outside the recorded fetch windows.
4. Report unreferenced top-level Parquet files without deleting them. Investigate interrupted writes and standalone Phase 5.2 objects before taking action.

A database rollback cannot undo a file already published. A retry can reuse a byte-identical file. Keep verified backups of the catalog and objects together. The audit checks internal consistency against the trusted local catalog. It cannot detect a correction still held only by a provider, prove point-in-time availability or certify the truth of an external retry count. Earlier 5.3 snapshots and direct saves without a sync log remain readable.

## Optional private pilot

The synthetic verification above is sufficient for the offline exercise. The following separate command writes actual data to the ignored `private/january-pilot/` directory. Use it only on the account holder's private machine after reviewing the [data policy](data-access.md), [Upstox API usage policy](https://upstox.com/developer/api-documentation/api-usage-policy/) and [hidden prompt instructions](upstox-pilot.md). Use local storage outside cloud backup or publicly shared folders. Never commit or share that archive.

```powershell
python examples/check_data_boundary.py
python examples/sync_pilot.py --private
python examples/sync_pilot.py --audit
```

The first private sync reads the 21 scheduled sessions of January 2023 for the three [pilot stocks and Nifty 50](acquisition-pilot.md). Subsequent private runs check the three most recent pilot sessions. A run with `--private --full` rechecks the month. Each window needs four historical reads under normal conditions. The separate `--audit` mode reads local data only. The original `check_upstox.py --panel` still stores nothing.

Run one private writer at a time. A missing catalog in a nonempty folder, an invalid archive or multiple possible latest snapshots requires local investigation. The live command gives only status messages. A detected revision is retained for review. The source adjustment basis, volumes, membership history and exceptional trading dates still require Phase 6 checks. No trading signals or training permission follow from a passing audit.
