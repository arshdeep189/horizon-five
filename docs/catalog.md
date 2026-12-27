# Phase 5.1 · Which equity data did we observe?

The SQLite catalog answers two different questions. Which logical equity panels have we seen? When did we see each one?

Run the exercise locally. It uses invented bars, a temporary SQLite file and the existing environment. No token, network request or installation is required.

```powershell
python examples/check_catalog.py
python -m pytest -q tests/test_catalog.py
```

## One correction, two different outcomes

The example has two fictional stocks and six scheduled sessions. The first ALPHA close is 100. Only the last ALPHA close changes. Session six is five sessions after session one.

| Read | Last close | Five-session price return | Class | Version |
| --- | ---: | ---: | ---: | --- |
| Original | 99.75 | −0.25% | 0 | A |
| Later read of identical data | 99.75 | −0.25% | 0 | A |
| Corrected close | 100.25 | +0.25% | 1 | B |

The labels above are a worked example using final close divided by first close minus one. The catalog never computes or stores labels. Both prices lie within the candle's range, so an OHLC validity check alone cannot detect the revision.

## Two related tables

| Table | Key | Contents |
| --- | --- | --- |
| `panel_versions` | `version_id` | One row per distinct equity panel and specification, with the observed session bounds, counts and zero-volume count |
| `panel_observations` | `(version_id, observed_at_utc)` | One observation per version and receipt instant, linked to the version by a foreign key |

Three reads produce two versions and three observations. Replaying the same event with its original timestamp adds neither. A genuinely later read of unchanged data adds only an observation. Keep the original receipt timestamp on retries. Each pair of inserts runs in one transaction. If the second insert fails, SQLite rolls back the first.

This query groups reads by version.

```sql
SELECT v.version_id, v.row_count, COUNT(*) AS observations
FROM panel_versions AS v
JOIN panel_observations AS o ON o.version_id = v.version_id
GROUP BY v.version_id, v.row_count
ORDER BY MIN(o.observed_at_utc), v.version_id;
```

The demo closes and reopens the database between reads and deletes it on exit. For persistent private work, keep the database and sidecar files under the ignored project directory `private/`. Never put credentials, URLs with query parameters or arbitrary provider responses in specification fields.

## What defines a version?

1. Validate the fixed, complete stock panel against independently supplied sessions and symbols. Missing, duplicate, unordered and invalid observations fail before opening SQLite. Do not infer the schedule from the returned rows.
2. Declare the source, synthetic flag, calendar, universe, corporate action policy, price basis and volume basis. Use stable identifiers for those definitions. Update the identifier if its meaning changes. Unverified price and volume conventions must remain explicit. Check matching source and basis metadata when present.
3. Compute a SHA-256 digest over the versioned specification and ordered rows. Receipt time, fetch duration and unrelated DataFrame attributes stay outside the digest. A change to the data or its declared meaning produces a new identity. The demo shows just the first 12 characters. Store and compare the full 64.
4. Record the version and UTC observation in a dedicated local catalog. An observation time describes receipt by the research process. It cannot establish when the market first knew a value.

### Encoding for reproducibility

The first line is a compact, sorted-key JSON object with the specification and format `horizon-five/equity-ohlcv/v1`. Each following line is a JSON array containing the ISO session date, symbol, open, high, low, close and integer volume, in ascending (date, symbol) order. Each price uses an exact numerator and denominator pair. Thus 100 and 100.0 agree, and no decimal rounding hides small corrections. All lines use ASCII JSON escaping and one LF terminator, including the last. A reference test locks the encoding. Introduce a new format identifier if it changes.

### Scope and next step

This is a metadata catalog for complete equity panels. It excludes the benchmark and any model outputs. It identifies a version but cannot reconstruct its candles. A later snapshot layer must retain immutable files, verify their checksums, link related equity and benchmark artifacts and track parent versions. File bytes may change when compression changes even if the logical values stay identical. A version ID alone establishes neither correctness nor point-in-time availability.
