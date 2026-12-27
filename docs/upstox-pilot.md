# Read-only instrument and access checks

**Phase 4.2 · Local pilot only · API references checked 27 December 2026**

This step tests current instrument identity and access to four quotes. It does not download historical candles, verify corporate actions, train on real prices or change the synthetic lab. The [data access policy](data-access.md) applies to all live requests.

## Run without a token

From the project root in the activated Python 3.13 environment, run the following checks.

```sh
python examples/check_data_boundary.py
python -m pytest -q tests/test_upstox.py
python examples/check_upstox.py --directory
```

The first two commands use local Git and invented test records. The third downloads the [public Upstox NSE instrument directory](https://upstox.com/developer/api-documentation/instruments/) into memory. It uses no account credentials. It should show two PASS lines, one for TCS, ICICIBANK and RELIANCE, and one for Nifty 50.

### What the lookup checks

| Identifier | Meaning in this pilot |
| --- | --- |
| Trading symbol | A readable ticker that can change. Match the expected name within the right exchange, segment and series. |
| ISIN | Identifies a security issue. A restructuring may require a new mapping. |
| Instrument key | The identifier sent to the Upstox API. For a pilot equity the key must agree with the directory ISIN in the form `NSE_EQ\|<ISIN>`. |
| Exchange token | A separate exchange identifier. It can be reused and is unsuitable as a permanent research key. |
| Analytics Token | A private credential that authorizes read access. It is never an instrument identifier. |

Horizon Five restricts the selection to the NSE exchange, NSE_EQ segment and EQ series before calling the QuantLens 1.1.0 stock parser. Exactly one usable row per ticker must remain. Conflicting or repeated mappings stop the check. Nifty 50 uses the separate NSE_INDEX segment and INDEX instrument type. It is a price benchmark without an equity ISIN in this lookup.

The directory describes current instruments. A successful match cannot establish the correct historical identifier, listing status or membership for every past date. Verify effective dates before treating an identifier as continuous.

## Local live check

1. Check for an existing Analytics Token in [Upstox Developer Apps](https://account.upstox.com/developer/apps) under Analytics. Use the existing credential if available. Only one can be active. Avoid revoking a credential used by another project.
2. If you need a new credential and have no active one, follow the [Analytics Token guide](https://upstox.com/developer/api-documentation/analytics-token/). Choose Generate Token, confirm in Upstox and copy the token privately. Do not send it to anyone.
3. Run the command below in an interactive local terminal. Wait for the hidden input prompt. Paste just the token and press Enter. No characters should appear. Do not supply the token as an argument, include the word Bearer, paste it at a shell prompt or create a repository file.

```sh
python examples/check_upstox.py --live
```

The command checks the public directory again and then makes one [V3 last traded price request](https://upstox.com/developer/api-documentation/ltp-v3/) for the four keys. The credential goes in the authorization header of that GET only. The client refuses redirects and does not retry. It checks the returned instrument identifiers and requires positive, finite prices. The response field `instrument_token` carries the instrument key, not the private access credential.

The final success message is `PASS | Quote access | 4/4 instrument keys matched`. Prices and the token are neither printed nor written to disk by the script. Do not enable HTTP debug logging or take screenshots of the token page. Clear the clipboard after use.

A successful check confirms a usable quote response at that time. It cannot certify which credential type was pasted, historical data access, freshness of the quotes or the adjustment basis. Choose the Analytics credential yourself. Upstox documents it as read-only, valid for one year, with no static IP requirement for market quotes or historical data.

### If a check fails

| Message | Next action |
| --- | --- |
| Directory or equity/index mapping failure | Recheck the current directory later. Investigate identifier or series changes before accepting a replacement. |
| Hidden input unavailable | Open an interactive PowerShell terminal. Avoid a notebook, redirected input or an IDE output pane. |
| Access denied | Check expiry and permissions in the developer console. Never paste the credential into an issue. |
| Rate limited | Pause and respect the [provider limits](https://upstox.com/developer/api-documentation/rate-limiting/). |
| Network or TLS failure | Check connectivity and local certificate configuration. Keep TLS verification enabled. |
| Missing or malformed quote | Keep the pilot unverified. Check the directory and provider status before another attempt. |

Only share the short PASS or FAIL messages. An exposed token should be revoked and replaced through the account portal. Keep all live requests outside CI and the public dashboard. See the [Upstox usage policy](https://upstox.com/developer/api-documentation/api-usage-policy/).

## Interview note

Identity, authorization and data quality answer different questions. A correct key selects the requested instrument. A credential controls access. Neither guarantees that a historical series is complete or correctly adjusted.
