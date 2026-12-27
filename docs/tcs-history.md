# TCS daily history pilot

Phase 4.3 tests one development month in memory. Follow the [data access policy](data-access.md) and [hidden token instructions](upstox-pilot.md). Only the last command below needs network access. Run it privately in an interactive terminal.

```powershell
python -m pytest -q tests/test_history.py
python examples/check_data_boundary.py
python examples/check_upstox.py --history
```

## What counts as a pass?

1. The public directory resolves all four pilot instruments. Only TCS is requested from the historical endpoint. Its current EQ key must match ISIN `INE467B01029` from the [TCS March 2023 share capital audit, page 2](https://www.tcs.com/content/dam/tcs/pdf/discover-tcs/investor-relations/corporate-governance/fy23/Share-Capital-Audit-Report-quarter-ended-Mar-31-2023.pdf). This cross-check does not establish point-in-time membership or a full identity history.
2. Paste the Analytics Token at the hidden prompt. QuantLens 1.1.0 fetches [V3 daily candles](https://upstox.com/developer/api-documentation/v3/get-historical-candle-data/) for 1–31 January 2023 inclusive. Upstox puts the end date first in the URL. One retry is possible for timeouts, connection failures or selected transient server errors. A denial or rate limit stops the check. The directory and history timers exclude typing time.
3. QuantLens converts aware timestamps to Indian session dates, orders the bars and checks their values. Horizon Five adds the TCS symbol and validates the panel against an independent schedule. See [NSE/CMTR/54757](https://archives.nseindia.com/content/circulars/CMTR54757.pdf). For this month only, remove Republic Day, 26 January, from 22 weekdays. Expect all 21 sessions from 2 to 31 January, each exactly once. Do not reuse this shortcut for other months or infer dates from the response.
4. Expect `21/21 sessions`, no zero-volume rows and a final `HOLD` explaining that prices and volume still need verification. The hold is intentional. A zero-volume row produces `REVIEW` and a nonzero exit code. Any failure warrants investigation. Never forward-fill a bar or change the expected calendar just to pass.

### Why check the dates?

Suppose the provider leaves out 25 January and supplies 26 January. A count of 21 passes a naive length check. Only 20 scheduled dates match, giving 20/21 or 95.24% coverage, plus one unexpected date. A five-row shift across missing sessions can point to the wrong target day even if prices look plausible.

### Why hold the data?

[TCS announced ₹75 per share including a special dividend of ₹67](https://www.tcs.com/who-we-are/newsroom/press-release/tcs-financial-results-q3-fy-2023). This is a reason to check adjustment conventions independently. A price move alone cannot establish how the feed handles cash distributions. Our price-only target excludes dividend income. Leave provider OHLCV unchanged and do not create labels or features here.

The caller receives a temporary (date, symbol) panel with provider, key, bounds, UTC retrieval time, session reference and unverified price and volume basis in DataFrame attributes. Retrieval time describes this download, not historical availability. These attributes are temporary diagnostics, not a versioned snapshot. The CLI prints only status and timing information. It saves no candles, token, charts or models. The synthetic workflow and sealed periods are unchanged.
