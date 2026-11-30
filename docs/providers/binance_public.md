# Binance Public Provider

**Provider**: `BinancePublicProvider`
**Website**: [data.binance.vision](https://data.binance.vision)
**API Key**: Not required
**Free Tier**: Unlimited

---

## Overview

BinancePublic downloads bulk historical data from Binance's public data repository. No API key or authentication required.

**Best For**: Bulk crypto historical downloads, no geo-restrictions

---

## Quick Start

```python
from ml4t.data.providers import BinancePublicProvider

provider = BinancePublicProvider()

# Download historical data
df = provider.fetch_ohlcv("BTCUSDT", "2020-01-01", "2024-12-01", frequency="daily")
df = provider.fetch_ohlcv("ETHUSDT", "2023-01-01", "2024-12-01", frequency="hourly")

# Every spot pair the archive has ever held, delisted pairs included
usdt_pairs = provider.get_available_symbols(quote="USDT")

provider.close()
```

---

## Data Source

Data is downloaded from [data.binance.vision](https://data.binance.vision), Binance's public data archive:

- Pre-aggregated OHLCV data
- No rate limits
- No geo-restrictions
- Monthly/daily zip files
- Spot under `data/spot/`, USD-M futures (`market="futures"`) under `data/futures/um/`

### Which files are downloaded

Each `fetch_ohlcv` call first reads the archive's S3 bucket listing
(`https://s3-ap-northeast-1.amazonaws.com/data.binance.vision`, `list-type=2`, paginated by
continuation token) and then downloads only files that exist:

- one listing of the symbol's monthly folder;
- a monthly file for every requested month that has one;
- for each run of requested days without a monthly file (before the pair was listed, months
  the archive skipped, the running month), one listing of the daily folder starting at the
  run's first day, then the daily files found inside the run.

A symbol therefore costs about one request per existing file plus a few listing requests,
whatever the start date. A `start_date` of 2017-08-01 for a pair listed in 2023 does not probe
the six years before its listing.

| Case | Result |
|------|--------|
| Files exist, none inside the requested range (a dead pair after delisting, a range before listing) | Empty frame |
| Months missing in the middle (FTTUSDT has no files from 2022-12 to 2023-08) | Those bars are absent; no request is made for them |
| The archive holds no kline file for the symbol and interval | `SymbolNotFoundError` |
| The listing request fails | `NetworkError` (shared retry policy); no file is guessed at |

A file that the listing shows but whose download fails is logged as `Failed to download` with the
file name and reason. The synchronous path retries it under the shared retry policy; a file that
still cannot be fetched fails the request with `NetworkError`, because skipping it would return
the symbol with a silent gap.

### Timestamps

`timestamp` is the UTC bar start. Spot kline files dated 2025-01-01 and later store open time in
microseconds; older spot files and all USD-M futures files store milliseconds. The provider reads
spot open times from 2025-01-01 00:00 UTC on as microseconds, so a range across the change has no
jump.

---

## Supported Frequencies

| Frequency | Available |
|-----------|-----------|
| `1m` | ✅ |
| `5m` | ✅ |
| `15m` | ✅ |
| `1h` | ✅ |
| `daily` | ✅ |

---

## Symbol Format

Same as Binance:
- `BTCUSDT`, `ETHUSDT`, `BNBUSDT`, etc.

`get_available_symbols(search=None, quote=None)` returns every symbol folder in the archive's
monthly and daily kline listings for the provider's market, sorted. Delisted pairs stay in the
archive and in this list (for example `BCCUSDT`, `LUNAUSDT`, `FTTUSDT`). `quote="USDT"` keeps
symbols ending in that quote currency; `search` filters by substring. The list is read live from
the bucket listing (about 16 requests for spot).

---

## Advantages Over BinanceProvider

| Feature | BinancePublic | Binance |
|---------|---------------|---------|
| Geo-restrictions | None | Yes (some countries) |
| Rate limits | None | 1,200/min |
| Bulk downloads | Optimized | Standard API |
| Authentication | Not required | Optional |

---

## See Also

- [Cryptocurrency data sources](crypto.md)
- [Binance Data Portal](https://data.binance.vision)
- [Binance Provider](binance.md)
- [Provider reference](index.md)
