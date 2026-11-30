"""Tests for Binance Public Data provider module."""

import io
import zipfile
from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import polars as pl
import pytest

from ml4t.data.core.exceptions import DataValidationError, NetworkError, SymbolNotFoundError
from ml4t.data.providers.binance_public import BinancePublicProvider

S3_NAMESPACE = "http://s3.amazonaws.com/doc/2006-03-01/"
BAR_STEPS = {"5m": timedelta(minutes=5), "1h": timedelta(hours=1), "1d": timedelta(days=1)}
# Spot kline files dated from this day carry open time in microseconds.
SPOT_MICROSECOND_FILES_FROM = date(2025, 1, 1)


def _zip_csv(csv_content: str) -> bytes:
    """Zip one CSV member the way the archive does."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("klines.csv", csv_content)
    return buffer.getvalue()


def _kline_zip(start: datetime, end: datetime, step: timedelta, *, micros: bool) -> bytes:
    """Zip a headerless kline CSV with one bar every ``step`` in ``[start, end)``."""
    scale = 1_000_000 if micros else 1_000
    rows = []
    bar = start
    while bar < end:
        open_time = int(bar.timestamp()) * scale
        close_time = open_time + int(step.total_seconds()) * scale - 1
        rows.append(f"{open_time},100.0,101.0,99.0,100.5,2.0,{close_time},201.0,10,1.0,100.5,0")
        bar += step
    return _zip_csv("\n".join(rows))


class FakeArchive:
    """In-memory data.binance.vision bucket that records every request.

    Listings follow S3 list-type=2: keys sorted, ``start-after`` honoured, ``delimiter=/``
    folding sub-folders into common prefixes, and pages of ``page_size`` entries chained
    by continuation tokens. Every ``.zip`` has its ``.CHECKSUM`` sibling, as in the bucket.
    """

    def __init__(self, page_size: int = 1000, market_root: str = "data/spot") -> None:
        self.files: dict[str, bytes] = {}
        self.page_size = page_size
        self.market_root = market_root
        self.requests: list[tuple[str, dict[str, str]]] = []

    def add_month(
        self, symbol: str, interval: str, month: date, first_bar: datetime | None = None
    ) -> None:
        """Add a monthly file with bars from ``first_bar`` (default: month start) to month end."""
        start = datetime(month.year, month.month, 1, tzinfo=UTC)
        end = datetime(month.year + month.month // 12, month.month % 12 + 1, 1, tzinfo=UTC)
        self._add("monthly", symbol, interval, f"{month:%Y-%m}", first_bar or start, end, month)

    def add_day(self, symbol: str, interval: str, day: date) -> None:
        """Add a daily file with that day's bars."""
        start = datetime(day.year, day.month, day.day, tzinfo=UTC)
        self._add("daily", symbol, interval, day.isoformat(), start, start + timedelta(days=1), day)

    def _add(
        self,
        cadence: str,
        symbol: str,
        interval: str,
        label: str,
        start: datetime,
        end: datetime,
        file_date: date,
    ) -> None:
        micros = self.market_root == "data/spot" and file_date >= SPOT_MICROSECOND_FILES_FROM
        key = f"{self.market_root}/{cadence}/klines/{symbol}/{interval}/{symbol}-{interval}-{label}.zip"
        self.files[key] = _kline_zip(start, end, BAR_STEPS[interval], micros=micros)
        self.files[f"{key}.CHECKSUM"] = b"checksum"

    def get(self, url: str, params=None, headers=None) -> httpx.Response:
        """Serve one GET: a listing on the S3 endpoint, a file (or 404) on the download host."""
        params = dict(params or {})
        self.requests.append((url, params))
        request = httpx.Request("GET", url)
        if url == BinancePublicProvider.LISTING_URL:
            return httpx.Response(200, content=self._listing(params), request=request)
        key = "data/" + url.removeprefix(f"{BinancePublicProvider.BASE_URL}/")
        if key in self.files:
            return httpx.Response(200, content=self.files[key], request=request)
        return httpx.Response(404, request=request)

    def _listing(self, params: dict[str, str]) -> bytes:
        prefix = params["prefix"]
        start_after = params.get("start-after", "")
        entries: list[str] = []
        for key in sorted(self.files):
            if not key.startswith(prefix) or key <= start_after:
                continue
            rest = key[len(prefix) :]
            entry = f"{prefix}{rest.split('/', 1)[0]}/" if "/" in rest else key
            if not entries or entries[-1] != entry:
                entries.append(entry)
        offset = int(params.get("continuation-token", 0))
        page = entries[offset : offset + self.page_size]
        truncated = offset + self.page_size < len(entries)
        body = [
            f'<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="{S3_NAMESPACE}">',
            f"<Prefix>{prefix}</Prefix><IsTruncated>{str(truncated).lower()}</IsTruncated>",
        ]
        if truncated:
            body.append(f"<NextContinuationToken>{offset + self.page_size}</NextContinuationToken>")
        for entry in page:
            if entry.endswith("/"):
                body.append(f"<CommonPrefixes><Prefix>{entry}</Prefix></CommonPrefixes>")
            else:
                body.append(f"<Contents><Key>{entry}</Key><Size>1</Size></Contents>")
        body.append("</ListBucketResult>")
        return "".join(body).encode()

    @property
    def listings(self) -> list[dict[str, str]]:
        """Query parameters of each listing request, in order."""
        return [params for url, params in self.requests if url == BinancePublicProvider.LISTING_URL]

    @property
    def downloads(self) -> list[str]:
        """URLs of each file request, in order."""
        return [url for url, _ in self.requests if url != BinancePublicProvider.LISTING_URL]

    def missing(self) -> list[str]:
        """File requests that hit no file (404)."""
        return [
            url for url in self.downloads if "data/" + url.split("/data/", 1)[1] not in self.files
        ]


def _months(first: date, last: date) -> list[date]:
    """First days of the months from ``first`` to ``last`` inclusive."""
    months = []
    month = first.replace(day=1)
    while month <= last:
        months.append(month)
        month = (month + timedelta(days=32)).replace(day=1)
    return months


class TestBinancePublicProviderInit:
    """Tests for provider initialization."""

    def test_default_init(self):
        """Test default initialization."""
        provider = BinancePublicProvider()

        assert provider.name == "binance_public"
        assert provider.market == "spot"
        assert provider.timeout == 60.0

    def test_futures_market_init(self):
        """Test initialization with futures market."""
        provider = BinancePublicProvider(market="futures")

        assert provider.market == "futures"

    def test_custom_timeout(self):
        """Test initialization with custom timeout."""
        provider = BinancePublicProvider(timeout=120.0)

        assert provider.timeout == 120.0

    def test_invalid_market_raises_error(self):
        """Test invalid market raises ValueError."""
        with pytest.raises(ValueError, match="Invalid market"):
            BinancePublicProvider(market="invalid")

    def test_custom_rate_limit(self):
        """Test initialization with custom rate limit."""
        provider = BinancePublicProvider(rate_limit=(100, 60.0))

        # Rate limit should be set (internal implementation detail)
        assert provider is not None


class TestNameProperty:
    """Tests for name property."""

    def test_name_returns_binance_public(self):
        """Test name property returns correct value."""
        provider = BinancePublicProvider()
        assert provider.name == "binance_public"


class TestCreateEmptyDataframe:
    """Tests for _create_empty_dataframe method."""

    def test_empty_dataframe_schema(self):
        """Test empty DataFrame has correct schema."""
        provider = BinancePublicProvider()
        df = provider._create_empty_dataframe()

        assert df.is_empty()
        assert "timestamp" in df.columns
        assert "open" in df.columns
        assert "high" in df.columns
        assert "low" in df.columns
        assert "close" in df.columns
        assert "volume" in df.columns

    def test_empty_dataframe_dtypes(self):
        """Test empty DataFrame has correct dtypes."""
        provider = BinancePublicProvider()
        df = provider._create_empty_dataframe()

        assert df.schema["timestamp"] == pl.Datetime("us", "UTC")
        assert df.schema["symbol"] == pl.String
        assert df.schema["open"] == pl.Float64
        assert df.schema["close"] == pl.Float64
        assert df.schema["volume"] == pl.Float64


class TestNormalizeSymbol:
    """Tests for _normalize_symbol method."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return BinancePublicProvider()

    def test_uppercase_conversion(self, provider):
        """Test symbols are uppercased."""
        assert provider._normalize_symbol("btcusdt") == "BTCUSDT"

    def test_dash_removal(self, provider):
        """Test dashes are removed."""
        assert provider._normalize_symbol("BTC-USDT") == "BTCUSDT"

    def test_slash_removal(self, provider):
        """Test slashes are removed."""
        assert provider._normalize_symbol("BTC/USDT") == "BTCUSDT"

    def test_space_removal(self, provider):
        """Test spaces are removed."""
        assert provider._normalize_symbol("BTC USDT") == "BTCUSDT"

    def test_btc_alias(self, provider):
        """Test BTC is converted to BTCUSDT."""
        assert provider._normalize_symbol("BTC") == "BTCUSDT"

    def test_bitcoin_alias(self, provider):
        """Test BITCOIN is converted to BTCUSDT."""
        assert provider._normalize_symbol("BITCOIN") == "BTCUSDT"

    def test_eth_alias(self, provider):
        """Test ETH is converted to ETHUSDT."""
        assert provider._normalize_symbol("ETH") == "ETHUSDT"

    def test_ethereum_alias(self, provider):
        """Test ETHEREUM is converted to ETHUSDT."""
        assert provider._normalize_symbol("ETHEREUM") == "ETHUSDT"

    def test_btcusd_conversion(self, provider):
        """Test BTCUSD is converted to BTCUSDT."""
        assert provider._normalize_symbol("BTCUSD") == "BTCUSDT"

    def test_ethusd_conversion(self, provider):
        """Test ETHUSD is converted to ETHUSDT."""
        assert provider._normalize_symbol("ETHUSD") == "ETHUSDT"

    def test_short_symbol_adds_usdt(self, provider):
        """Test 3-character symbols get USDT appended."""
        assert provider._normalize_symbol("SOL") == "SOLUSDT"

    def test_symbol_without_known_suffix_adds_usdt(self, provider):
        """Test symbols without known suffix get USDT."""
        assert provider._normalize_symbol("DOGE") == "DOGEUSDT"

    def test_symbol_with_usdt_unchanged(self, provider):
        """Test symbols ending with USDT are unchanged."""
        assert provider._normalize_symbol("BTCUSDT") == "BTCUSDT"

    def test_symbol_with_busd_unchanged(self, provider):
        """Test symbols ending with BUSD are unchanged."""
        assert provider._normalize_symbol("BTCBUSD") == "BTCBUSD"


class TestBuildUrl:
    """Tests for URL building methods."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return BinancePublicProvider()

    @pytest.fixture
    def futures_provider(self):
        """Create futures provider instance."""
        return BinancePublicProvider(market="futures")

    def test_build_spot_url(self, provider):
        """Test spot market URL construction."""
        date = datetime(2024, 1, 15, tzinfo=UTC)
        url = provider._build_url("BTCUSDT", "1d", date)

        expected = "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1d/BTCUSDT-1d-2024-01-15.zip"
        assert url == expected

    def test_build_futures_url(self, futures_provider):
        """Test futures market URL construction."""
        date = datetime(2024, 1, 15, tzinfo=UTC)
        url = futures_provider._build_url("BTCUSDT", "1d", date)

        expected = "https://data.binance.vision/data/futures/um/daily/klines/BTCUSDT/1d/BTCUSDT-1d-2024-01-15.zip"
        assert url == expected

    def test_build_monthly_spot_url(self, provider):
        """Test spot monthly URL construction."""
        url = provider._build_monthly_url("BTCUSDT", "1h", 2024, 1)

        expected = (
            "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-2024-01.zip"
        )
        assert url == expected

    def test_build_monthly_futures_url(self, futures_provider):
        """Test futures monthly URL construction."""
        url = futures_provider._build_monthly_url("ETHUSDT", "4h", 2024, 6)

        expected = "https://data.binance.vision/data/futures/um/monthly/klines/ETHUSDT/4h/ETHUSDT-4h-2024-06.zip"
        assert url == expected


class TestIntervalMap:
    """Tests for interval mapping."""

    def test_interval_map_contains_expected_keys(self):
        """Test INTERVAL_MAP contains expected frequencies."""
        assert "minute" in BinancePublicProvider.INTERVAL_MAP
        assert "hourly" in BinancePublicProvider.INTERVAL_MAP
        assert "daily" in BinancePublicProvider.INTERVAL_MAP
        assert "weekly" in BinancePublicProvider.INTERVAL_MAP

    def test_interval_map_values(self):
        """Test INTERVAL_MAP returns correct Binance intervals."""
        assert BinancePublicProvider.INTERVAL_MAP["minute"] == "1m"
        assert BinancePublicProvider.INTERVAL_MAP["hourly"] == "1h"
        assert BinancePublicProvider.INTERVAL_MAP["daily"] == "1d"
        assert BinancePublicProvider.INTERVAL_MAP["weekly"] == "1w"


class TestDownloadAndParseZip:
    """Tests for _download_and_parse_zip method."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return BinancePublicProvider()

    def _create_mock_zip_response(self, csv_content: str, filename: str = "data.csv") -> bytes:
        """Create mock ZIP response with CSV content."""
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(filename, csv_content)
        return zip_buffer.getvalue()

    def test_parse_zip_without_header(self, provider):
        """Test parsing ZIP file without header row."""
        csv_content = """1704067200000,42000.0,42500.0,41800.0,42300.0,100.5,1704067200999,4200000.0,1000,50.0,2100000.0,0
1704153600000,42300.0,42800.0,42000.0,42600.0,150.0,1704153600999,6390000.0,1500,75.0,3195000.0,0"""

        zip_content = self._create_mock_zip_response(csv_content, "BTCUSDT-1d-2024-01-01.csv")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = zip_content

        with patch.object(provider.session, "get", return_value=mock_response):
            df = provider._download_and_parse_zip("http://test.url/data.zip")

        assert df is not None
        assert len(df) == 2
        assert "timestamp" in df.columns
        assert "open" in df.columns
        assert "close" in df.columns
        assert df["open"][0] == 42000.0

    def test_parse_zip_with_header(self, provider):
        """Test parsing ZIP file with header row."""
        csv_content = """open_time,open,high,low,close,volume,close_time,quote_volume,num_trades,taker_buy_base,taker_buy_quote,ignore
1704067200000,42000.0,42500.0,41800.0,42300.0,100.5,1704067200999,4200000.0,1000,50.0,2100000.0,0"""

        zip_content = self._create_mock_zip_response(csv_content)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = zip_content

        with patch.object(provider.session, "get", return_value=mock_response):
            df = provider._download_and_parse_zip("http://test.url/data.zip")

        assert df is not None
        assert len(df) == 1
        assert df["close"][0] == 42300.0

    def test_parse_zip_404_returns_none(self, provider):
        """Test 404 response returns None."""
        mock_response = MagicMock()
        mock_response.status_code = 404

        with patch.object(provider.session, "get", return_value=mock_response):
            df = provider._download_and_parse_zip("http://test.url/notfound.zip")

        assert df is None

    def test_parse_zip_http_error_404(self, provider):
        """Test HTTPStatusError with 404 returns None."""
        mock_response = MagicMock()
        mock_response.status_code = 404

        error = httpx.HTTPStatusError("Not found", request=MagicMock(), response=mock_response)

        with patch.object(provider.session, "get", side_effect=error):
            df = provider._download_and_parse_zip("http://test.url/notfound.zip")

        assert df is None

    def test_parse_zip_reads_microsecond_open_times(self, provider):
        """Spot files from 2025 carry microseconds; they must land on the same UTC bar starts."""
        csv_content = (
            "1735689600000000,93576.0,93702.15,93537.5,93661.2,45.9,1735689899999999,0,1,0,0,0\n"
            "1735689900000000,93661.2,93678.02,93600.0,93607.1,71.9,1735690199999999,0,1,0,0,0"
        )
        mock_response = MagicMock(status_code=200, content=_zip_csv(csv_content))

        with patch.object(provider.session, "get", return_value=mock_response):
            df = provider._download_and_parse_zip("http://test.url/data.zip")

        assert df is not None
        assert df["timestamp"].dtype == pl.Datetime("us", "UTC")
        assert df["timestamp"].to_list() == [
            datetime(2025, 1, 1, 0, 0, tzinfo=UTC),
            datetime(2025, 1, 1, 0, 5, tzinfo=UTC),
        ]

    def test_parse_zip_reads_millisecond_open_times(self, provider):
        """Pre-2025 spot files and all futures files carry milliseconds."""
        csv_content = "1704067200000,42000.0,42500.0,41800.0,42300.0,100.5,1704153599999,0,1,0,0,0"
        mock_response = MagicMock(status_code=200, content=_zip_csv(csv_content))

        with patch.object(provider.session, "get", return_value=mock_response):
            df = provider._download_and_parse_zip("http://test.url/data.zip")

        assert df is not None
        assert df["timestamp"].to_list() == [datetime(2024, 1, 1, tzinfo=UTC)]

    @pytest.mark.asyncio
    async def test_async_parser_reads_microsecond_open_times(self, provider):
        """The async parser applies the same unit detection."""
        csv_content = "1735689600000000,1.0,1.0,1.0,1.0,1.0,1735689899999999,0,1,0,0,0"
        provider._async_client = MagicMock()
        provider._async_client.get = AsyncMock(
            return_value=MagicMock(status_code=200, content=_zip_csv(csv_content))
        )

        df = await provider._download_and_parse_zip_async("http://test.url/data.zip")

        assert df is not None
        assert df["timestamp"].to_list() == [datetime(2025, 1, 1, tzinfo=UTC)]


class TestFetchAndTransformData:
    """Tests for _fetch_and_transform_data method."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return BinancePublicProvider()

    def test_invalid_frequency_raises_error(self, provider):
        """Test invalid frequency raises ValueError."""
        with pytest.raises(ValueError, match="Unsupported frequency"):
            provider._fetch_and_transform_data("BTCUSDT", "2024-01-01", "2024-01-05", "invalid")

    def test_empty_data_returns_empty_dataframe(self, provider):
        """A symbol whose files all lie outside the range yields an empty canonical frame."""
        archive = FakeArchive()
        for month in _months(date(2017, 11, 1), date(2018, 11, 1)):
            archive.add_month("BCCUSDT", "1d", month)

        with patch.object(provider.session, "get", side_effect=archive.get):
            df = provider._fetch_and_transform_data("BCCUSDT", "2024-01-01", "2024-01-05", "daily")

        assert df.is_empty()
        assert df.schema == provider._create_empty_dataframe().schema
        assert archive.downloads == []


class TestArchiveListingPlan:
    """OHLCV fetches request only the files the bucket listing shows."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return BinancePublicProvider()

    @pytest.fixture
    def sui_archive(self):
        """Listed 2023-05-03; monthly files to 2023-08, daily files for the running month."""
        archive = FakeArchive()
        listed = datetime(2023, 5, 3, tzinfo=UTC)
        for month in _months(date(2023, 5, 1), date(2023, 8, 1)):
            archive.add_month(
                "SUIUSDT",
                "1d",
                month,
                first_bar=max(listed, datetime(month.year, month.month, 1, tzinfo=UTC)),
            )
        for day in range(1, 4):
            archive.add_day("SUIUSDT", "1d", date(2023, 9, day))
        return archive

    def test_long_range_costs_one_request_per_existing_file(self, provider, sui_archive):
        """A start years before listing adds listing requests, not probes of missing files."""
        with patch.object(provider.session, "get", side_effect=sui_archive.get):
            df = provider.fetch_ohlcv("SUIUSDT", "2017-08-01", "2023-09-03", "daily")

        assert len(df) == 29 + 30 + 31 + 31 + 3
        assert df["timestamp"].min() == datetime(2023, 5, 3, tzinfo=UTC)
        assert df["timestamp"].max() == datetime(2023, 9, 3, tzinfo=UTC)
        assert len(sui_archive.downloads) == 4 + 3
        assert sui_archive.missing() == []
        # Monthly folder, then the daily folder from each uncovered run's first day.
        assert [listing.get("start-after", "") for listing in sui_archive.listings] == [
            "",
            "data/spot/daily/klines/SUIUSDT/1d/SUIUSDT-1d-2017-08-01",
            "data/spot/daily/klines/SUIUSDT/1d/SUIUSDT-1d-2023-09-01",
        ]

    def test_range_before_first_file_downloads_nothing(self, provider, sui_archive):
        """A range wholly before listing returns an empty frame after listings only."""
        with patch.object(provider.session, "get", side_effect=sui_archive.get):
            df = provider.fetch_ohlcv("SUIUSDT", "2020-01-01", "2020-12-31", "daily")

        assert df.is_empty()
        assert sui_archive.downloads == []
        assert len(sui_archive.listings) == 2

    def test_months_missing_in_the_middle_are_skipped(self, provider):
        """FTTUSDT has no files from 2022-12 to 2023-08; the gap costs one listing request."""
        archive = FakeArchive()
        for month in [date(2022, 10, 1), date(2022, 11, 1), date(2023, 9, 1), date(2023, 10, 1)]:
            archive.add_month("FTTUSDT", "1h", month)

        with patch.object(provider.session, "get", side_effect=archive.get):
            df = provider.fetch_ohlcv("FTTUSDT", "2022-10-01", "2023-10-31", "hourly")

        assert len(df) == (31 + 30 + 30 + 31) * 24
        jumps = df.filter(pl.col("timestamp").diff() > pl.duration(hours=1))
        assert jumps["timestamp"].to_list() == [datetime(2023, 9, 1, tzinfo=UTC)]
        before_gap = df.filter(pl.col("timestamp") < datetime(2023, 1, 1, tzinfo=UTC))
        assert before_gap["timestamp"].max() == datetime(2022, 11, 30, 23, tzinfo=UTC)
        assert len(archive.downloads) == 4
        assert archive.missing() == []
        assert [listing.get("start-after", "") for listing in archive.listings] == [
            "",
            "data/spot/daily/klines/FTTUSDT/1h/FTTUSDT-1h-2022-12-01",
        ]

    def test_year_change_mixes_millisecond_and_microsecond_files(self, provider):
        """A December monthly file (ms) and January daily files (µs) join without a jump."""
        archive = FakeArchive()
        archive.add_month("BTCUSDT", "5m", date(2024, 12, 1))
        archive.add_day("BTCUSDT", "5m", date(2025, 1, 1))
        archive.add_day("BTCUSDT", "5m", date(2025, 1, 2))

        with patch.object(provider.session, "get", side_effect=archive.get):
            df = provider.fetch_ohlcv("BTCUSDT", "2024-12-30", "2025-01-02", "5minute")

        assert len(df) == 4 * 288
        assert df["timestamp"].min() == datetime(2024, 12, 30, tzinfo=UTC)
        assert df["timestamp"].max() == datetime(2025, 1, 2, 23, 55, tzinfo=UTC)
        assert df["timestamp"].diff().drop_nulls().unique().to_list() == [timedelta(minutes=5)]
        assert len(archive.downloads) == 3

    def test_futures_market_lists_the_usd_m_folders(self):
        """Futures files keep milliseconds after 2025 and live under data/futures/um."""
        provider = BinancePublicProvider(market="futures")
        archive = FakeArchive(market_root="data/futures/um")
        archive.add_month("BTCUSDT", "1h", date(2025, 1, 1))

        with patch.object(provider.session, "get", side_effect=archive.get):
            df = provider.fetch_ohlcv("BTCUSDT", "2025-01-01", "2025-01-31", "hourly")

        assert len(df) == 31 * 24
        assert df["timestamp"].min() == datetime(2025, 1, 1, tzinfo=UTC)
        assert archive.listings[0]["prefix"] == "data/futures/um/monthly/klines/BTCUSDT/1h/"

    def test_listing_pages_are_followed(self, provider):
        """Continuation tokens are followed until the listing is complete."""
        archive = FakeArchive(page_size=3)
        for month in _months(date(2024, 1, 1), date(2024, 4, 1)):
            archive.add_month("BTCUSDT", "1d", month)

        with patch.object(provider.session, "get", side_effect=archive.get):
            df = provider.fetch_ohlcv("BTCUSDT", "2024-01-01", "2024-04-30", "daily")

        assert len(df) == 31 + 29 + 31 + 30
        assert [listing.get("continuation-token") for listing in archive.listings] == [
            None,
            "3",
            "6",
        ]
        assert len(archive.downloads) == 4

    def test_symbol_without_any_file_raises_symbol_not_found(self, provider):
        """No kline file at all for the symbol is an unknown symbol."""
        archive = FakeArchive()

        with patch.object(provider.session, "get", side_effect=archive.get):
            with pytest.raises(SymbolNotFoundError):
                provider._fetch_and_transform_data("NOPEUSDT", "2024-01-01", "2024-01-05", "daily")

        assert archive.downloads == []

    def test_daily_files_before_the_range_prove_the_symbol_exists(self, provider):
        """A pair listed this month with no file in the range is empty, not unknown."""
        archive = FakeArchive()
        for day in range(10, 13):
            archive.add_day("NEWUSDT", "1d", date(2026, 11, day))

        with patch.object(provider.session, "get", side_effect=archive.get):
            df = provider._fetch_and_transform_data("NEWUSDT", "2026-11-20", "2026-11-25", "daily")

        assert df.is_empty()
        assert archive.downloads == []

    def test_listing_failure_raises_network_error_without_probing(self, provider):
        """A failed listing is a shared NetworkError; no file is guessed at."""
        forbidden = httpx.Response(
            403,
            text="AccessDenied",
            request=httpx.Request("GET", BinancePublicProvider.LISTING_URL),
        )

        with patch.object(provider.session, "get", return_value=forbidden) as mock_get:
            with pytest.raises(NetworkError, match="HTTP 403"):
                provider._fetch_and_transform_data("BTCUSDT", "2024-01-01", "2024-03-31", "daily")

        assert [call.args[0] for call in mock_get.call_args_list] == [
            BinancePublicProvider.LISTING_URL
        ]

    @pytest.mark.asyncio
    async def test_async_fetch_uses_the_same_plan(self, provider):
        """The async path plans from the listing and downloads the same files."""
        archive = FakeArchive()
        archive.add_month("BTCUSDT", "5m", date(2024, 12, 1))
        archive.add_day("BTCUSDT", "5m", date(2025, 1, 1))
        provider._async_client = MagicMock()
        provider._async_client.get = AsyncMock(side_effect=archive.get)

        with patch.object(provider.session, "get", side_effect=archive.get):
            df = await provider.fetch_ohlcv_async("BTCUSDT", "2024-12-31", "2025-01-01", "5minute")

        assert len(df) == 2 * 288
        assert df["timestamp"].diff().drop_nulls().unique().to_list() == [timedelta(minutes=5)]
        assert sorted(archive.downloads) == [
            "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/5m/BTCUSDT-5m-2025-01-01.zip",
            "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2024-12.zip",
        ]


class TestFetchMetrics:
    """Tests for fetch_metrics method."""

    @pytest.fixture
    def provider(self):
        """Create provider for futures market."""
        return BinancePublicProvider(market="futures")

    def test_empty_metrics_dataframe_schema(self, provider):
        """Test empty metrics DataFrame has correct schema."""
        df = provider._create_empty_metrics_dataframe()

        assert "timestamp" in df.columns
        assert "symbol" in df.columns
        assert "open_interest" in df.columns
        assert "open_interest_value" in df.columns

    def test_fetch_metrics_no_data_returns_empty(self, provider):
        """Test fetch_metrics with no data returns empty DataFrame."""
        with patch.object(provider, "_download_and_parse_metrics_zip", return_value=None):
            with patch.object(provider, "_acquire_rate_limit"):
                # Exception is caught internally, returns empty DataFrame
                df = provider.fetch_metrics("BTCUSDT", "2024-01-01", "2024-01-15")
                assert df.is_empty()

    def test_build_metrics_url(self, provider):
        """Test metrics URL construction."""
        date = datetime(2024, 1, 15, tzinfo=UTC)
        url = provider._build_metrics_url("BTCUSDT", date)

        expected = "https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2024-01-15.zip"
        assert url == expected


class TestFetchPremiumIndex:
    """Tests for premium index methods."""

    @pytest.fixture
    def provider(self):
        """Create provider for futures market."""
        return BinancePublicProvider(market="futures")

    def test_invalid_interval_raises_error(self, provider):
        """Test invalid interval raises DataValidationError."""
        with pytest.raises(DataValidationError, match="Invalid interval"):
            provider.fetch_premium_index("BTCUSDT", "2024-01-01", "2024-01-31", "invalid")

    def test_empty_premium_index_dataframe_schema(self, provider):
        """Test empty premium index DataFrame has correct schema."""
        df = provider._create_empty_premium_index_dataframe()

        assert "timestamp" in df.columns
        assert "symbol" in df.columns
        assert "premium_index_open" in df.columns
        assert "premium_index_close" in df.columns
        assert df.schema["timestamp"] == pl.Datetime("us", "UTC")

    def test_build_premium_index_url(self, provider):
        """Test premium index URL construction."""
        date = datetime(2024, 1, 15, tzinfo=UTC)
        url = provider._build_premium_index_url("BTCUSDT", "8h", date)

        expected = "https://data.binance.vision/data/futures/um/daily/premiumIndexKlines/BTCUSDT/8h/BTCUSDT-8h-2024-01-15.zip"
        assert url == expected

    def test_build_premium_index_monthly_url(self, provider):
        """Test premium index monthly URL construction."""
        url = provider._build_premium_index_monthly_url("BTCUSDT", "8h", 2024, 1)

        expected = "https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines/BTCUSDT/8h/BTCUSDT-8h-2024-01.zip"
        assert url == expected

    def test_fetch_premium_index_multi_empty_symbols_raises_error(self, provider):
        """Test fetch_premium_index_multi with empty symbols raises error."""
        with pytest.raises(DataValidationError, match="symbols list cannot be empty"):
            provider.fetch_premium_index_multi([], "2024-01-01", "2024-01-31")

    def test_fetch_premium_index_multi_returns_combined(self, provider):
        """Test fetch_premium_index_multi combines multiple symbols."""
        mock_df1 = pl.DataFrame(
            {
                "timestamp": [datetime(2024, 1, 1, tzinfo=UTC)],
                "symbol": ["BTCUSDT"],
                "premium_index_open": [0.001],
                "premium_index_high": [0.002],
                "premium_index_low": [0.0005],
                "premium_index_close": [0.0015],
            }
        )
        mock_df2 = pl.DataFrame(
            {
                "timestamp": [datetime(2024, 1, 1, tzinfo=UTC)],
                "symbol": ["ETHUSDT"],
                "premium_index_open": [0.002],
                "premium_index_high": [0.003],
                "premium_index_low": [0.001],
                "premium_index_close": [0.0025],
            }
        )

        with patch.object(provider, "fetch_premium_index") as mock_fetch:
            mock_fetch.side_effect = [mock_df1, mock_df2]
            df = provider.fetch_premium_index_multi(
                ["BTCUSDT", "ETHUSDT"], "2024-01-01", "2024-01-31"
            )

        assert len(df) == 2
        assert set(df["symbol"].to_list()) == {"BTCUSDT", "ETHUSDT"}


class TestFetchOhlcvMultiParallel:
    """Tests for parallel multi-symbol OHLCV fetch."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return BinancePublicProvider(market="futures")

    def test_fetch_ohlcv_multi_parallel_returns_combined(self, provider):
        """Test sync wrapper returns combined multi-symbol OHLCV data."""
        mock_df = pl.DataFrame(
            {
                "timestamp": [
                    datetime(2024, 1, 1, tzinfo=UTC),
                    datetime(2024, 1, 1, tzinfo=UTC),
                ],
                "symbol": ["BTCUSDT", "ETHUSDT"],
                "open": [42000.0, 2200.0],
                "high": [42500.0, 2250.0],
                "low": [41800.0, 2180.0],
                "close": [42300.0, 2225.0],
                "volume": [100.0, 200.0],
            }
        )

        with (
            patch.object(provider, "fetch_ohlcv_multi_async", new_callable=AsyncMock) as mock_fetch,
            patch.object(provider, "close_async", new_callable=AsyncMock) as mock_close,
        ):
            mock_fetch.return_value = mock_df
            df = provider.fetch_ohlcv_multi_parallel(
                ["BTCUSDT", "ETHUSDT"],
                "2024-01-01",
                "2024-01-31",
                frequency="hourly",
            )

        assert len(df) == 2
        assert set(df["symbol"].to_list()) == {"BTCUSDT", "ETHUSDT"}
        mock_fetch.assert_awaited_once()
        mock_close.assert_awaited_once()


class TestGetAvailableSymbols:
    """Tests for get_available_symbols method."""

    @pytest.fixture
    def archive(self):
        """Spot folders: dead pairs only monthly, a new pair only daily; two entries a page."""
        archive = FakeArchive(page_size=2)
        archive.add_month("BCCUSDT", "1d", date(2018, 1, 1))
        archive.add_month("BTCUSDT", "1d", date(2024, 1, 1))
        archive.add_month("ETHBTC", "1d", date(2024, 1, 1))
        archive.add_month("LUNAUSDT", "1d", date(2022, 5, 1))
        archive.add_day("BTCUSDT", "1d", date(2026, 11, 1))
        archive.add_day("NEWUSDT", "1d", date(2026, 11, 28))
        return archive

    def test_returns_every_folder_including_dead_pairs(self, archive):
        """Monthly and daily folder listings are merged across pages."""
        provider = BinancePublicProvider()

        with patch.object(provider.session, "get", side_effect=archive.get):
            symbols = provider.get_available_symbols()

        assert symbols == ["BCCUSDT", "BTCUSDT", "ETHBTC", "LUNAUSDT", "NEWUSDT"]
        assert [listing["prefix"] for listing in archive.listings] == [
            "data/spot/monthly/klines/",
            "data/spot/monthly/klines/",
            "data/spot/daily/klines/",
        ]

    def test_quote_filter(self, archive):
        """The quote filter keeps symbols ending in that quote currency."""
        provider = BinancePublicProvider()

        with patch.object(provider.session, "get", side_effect=archive.get):
            symbols = provider.get_available_symbols(quote="usdt")

        assert symbols == ["BCCUSDT", "BTCUSDT", "LUNAUSDT", "NEWUSDT"]

    def test_search_case_insensitive(self, archive):
        """Search matches substrings regardless of case."""
        provider = BinancePublicProvider()

        with patch.object(provider.session, "get", side_effect=archive.get):
            symbols = provider.get_available_symbols(search="btc")

        assert symbols == ["BTCUSDT", "ETHBTC"]

    def test_futures_market_lists_usd_m_folders(self):
        """The futures provider reads the USD-M folders."""
        provider = BinancePublicProvider(market="futures")
        archive = FakeArchive(market_root="data/futures/um")
        archive.add_month("SRMUSDT", "1h", date(2021, 1, 1))

        with patch.object(provider.session, "get", side_effect=archive.get):
            symbols = provider.get_available_symbols(quote="USDT")

        assert symbols == ["SRMUSDT"]
        assert archive.listings[0]["prefix"] == "data/futures/um/monthly/klines/"


class TestParseMetricsZip:
    """Tests for _download_and_parse_metrics_zip method."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return BinancePublicProvider(market="futures")

    def _create_mock_zip_response(self, csv_content: str) -> bytes:
        """Create mock ZIP response with CSV content."""
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("metrics.csv", csv_content)
        return zip_buffer.getvalue()

    def test_parse_metrics_with_header(self, provider):
        """Test parsing metrics ZIP file with header."""
        csv_content = """symbol,create_time,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio
BTCUSDT,2024-01-01 00:00:00,50000.0,2000000000.0,1.5,1.5,1.2,0.8"""

        zip_content = self._create_mock_zip_response(csv_content)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = zip_content

        with patch.object(provider.session, "get", return_value=mock_response):
            df = provider._download_and_parse_metrics_zip("http://test.url/metrics.zip")

        assert df is not None
        assert len(df) == 1
        assert "timestamp" in df.columns
        assert "open_interest" in df.columns

    def test_parse_metrics_404_returns_none(self, provider):
        """Test 404 response returns None."""
        mock_response = MagicMock()
        mock_response.status_code = 404

        with patch.object(provider.session, "get", return_value=mock_response):
            df = provider._download_and_parse_metrics_zip("http://test.url/notfound.zip")

        assert df is None


class TestParsePremiumIndexZip:
    """Tests for _download_and_parse_premium_index_zip method."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return BinancePublicProvider(market="futures")

    def _create_mock_zip_response(self, csv_content: str) -> bytes:
        """Create mock ZIP response with CSV content."""
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("premiumindex.csv", csv_content)
        return zip_buffer.getvalue()

    def test_parse_premium_index_without_header(self, provider):
        """Test parsing premium index ZIP without header."""
        csv_content = """1704067200000,0.001,0.002,0.0005,0.0015,0,1704067200999,0,0,0,0,0"""

        zip_content = self._create_mock_zip_response(csv_content)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = zip_content

        with patch.object(provider.session, "get", return_value=mock_response):
            df = provider._download_and_parse_premium_index_zip(
                "http://test.url/premium.zip", "BTCUSDT"
            )

        assert df is not None
        assert len(df) == 1
        assert "timestamp" in df.columns
        assert "symbol" in df.columns
        assert "premium_index_open" in df.columns
        assert df["symbol"][0] == "BTCUSDT"
        assert df["timestamp"].dtype == pl.Datetime("us", "UTC")
        assert df["timestamp"][0] == datetime(2024, 1, 1, tzinfo=UTC)

    @pytest.mark.asyncio
    async def test_parse_premium_index_async_preserves_canonical_dtype(self, provider):
        """Test the async parser returns the same timestamp dtype as the sync parser."""
        csv_content = """1704067200000,0.001,0.002,0.0005,0.0015,0,1704067200999,0,0,0,0,0"""
        mock_response = MagicMock(status_code=200)
        mock_response.content = self._create_mock_zip_response(csv_content)
        provider._async_client = MagicMock()
        provider._async_client.get = AsyncMock(return_value=mock_response)

        df = await provider._download_and_parse_premium_index_zip_async(
            "http://test.url/premium.zip", "BTCUSDT"
        )

        assert df is not None
        assert df["timestamp"].dtype == pl.Datetime("us", "UTC")
        assert df["timestamp"][0] == datetime(2024, 1, 1, tzinfo=UTC)

    def test_parse_premium_index_404_returns_none(self, provider):
        """Test 404 response returns None."""
        mock_response = MagicMock()
        mock_response.status_code = 404

        with patch.object(provider.session, "get", return_value=mock_response):
            df = provider._download_and_parse_premium_index_zip(
                "http://test.url/notfound.zip", "BTCUSDT"
            )

        assert df is None


class TestIntegration:
    """Integration tests for BinancePublicProvider."""

    def test_full_fetch_workflow_with_mocks(self):
        """Test complete fetch workflow against an in-memory archive."""
        provider = BinancePublicProvider()
        archive = FakeArchive()
        for day in range(1, 6):
            archive.add_day("BTCUSDT", "1d", date(2024, 1, day))

        with patch.object(provider.session, "get", side_effect=archive.get):
            df = provider.fetch_ohlcv("BTCUSDT", "2024-01-01", "2024-01-05", "daily")

        assert df.columns == ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
        assert len(df) == 5
        assert df["symbol"].unique().to_list() == ["BTCUSDT"]
