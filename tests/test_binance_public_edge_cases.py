"""Edge case tests for Binance Public Data provider.

These tests focus on error handling and edge cases that are
difficult to trigger with normal usage.
"""

import io
import re
import zipfile
from datetime import date
from unittest.mock import MagicMock, patch

import httpx
import pytest

from ml4t.data.core.exceptions import DataValidationError, NetworkError
from ml4t.data.providers.binance_public import BinancePublicProvider, _failure_reason
from tests.test_binance_public_provider import FakeArchive


class TestMarketValidation:
    """Tests for market parameter validation."""

    def test_spot_market_lowercase(self):
        """Test spot market is case insensitive."""
        provider = BinancePublicProvider(market="SPOT")
        assert provider.market == "spot"

    def test_futures_market_lowercase(self):
        """Test futures market is case insensitive."""
        provider = BinancePublicProvider(market="FUTURES")
        assert provider.market == "futures"

    def test_mixed_case_market(self):
        """Test mixed case market is normalized."""
        provider = BinancePublicProvider(market="FuTuReS")
        assert provider.market == "futures"


class TestSymbolNormalization:
    """Additional edge cases for symbol normalization."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return BinancePublicProvider()

    def test_already_has_btc_suffix(self, provider):
        """Test symbol with BTC suffix is unchanged."""
        assert provider._normalize_symbol("ETHBTC") == "ETHBTC"

    def test_already_has_eth_suffix(self, provider):
        """Test symbol with ETH suffix is unchanged."""
        assert provider._normalize_symbol("LINKETH") == "LINKETH"

    def test_already_has_bnb_suffix(self, provider):
        """Test symbol with BNB suffix is unchanged."""
        assert provider._normalize_symbol("SOLBNB") == "SOLBNB"

    def test_four_char_symbol_without_suffix(self, provider):
        """Test 4-char symbol without known suffix gets USDT."""
        assert provider._normalize_symbol("LINK") == "LINKUSDT"

    def test_long_symbol_without_suffix(self, provider):
        """Test long symbol without known suffix gets USDT."""
        assert provider._normalize_symbol("BANANA") == "BANANAUSDT"


class TestHttpErrorHandling:
    """Tests for HTTP error handling."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return BinancePublicProvider()

    def test_http_timeout_exception_propagates(self, provider):
        """Test HTTP timeout exception propagates."""
        with patch.object(provider.session, "get") as mock_get:
            mock_get.side_effect = httpx.TimeoutException("Timeout")

            # The method may propagate the exception
            with pytest.raises((httpx.TimeoutException, Exception)):
                provider._download_and_parse_zip("http://test.url/data.zip")

    def test_http_connection_error_propagates(self, provider):
        """Test connection error propagates."""
        with patch.object(provider.session, "get") as mock_get:
            mock_get.side_effect = httpx.ConnectError("Connection failed")

            # The method may propagate the exception
            with pytest.raises((httpx.ConnectError, Exception)):
                provider._download_and_parse_zip("http://test.url/data.zip")

    def test_http_500_error_propagates(self, provider):
        """Test 500 error propagates."""
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Server error", request=MagicMock(), response=mock_response
        )

        with patch.object(provider.session, "get", return_value=mock_response):
            # The method may propagate the exception
            with pytest.raises((httpx.HTTPStatusError, Exception)):
                provider._download_and_parse_zip("http://test.url/data.zip")


class TestZipParsing:
    """Tests for ZIP file parsing edge cases."""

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

    def test_corrupted_zip_raises(self, provider):
        """Test corrupted ZIP raises exception."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b"not a valid zip file"

        with patch.object(provider.session, "get", return_value=mock_response):
            # Corrupted ZIP should raise an exception
            with pytest.raises(Exception):
                provider._download_and_parse_zip("http://test.url/data.zip")

    def test_empty_csv_in_zip(self, provider):
        """Test empty CSV content raises exception."""
        zip_content = self._create_mock_zip_response("")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = zip_content

        with patch.object(provider.session, "get", return_value=mock_response):
            # Empty CSV should raise an exception (NoDataError)
            with pytest.raises(Exception):
                provider._download_and_parse_zip("http://test.url/data.zip")


class TestFetchMetricsEdgeCases:
    """Tests for fetch_metrics edge cases."""

    @pytest.fixture
    def provider(self):
        """Create futures provider instance."""
        return BinancePublicProvider(market="futures")

    def test_fetch_metrics_no_data_returns_empty(self, provider):
        """Test fetch_metrics with no data returns empty DataFrame."""
        with patch.object(provider, "_download_and_parse_metrics_zip", return_value=None):
            with patch.object(provider, "_acquire_rate_limit"):
                # Should return empty DataFrame when no data
                df = provider.fetch_metrics("BTCUSDT", "2024-01-01", "2024-01-15")
                assert df.is_empty()


class TestFetchPremiumIndexEdgeCases:
    """Tests for fetch_premium_index edge cases."""

    @pytest.fixture
    def provider(self):
        """Create futures provider instance."""
        return BinancePublicProvider(market="futures")

    def test_premium_index_invalid_interval_raises(self, provider):
        """Test fetch_premium_index with invalid interval raises error."""
        with pytest.raises(DataValidationError, match="Invalid interval"):
            provider.fetch_premium_index("BTCUSDT", "2024-01-01", "2024-01-31", "invalid")


class TestDateRangeHandling:
    """Tests for date range handling."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return BinancePublicProvider()

    def test_single_day_in_running_month_reads_its_daily_file(self, provider):
        """A day of a month without a monthly file is read from its daily file alone."""
        archive = FakeArchive()
        archive.add_month("BTCUSDT", "1d", date(2026, 10, 1))
        for day in range(1, 4):
            archive.add_day("BTCUSDT", "1d", date(2026, 11, day))

        with patch.object(provider.session, "get", side_effect=archive.get):
            df = provider._fetch_and_transform_data("BTCUSDT", "2026-11-02", "2026-11-02", "daily")

        assert len(df) == 1
        assert archive.downloads == [
            "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1d/BTCUSDT-1d-2026-11-02.zip"
        ]

    def test_malformed_listing_raises_validation_error(self, provider):
        """A listing body that is not XML is reported, not read as an empty archive."""
        garbage = httpx.Response(
            200, text="<html>", request=httpx.Request("GET", BinancePublicProvider.LISTING_URL)
        )

        with patch.object(provider.session, "get", return_value=garbage):
            with pytest.raises(DataValidationError, match="Malformed archive listing"):
                provider._fetch_and_transform_data("BTCUSDT", "2024-01-01", "2024-01-02", "daily")


class TestGetAvailableSymbolsEdgeCases:
    """Tests for get_available_symbols edge cases."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return BinancePublicProvider()

    @pytest.fixture
    def archive(self):
        """Spot archive with three symbol folders."""
        archive = FakeArchive()
        for symbol in ("BTCUSDT", "ETHBTC", "BTCBUSD"):
            archive.add_month(symbol, "1d", date(2024, 1, 1))
        return archive

    def test_search_partial_match(self, provider, archive):
        """Test partial match search."""
        with patch.object(provider.session, "get", side_effect=archive.get):
            symbols = provider.get_available_symbols(search="USD")

        assert symbols == ["BTCBUSD", "BTCUSDT"]

    def test_search_empty_string(self, provider, archive):
        """Test empty search returns all."""
        with patch.object(provider.session, "get", side_effect=archive.get):
            symbols = provider.get_available_symbols(search="")

        assert symbols == ["BTCBUSD", "BTCUSDT", "ETHBTC"]

    def test_search_special_chars(self, provider, archive):
        """Test search with special characters."""
        with patch.object(provider.session, "get", side_effect=archive.get):
            symbols = provider.get_available_symbols(search="$%^")

        assert symbols == []

    def test_quote_and_search_combine(self, provider, archive):
        """Quote suffix and search substring filters both apply."""
        with patch.object(provider.session, "get", side_effect=archive.get):
            symbols = provider.get_available_symbols(search="btc", quote="BUSD")

        assert symbols == ["BTCBUSD"]


class TestSessionConfiguration:
    """Tests for HTTP session configuration."""

    def test_custom_timeout(self):
        """Test custom timeout is applied."""
        provider = BinancePublicProvider(timeout=120.0)
        assert provider.timeout == 120.0

    def test_session_has_follow_redirects(self):
        """Test session is configured to follow redirects."""
        provider = BinancePublicProvider()
        assert provider.session.follow_redirects is True

    def test_default_rate_limit(self):
        """Test default rate limit is set."""
        assert BinancePublicProvider.DEFAULT_RATE_LIMIT == (1000, 60.0)


class TestAsyncDownloadFailuresAreLegible:
    """An async download failure must say which day failed and why.

    `str(exc)` is empty for an exception raised with no arguments, and the async
    daily path logged nothing else. Run 33988501549 of the book repository's
    reader-install job emitted 569 lines reading `Failed to download:` - no symbol,
    no date, no reason - which is what turned a five-symbol Binance outage into an
    undiagnosable failure of a whole seven-dataset job.
    """

    def test_an_argumentless_exception_still_names_its_type(self) -> None:
        class Unexplained(Exception):
            pass

        assert _failure_reason(Unexplained()) == "Unexplained"

    def test_a_message_is_kept_alongside_the_type(self) -> None:
        assert _failure_reason(ValueError("HTTP 404")) == "ValueError: HTTP 404"

    def test_a_whitespace_only_message_does_not_produce_a_dangling_colon(self) -> None:
        assert _failure_reason(RuntimeError("   ")) == "RuntimeError"

    def test_the_async_download_path_logs_the_file_and_the_reason(self, capsys) -> None:
        """The regression: a bare exception used to render as `Failed to download:`."""
        import asyncio

        provider = BinancePublicProvider()

        async def explode(url: str):
            raise TimeoutError

        urls = [provider._build_monthly_url("BTCUSDT", "1h", 2024, 1)]
        with patch.object(provider, "_download_and_parse_zip_async", side_effect=explode):
            with pytest.raises(NetworkError, match="BTCUSDT-1h-2024-01.zip: TimeoutError"):
                asyncio.run(provider._download_files_async("BTCUSDT", urls))

        # structlog's console renderer colours the fields, so drop the escapes first.
        rendered = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
        assert "Failed to download" in rendered
        assert "file=BTCUSDT-1h-2024-01.zip" in rendered
        assert "symbol=BTCUSDT" in rendered
        assert "reason=TimeoutError" in rendered
        # The defect: a subject-less, reason-less line.
        assert "Failed to download:" not in rendered


class TestPlannedFileThatCannotBeDownloaded:
    """The listing showed the file: losing it silently would store a symbol with a hole."""

    @pytest.fixture(autouse=True)
    def _no_retry_sleep(self):
        with patch.object(BinancePublicProvider._download_file.retry, "sleep", MagicMock()):
            yield

    def test_a_lasting_failure_fails_the_call_after_the_shared_retries(self) -> None:
        provider = BinancePublicProvider()
        urls = [provider._build_monthly_url("BTCUSDT", "1h", 2024, 1)]
        timeout = httpx.ReadTimeout("The read operation timed out")

        with patch.object(provider, "_download_and_parse_zip", side_effect=timeout) as download:
            with pytest.raises(NetworkError, match="BTCUSDT-1h-2024-01.zip: ReadTimeout"):
                provider._download_files("BTCUSDT", urls)

        assert download.call_count == 3

    def test_a_passing_failure_is_retried_and_the_file_kept(self) -> None:
        import polars as pl

        provider = BinancePublicProvider()
        urls = [provider._build_monthly_url("BTCUSDT", "1h", 2024, 1)]
        bars = pl.DataFrame({"open_time": [1704067200000]})
        answers = [httpx.ReadTimeout("The read operation timed out"), bars]

        with patch.object(provider, "_download_and_parse_zip", side_effect=answers):
            frames = provider._download_files("BTCUSDT", urls)

        assert len(frames) == 1
