"""Tests for EODHD provider module."""

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest

from ml4t.data.core.exceptions import (
    AuthenticationError,
    DataNotAvailableError,
    DataValidationError,
    NetworkError,
    ProviderError,
    RateLimitError,
)
from ml4t.data.providers.eodhd import EODHDProvider


class TestEODHDProviderInit:
    """Tests for provider initialization."""

    def test_init_with_api_key(self):
        """Test initialization with API key."""
        provider = EODHDProvider(api_key="test_key")

        assert provider.name == "eodhd"
        assert provider.api_key == "test_key"
        assert provider.default_exchange == "US"
        assert provider.base_url == "https://eodhd.com/api"

    def test_init_with_env_api_key(self):
        """Test initialization with API key from environment."""
        with patch.dict("os.environ", {"EODHD_API_KEY": "env_key"}):
            provider = EODHDProvider()

            assert provider.api_key == "env_key"

    def test_init_without_api_key_raises_error(self):
        """Test initialization without API key raises AuthenticationError."""
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(AuthenticationError, match="API key required"):
                EODHDProvider()

    def test_init_custom_exchange(self):
        """Test initialization with custom exchange."""
        provider = EODHDProvider(api_key="test_key", exchange="LSE")

        assert provider.default_exchange == "LSE"

    def test_init_custom_rate_limit(self):
        """Test initialization with custom rate limit."""
        provider = EODHDProvider(api_key="test_key", rate_limit=(10, 60.0))

        # Provider should be initialized successfully
        assert provider is not None


class TestNameProperty:
    """Tests for name property."""

    def test_name_returns_eodhd(self):
        """Test name property returns correct value."""
        provider = EODHDProvider(api_key="test_key")
        assert provider.name == "eodhd"


class TestFrequencyMap:
    """Tests for FREQUENCY_MAP constant."""

    def test_frequency_map_contains_daily(self):
        """Test FREQUENCY_MAP contains daily variations."""
        assert "daily" in EODHDProvider.FREQUENCY_MAP
        assert "1d" in EODHDProvider.FREQUENCY_MAP
        assert "day" in EODHDProvider.FREQUENCY_MAP

    def test_frequency_map_contains_weekly(self):
        """Test FREQUENCY_MAP contains weekly variations."""
        assert "weekly" in EODHDProvider.FREQUENCY_MAP
        assert "1w" in EODHDProvider.FREQUENCY_MAP
        assert "week" in EODHDProvider.FREQUENCY_MAP

    def test_frequency_map_contains_monthly(self):
        """Test FREQUENCY_MAP contains monthly variations."""
        assert "monthly" in EODHDProvider.FREQUENCY_MAP
        assert "1M" in EODHDProvider.FREQUENCY_MAP
        assert "month" in EODHDProvider.FREQUENCY_MAP

    def test_frequency_map_values(self):
        """Test FREQUENCY_MAP values are correct codes."""
        assert EODHDProvider.FREQUENCY_MAP["daily"] == "d"
        assert EODHDProvider.FREQUENCY_MAP["weekly"] == "w"
        assert EODHDProvider.FREQUENCY_MAP["monthly"] == "m"


class TestDefaultRateLimit:
    """Tests for DEFAULT_RATE_LIMIT constant."""

    def test_default_rate_limit_value(self):
        """Test DEFAULT_RATE_LIMIT has expected value."""
        assert EODHDProvider.DEFAULT_RATE_LIMIT == (10, 1.0)


class TestFetchRawData:
    """Tests for _fetch_raw_data method."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return EODHDProvider(api_key="test_key")

    def test_fetch_raw_data_success(self, provider):
        """Test successful raw data fetch."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {
                "date": "2024-01-01",
                "open": 170.0,
                "high": 172.0,
                "low": 169.0,
                "adjusted_close": 171.0,
                "volume": 1000000,
            },
        ]

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                data = provider._fetch_raw_data("AAPL", "2024-01-01", "2024-01-02", "daily")

        assert len(data) == 1

    def test_fetch_raw_data_invalid_frequency(self, provider):
        """Test invalid frequency raises DataValidationError."""
        with pytest.raises(DataValidationError, match="Unsupported frequency"):
            provider._fetch_raw_data("AAPL", "2024-01-01", "2024-01-02", "invalid")

    def test_fetch_raw_data_rate_limit(self, provider):
        """Test 429 raises RateLimitError."""
        mock_response = MagicMock()
        mock_response.status_code = 429

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                with pytest.raises(RateLimitError):
                    provider._fetch_raw_data("AAPL", "2024-01-01", "2024-01-02", "daily")

    def test_fetch_raw_data_auth_error_401(self, provider):
        """Test 401 raises AuthenticationError."""
        mock_response = MagicMock()
        mock_response.status_code = 401

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                with pytest.raises(AuthenticationError):
                    provider._fetch_raw_data("AAPL", "2024-01-01", "2024-01-02", "daily")

    def test_fetch_raw_data_auth_error_403(self, provider):
        """Test 403 raises AuthenticationError."""
        mock_response = MagicMock()
        mock_response.status_code = 403

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                with pytest.raises(AuthenticationError):
                    provider._fetch_raw_data("AAPL", "2024-01-01", "2024-01-02", "daily")

    def test_fetch_raw_data_not_found(self, provider):
        """Test 404 raises DataNotAvailableError."""
        mock_response = MagicMock()
        mock_response.status_code = 404

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                with pytest.raises(DataNotAvailableError):
                    provider._fetch_raw_data("AAPL", "2024-01-01", "2024-01-02", "daily")

    def test_fetch_raw_data_other_http_error(self, provider):
        """Test other HTTP errors raise NetworkError."""
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                with pytest.raises(NetworkError):
                    provider._fetch_raw_data("AAPL", "2024-01-01", "2024-01-02", "daily")

    def test_fetch_raw_data_json_parse_error(self, provider):
        """Test JSON parse error raises NetworkError."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.side_effect = ValueError("Invalid JSON")

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                with pytest.raises(NetworkError, match="Failed to parse JSON"):
                    provider._fetch_raw_data("AAPL", "2024-01-01", "2024-01-02", "daily")

    def test_fetch_raw_data_empty_response(self, provider):
        """Test empty response raises DataNotAvailableError."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = []

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                with pytest.raises(DataNotAvailableError):
                    provider._fetch_raw_data("AAPL", "2024-01-01", "2024-01-02", "daily")

    def test_fetch_raw_data_api_errors_dict(self, provider):
        """Test API errors in response raise ProviderError."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"errors": "Something went wrong"}

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                with pytest.raises(ProviderError, match="API error"):
                    provider._fetch_raw_data("AAPL", "2024-01-01", "2024-01-02", "daily")

    def test_fetch_raw_data_tier_warning(self, provider):
        """Test tier limitation warning raises DataNotAvailableError."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [{"warning": "Free tier limitation"}]

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                with pytest.raises(DataNotAvailableError):
                    provider._fetch_raw_data("AAPL", "2020-01-01", "2020-01-31", "daily")

    def test_fetch_raw_data_symbol_with_exchange(self, provider):
        """Test symbol with exchange is preserved."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {
                "date": "2024-01-01",
                "open": 170.0,
                "high": 172.0,
                "low": 169.0,
                "adjusted_close": 171.0,
                "volume": 1000000,
            },
        ]

        with patch.object(provider.session, "get", return_value=mock_response) as mock_get:
            with patch.object(provider.rate_limiter, "acquire"):
                provider._fetch_raw_data("AAPL.US", "2024-01-01", "2024-01-02", "daily")

        # Verify symbol format in URL
        call_args = mock_get.call_args
        assert "AAPL.US" in call_args[0][0]

    def test_fetch_raw_data_custom_exchange(self, provider):
        """Test custom exchange is used."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {
                "date": "2024-01-01",
                "open": 100.0,
                "high": 102.0,
                "low": 99.0,
                "adjusted_close": 101.0,
                "volume": 500000,
            },
        ]

        with patch.object(provider.session, "get", return_value=mock_response) as mock_get:
            with patch.object(provider.rate_limiter, "acquire"):
                provider._fetch_raw_data("VOD", "2024-01-01", "2024-01-02", "daily", exchange="LSE")

        # Verify symbol format in URL
        call_args = mock_get.call_args
        assert "VOD.LSE" in call_args[0][0]


class TestTransformData:
    """Tests for _transform_data method."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return EODHDProvider(api_key="test_key")

    def test_transform_data_success(self, provider):
        """Test successful data transformation."""
        raw_data = [
            {
                "date": "2024-01-01",
                "open": 170.0,
                "high": 172.0,
                "low": 169.0,
                "close": 170.5,
                "adjusted_close": 171.0,
                "volume": 1000000,
            },
            {
                "date": "2024-01-02",
                "open": 171.0,
                "high": 173.0,
                "low": 170.0,
                "close": 171.5,
                "adjusted_close": 172.0,
                "volume": 1100000,
            },
        ]

        df = provider._transform_data(raw_data, "AAPL")

        assert len(df) == 2
        assert "timestamp" in df.columns
        assert "symbol" in df.columns
        assert "open" in df.columns
        assert "high" in df.columns
        assert "low" in df.columns
        assert "close" in df.columns
        assert "volume" in df.columns
        assert df["symbol"][0] == "AAPL"
        assert str(df.schema["timestamp"]) == "Datetime(time_unit='us', time_zone='UTC')"
        adjustment = 171.0 / 170.5
        assert df["open"][0] == pytest.approx(170.0 * adjustment)
        assert df["high"][0] == pytest.approx(172.0 * adjustment)
        assert df["low"][0] == pytest.approx(169.0 * adjustment)
        assert df["close"][0] == pytest.approx(171.0)

    def test_transform_data_empty(self, provider):
        """Test empty data returns empty DataFrame."""
        result = provider._transform_data([], "AAPL")
        assert result.is_empty()
        assert "timestamp" in result.columns

    def test_transform_data_uses_adjusted_close(self, provider):
        """Test the adjusted-close factor is applied to every price column."""
        raw_data = [
            {
                "date": "2024-01-01",
                "open": 170.0,
                "high": 172.0,
                "low": 169.0,
                "close": 170.5,
                "adjusted_close": 171.0,
                "volume": 1000000,
            },
        ]

        df = provider._transform_data(raw_data, "AAPL")

        adjustment = 171.0 / 170.5
        assert df["open"][0] == pytest.approx(170.0 * adjustment)
        assert df["high"][0] == pytest.approx(172.0 * adjustment)
        assert df["low"][0] == pytest.approx(169.0 * adjustment)
        assert df["close"][0] == pytest.approx(171.0)

    def test_transform_data_sorts_by_timestamp(self, provider):
        """Test data is sorted by timestamp."""
        raw_data = [
            {
                "date": "2024-01-02",
                "open": 171.0,
                "high": 173.0,
                "low": 170.0,
                "adjusted_close": 172.0,
                "volume": 1100000,
            },
            {
                "date": "2024-01-01",
                "open": 170.0,
                "high": 172.0,
                "low": 169.0,
                "adjusted_close": 171.0,
                "volume": 1000000,
            },
        ]

        df = provider._transform_data(raw_data, "AAPL")

        # First row should have earlier date
        assert df["timestamp"][0] < df["timestamp"][1]

    def test_transform_data_uppercase_symbol(self, provider):
        """Test symbol is uppercased."""
        raw_data = [
            {
                "date": "2024-01-01",
                "open": 170.0,
                "high": 172.0,
                "low": 169.0,
                "adjusted_close": 171.0,
                "volume": 1000000,
            },
        ]

        df = provider._transform_data(raw_data, "aapl")

        assert df["symbol"][0] == "AAPL"


class TestFetchOhlcv:
    """Tests for fetch_ohlcv method."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return EODHDProvider(api_key="test_key")

    def test_fetch_ohlcv_success(self, provider):
        """Test successful OHLCV fetch."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {
                "date": "2024-01-01",
                "open": 170.0,
                "high": 172.0,
                "low": 169.0,
                "adjusted_close": 171.0,
                "volume": 1000000,
            },
        ]

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                df = provider.fetch_ohlcv("AAPL", "2024-01-01", "2024-01-02", "daily")

        assert len(df) == 1
        assert df["symbol"][0] == "AAPL"

    def test_fetch_ohlcv_custom_exchange(self, provider):
        """Test OHLCV fetch with custom exchange."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {
                "date": "2024-01-01",
                "open": 100.0,
                "high": 102.0,
                "low": 99.0,
                "adjusted_close": 101.0,
                "volume": 500000,
            },
        ]

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                df = provider.fetch_ohlcv(
                    "VOD", "2024-01-01", "2024-01-02", "daily", exchange="LSE"
                )

        assert len(df) == 1

    def test_fetch_ohlcv_symbol_with_exchange(self, provider):
        """Test OHLCV fetch with symbol containing exchange."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {
                "date": "2024-01-01",
                "open": 170.0,
                "high": 172.0,
                "low": 169.0,
                "adjusted_close": 171.0,
                "volume": 1000000,
            },
        ]

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                df = provider.fetch_ohlcv("AAPL.US", "2024-01-01", "2024-01-02")

        assert len(df) == 1


class TestClose:
    """Tests for close method."""

    def test_close_closes_session(self):
        """Test close method closes the session."""
        provider = EODHDProvider(api_key="test_key")

        mock_session = MagicMock()
        provider.session = mock_session

        provider.close()

        mock_session.close.assert_called_once()


class TestIntegration:
    """Integration tests for EODHDProvider."""

    def test_full_fetch_workflow_with_mocks(self):
        """Test complete fetch workflow with mocked responses."""
        provider = EODHDProvider(api_key="test_key")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {
                "date": "2024-01-01",
                "open": 170.0,
                "high": 172.0,
                "low": 169.0,
                "adjusted_close": 171.0,
                "volume": 1000000,
            },
            {
                "date": "2024-01-02",
                "open": 171.0,
                "high": 173.0,
                "low": 170.0,
                "adjusted_close": 172.0,
                "volume": 1100000,
            },
        ]

        with patch.object(provider.session, "get", return_value=mock_response):
            with patch.object(provider.rate_limiter, "acquire"):
                df = provider.fetch_ohlcv("AAPL", "2024-01-01", "2024-01-05", "daily")

        assert len(df) == 2
        assert "timestamp" in df.columns
        assert "close" in df.columns
        assert "symbol" in df.columns
        assert df["symbol"][0] == "AAPL"


class TestIntraday:
    """Tests for minute, 5-minute and hourly bars from the intraday endpoint."""

    @pytest.fixture
    def provider(self):
        """Create provider instance."""
        return EODHDProvider(api_key="test_key")

    @staticmethod
    def _response(rows, status_code=200):
        response = MagicMock()
        response.status_code = status_code
        response.json.return_value = rows
        return response

    @staticmethod
    def _bar(timestamp, close=10.0):
        return {
            "timestamp": timestamp,
            "gmtoffset": 0,
            "datetime": "unused",
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": 100,
        }

    def _windows(self, provider, start, end, frequency):
        """Fetch a range answered with one bar per request; return the frame and the requests."""

        def answer(*_args, **kwargs):
            return self._response([self._bar(kwargs["params"]["from"])])

        with patch.object(provider.session, "get", side_effect=answer) as mock_get:
            with patch.object(provider.rate_limiter, "acquire"):
                df = provider.fetch_ohlcv("SAP.XETRA", start, end, frequency)
        return df, mock_get.call_args_list

    def test_five_minute_range_is_requested_in_windows_of_under_600_days(self, provider):
        """A long range becomes adjoining requests, each within the endpoint's limit."""
        df, calls = self._windows(provider, "2020-10-01", "2024-01-31", "5minute")

        windows = [(call.kwargs["params"]["from"], call.kwargs["params"]["to"]) for call in calls]
        assert len(windows) == 3
        assert windows[0][0] == 1_601_510_400  # 2020-10-01 00:00:00 UTC
        assert windows[-1][1] == 1_706_745_599  # 2024-01-31 23:59:59 UTC
        assert all(last - first < 600 * 86_400 for first, last in windows)
        assert all(later[0] == earlier[1] + 1 for earlier, later in zip(windows, windows[1:]))
        assert all(call.args[0].endswith("/intraday/SAP.XETRA") for call in calls)
        assert {call.kwargs["params"]["interval"] for call in calls} == {"5m"}
        assert len(df) == 3

    @pytest.mark.parametrize(
        ("frequency", "interval", "requests"),
        [("hourly", "1h", 1), ("minute", "1m", 4)],
    )
    def test_frequency_sets_the_interval_and_its_window(
        self, provider, frequency, interval, requests
    ):
        """A year is one hourly request and four 1-minute requests of 120 days."""
        _, calls = self._windows(provider, "2023-01-01", "2023-12-31", frequency)

        assert len(calls) == requests
        assert {call.kwargs["params"]["interval"] for call in calls} == {interval}

    def test_bars_keep_raw_prices_at_their_utc_start_and_padding_is_dropped(self, provider):
        """Rows arrive unordered, with integer prices and null rows for bars without a trade."""
        rows = [
            self._bar(1_700_058_900, close=11.0),
            {
                "timestamp": 1_700_058_600,
                "gmtoffset": 0,
                "datetime": "2023-11-15 14:30:00",
                "open": 187,
                "high": 188.7,
                "low": 187,
                "close": 188.15,
                "volume": 11861855,
            },
            dict.fromkeys(("open", "high", "low", "close", "volume"), None)
            | {"timestamp": 1_700_059_200, "gmtoffset": 0, "datetime": "2023-11-15 14:40:00"},
        ]

        with patch.object(provider.session, "get", return_value=self._response(rows)):
            with patch.object(provider.rate_limiter, "acquire"):
                df = provider.fetch_ohlcv("aapl.us", "2023-11-15", "2023-11-15", "5m")

        assert df.columns == ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
        assert str(df.schema["timestamp"]) == "Datetime(time_unit='us', time_zone='UTC')"
        assert df["timestamp"].to_list() == [
            datetime(2023, 11, 15, 14, 30, tzinfo=UTC),
            datetime(2023, 11, 15, 14, 35, tzinfo=UTC),
        ]
        assert df["symbol"].unique().to_list() == ["AAPL.US"]
        assert df["open"].to_list() == [187.0, 11.0]
        assert df["close"].to_list() == [188.15, 11.0]
        assert df["volume"].to_list() == [11861855.0, 100.0]

    def test_range_without_a_bar_returns_an_empty_frame(self, provider):
        """An update of a delisted symbol finds no bars; that is an answer, not a failure."""
        with patch.object(provider.session, "get", return_value=self._response([])) as mock_get:
            with patch.object(provider.rate_limiter, "acquire"):
                df = provider.fetch_ohlcv("AAPL.US", "2019-01-01", "2020-08-01", "5m")

        assert df.is_empty()
        assert df.columns == ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
        assert mock_get.call_count == 1

    def test_spent_daily_quota_fails_once_and_says_why(self, provider):
        """HTTP 402 lasts until midnight GMT, so it is not retried."""
        refusal = self._response([], status_code=402)

        with patch.object(provider.session, "get", return_value=refusal) as mock_get:
            with patch.object(provider.rate_limiter, "acquire"):
                with pytest.raises(NetworkError, match="Daily API call limit"):
                    provider.fetch_ohlcv("AAPL.US", "2024-01-01", "2024-01-31", "5m")

        assert mock_get.call_count == 1

    @pytest.mark.asyncio
    async def test_async_fetch_returns_intraday_bars(self, provider):
        """The async entry point serves intraday frequencies too."""
        response = self._response([self._bar(1_700_058_600)])

        with patch.object(provider.session, "get", return_value=response):
            with patch.object(provider.rate_limiter, "acquire"):
                df = await provider.fetch_ohlcv_async("AAPL.US", "2023-11-15", "2023-11-15", "5m")

        assert df["timestamp"].to_list() == [datetime(2023, 11, 15, 14, 30, tzinfo=UTC)]
