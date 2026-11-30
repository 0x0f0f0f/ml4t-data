"""EODHD provider for authenticated equity market data.

Account plans determine endpoint access, request quotas, and historical depth. Symbols use the
``SYMBOL.EXCHANGE`` format. Daily, weekly and monthly bars come from the end-of-day endpoint,
adjusted for splits and dividends; 1-minute, 5-minute and hourly bars come from the intraday
endpoint, raw.
"""

import asyncio
import os
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar

import httpx
import polars as pl
import structlog

from ml4t.data.core.exceptions import (
    AuthenticationError,
    DataNotAvailableError,
    DataValidationError,
    NetworkError,
    ProviderError,
    RateLimitError,
)
from ml4t.data.providers.base import BaseProvider
from ml4t.data.providers.fundamentals import (
    PeriodType,
    StatementType,
    normalize_period_type,
    normalize_statement_type,
    numeric_mapping_to_metric_rows,
    records_to_financials_rows,
    rows_to_company_metrics_frame,
    rows_to_financials_frame,
    sequence_or_mapping_values,
)
from ml4t.data.providers.mixins import AsyncSessionMixin

logger = structlog.get_logger()


class EODHDProvider(AsyncSessionMixin, BaseProvider):
    """Fetch equity OHLCV and fundamentals data from EODHD.

    ``DEFAULT_RATE_LIMIT`` is a conservative client pacing value. Account quotas still apply.
    """

    # A full intraday window can take over 20 seconds to arrive.
    DEFAULT_TIMEOUT: ClassVar[float] = 120.0

    # Conservative client-side request pace; account quotas still apply.
    DEFAULT_RATE_LIMIT: ClassVar[tuple[int, float]] = (10, 1.0)

    # Map frequency to EODHD period codes
    FREQUENCY_MAP: ClassVar[dict[str, str]] = {
        "daily": "d",
        "1d": "d",
        "day": "d",
        "weekly": "w",
        "1w": "w",
        "week": "w",
        "monthly": "m",
        "1M": "m",
        "month": "m",
    }

    # Intraday endpoint: interval code per frequency, and the longest range in days one
    # request may span. "1m" is one minute here; monthly bars are "monthly" or "month".
    INTRADAY_INTERVALS: ClassVar[dict[str, str]] = {
        "minute": "1m",
        "1m": "1m",
        "1minute": "1m",
        "5minute": "5m",
        "5m": "5m",
        "hourly": "1h",
        "hour": "1h",
        "1h": "1h",
        "1hour": "1h",
    }
    INTRADAY_MAX_DAYS: ClassVar[dict[str, int]] = {"1m": 120, "5m": 600, "1h": 7200}

    FINANCIAL_STATEMENT_SECTION_MAP: ClassVar[dict[StatementType, str]] = {
        "income": "Income_Statement",
        "balance": "Balance_Sheet",
        "cashflow": "Cash_Flow",
    }

    FINANCIAL_PERIOD_SECTION_MAP: ClassVar[dict[PeriodType, str]] = {
        "annual": "yearly",
        "quarterly": "quarterly",
    }

    def __init__(
        self,
        api_key: str | None = None,
        exchange: str = "US",
        rate_limit: tuple[int, float] | None = None,
    ):
        """Initialize EODHD provider.

        Args:
            api_key: EODHD API key (or set EODHD_API_KEY env var)
            exchange: Default exchange code (e.g., "US", "LSE", "FRA")
            rate_limit: Optional custom rate limit (calls, period_seconds)

        Raises:
            AuthenticationError: If API key is not provided
        """
        self.api_key = api_key or os.getenv("EODHD_API_KEY")
        if not self.api_key:
            raise AuthenticationError(
                provider="eodhd",
                message="EODHD API key required. Set EODHD_API_KEY "
                "environment variable or pass api_key parameter. "
                "Get free key at: https://eodhd.com/register",
            )

        self.base_url = "https://eodhd.com/api"
        self.default_exchange = exchange

        super().__init__(rate_limit=rate_limit or self.DEFAULT_RATE_LIMIT)

        self.logger.info(
            "Initialized EODHD provider",
            default_exchange=exchange,
        )

    @property
    def name(self) -> str:
        """Return provider name."""
        return "eodhd"

    def _fetch_raw_data(
        self,
        symbol: str,
        start: str,
        end: str,
        frequency: str = "daily",
        exchange: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch raw data from EODHD API."""
        exchange_code = exchange or self.default_exchange

        interval = self.INTRADAY_INTERVALS.get(frequency.lower())
        if interval:
            return self._fetch_intraday(
                self._format_symbol(symbol, exchange_code), start, end, interval
            )

        # Map frequency to EODHD period
        period = self.FREQUENCY_MAP.get(frequency.lower())
        if not period:
            raise DataValidationError(
                provider="eodhd",
                message=f"Unsupported frequency '{frequency}'. "
                f"Supported: {[*self.FREQUENCY_MAP, *self.INTRADAY_INTERVALS]}",
                field="frequency",
                value=frequency,
            )

        # Format symbol with exchange: AAPL.US
        if "." in symbol:
            formatted_symbol = symbol.upper()
        else:
            formatted_symbol = f"{symbol.upper()}.{exchange_code.upper()}"

        # Build request
        endpoint = f"{self.base_url}/eod/{formatted_symbol}"
        params = {
            "api_token": self.api_key,
            "fmt": "json",
            "period": period,
            "from": start,
            "to": end,
        }

        try:
            self.rate_limiter.acquire(blocking=True)
            response = self.session.get(endpoint, params=params)

            # Check for errors
            if response.status_code == 429:
                raise RateLimitError(provider="eodhd", retry_after=180.0)
            if response.status_code in [401, 403]:
                raise AuthenticationError(
                    provider="eodhd", message="Invalid API key or unauthorized access"
                )
            if response.status_code == 404:
                raise DataNotAvailableError(
                    provider="eodhd", symbol=formatted_symbol, start=start, end=end
                )
            if response.status_code != 200:
                raise NetworkError(
                    provider="eodhd", message=f"HTTP {response.status_code}: {response.text}"
                )

            # Parse JSON
            try:
                data = response.json()
            except Exception as err:
                raise NetworkError(
                    provider="eodhd", message="Failed to parse JSON response"
                ) from err

            # Check if data is empty
            if not data:
                raise DataNotAvailableError(provider="eodhd", symbol=formatted_symbol)

            # Check for API-level errors
            if isinstance(data, dict) and "errors" in data:
                raise ProviderError(provider="eodhd", message=f"API error: {data['errors']}")

            # Check for tier limitation warnings
            if (
                isinstance(data, list)
                and len(data) == 1
                and isinstance(data[0], dict)
                and "warning" in data[0]
            ):
                raise DataNotAvailableError(
                    provider="eodhd",
                    symbol=formatted_symbol,
                    details={
                        "warning": data[0]["warning"],
                        "tier_limitation": "Requested history is unavailable for the current account plan",
                    },
                )

            return data

        except (
            AuthenticationError,
            RateLimitError,
            NetworkError,
            ProviderError,
            DataNotAvailableError,
        ):
            raise
        except Exception as err:
            raise NetworkError(provider="eodhd", message=f"Request failed: {endpoint}") from err

    @staticmethod
    def _intraday_bounds(start: str, end: str) -> tuple[int, int]:
        """Return the Unix seconds of an inclusive range of UTC dates or datetimes.

        An end given as a date covers that whole day.
        """
        first = datetime.fromisoformat(start)
        last = datetime.fromisoformat(end)
        if len(end) == 10:
            last += timedelta(days=1, seconds=-1)
        first, last = (
            bound if bound.tzinfo else bound.replace(tzinfo=UTC) for bound in (first, last)
        )
        return int(first.timestamp()), int(last.timestamp())

    def _fetch_intraday(
        self, formatted_symbol: str, start: str, end: str, interval: str
    ) -> list[dict[str, Any]]:
        """Fetch intraday bars, one request per window the endpoint accepts.

        A request may span ``INTRADAY_MAX_DAYS`` days. A window without bars answers with an
        empty list, so a range without bars returns no rows: the update workflow reads an empty
        frame as "no new data", which is what a delisted symbol has.
        """
        first, last = self._intraday_bounds(start, end)
        step = self.INTRADAY_MAX_DAYS[interval] * 86_400
        endpoint = f"{self.base_url}/intraday/{formatted_symbol}"
        rows: list[dict[str, Any]] = []
        while first <= last:
            window_end = min(first + step - 1, last)
            response = self._request(
                endpoint,
                resource=formatted_symbol,
                params={
                    "api_token": self.api_key,
                    "fmt": "json",
                    "interval": interval,
                    "from": first,
                    "to": window_end,
                },
            )
            try:
                data = response.json()
            except ValueError as err:
                raise DataValidationError(
                    provider="eodhd", message=f"Malformed JSON response for {formatted_symbol}"
                ) from err
            if not isinstance(data, list):
                raise ProviderError(provider="eodhd", message=f"API error: {data}")
            rows.extend(data)
            first = window_end + 1
        return rows

    def _classify_error_response(self, response: httpx.Response) -> Exception | None:
        """Name the EODHD refusals that the shared classification reports as plain HTTP errors."""
        if response.status_code in (401, 403):
            return AuthenticationError(
                provider="eodhd", message="Invalid API key or unauthorized access"
            )
        if response.status_code == 402:
            # The day's API calls are spent; a retry seconds later meets the same refusal.
            return NetworkError(
                provider="eodhd",
                message="Daily API call limit exhausted (HTTP 402); it resets at midnight GMT",
                retryable=False,
            )
        return None

    def _transform_data(self, raw_data: list[dict[str, Any]], symbol: str) -> pl.DataFrame:
        """Transform raw API response to Polars DataFrame."""
        if not raw_data:
            return self._create_empty_dataframe()

        try:
            if "timestamp" in raw_data[0]:
                # Intraday rows: Unix seconds of the bar's start and raw prices. The endpoint
                # pads bars without a trade with null prices.
                prices = ("open", "high", "low", "close")
                numeric = (*prices, "volume")
                return (
                    pl.DataFrame(
                        {
                            column: [row.get(column) for row in raw_data]
                            for column in ("timestamp", *numeric)
                        },
                        schema={"timestamp": pl.Int64, **dict.fromkeys(numeric, pl.Float64)},
                        strict=False,
                    )
                    .drop_nulls(["timestamp", *prices])
                    .with_columns(
                        pl.from_epoch("timestamp", time_unit="s")
                        .cast(pl.Datetime("us"))
                        .dt.replace_time_zone("UTC"),
                        pl.col("volume").fill_null(0.0),
                        pl.lit(symbol.upper()).alias("symbol"),
                    )
                    .unique(subset="timestamp", keep="last")
                    .sort("timestamp")
                    .select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
                )

            df = pl.DataFrame(raw_data)

            # Convert date to datetime
            df = df.with_columns(
                pl.col("date").str.to_date().cast(pl.Datetime("us", "UTC")).alias("timestamp")
            )
            df = df.drop("date")

            # Convert numeric columns to float
            for col in ["open", "high", "low", "close", "adjusted_close", "volume"]:
                if col in df.columns:
                    df = df.with_columns(pl.col(col).cast(pl.Float64))

            if "adjusted_close" in df.columns and "close" in df.columns:
                adjustment = (
                    pl.when(pl.col("close") != 0)
                    .then(pl.col("adjusted_close") / pl.col("close"))
                    .otherwise(1.0)
                )
                df = df.with_columns(
                    [
                        (pl.col(column) * adjustment).alias(column)
                        for column in ("open", "high", "low", "close")
                    ]
                ).drop("adjusted_close")
            elif "adjusted_close" in df.columns:
                df = df.rename({"adjusted_close": "close"})

            # Sort and add symbol
            df = df.sort("timestamp")
            df = df.with_columns(pl.lit(symbol.upper()).alias("symbol"))

            # Select final columns
            df = df.select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])

            return df

        except Exception as err:
            raise DataValidationError(
                provider="eodhd", message=f"Failed to transform data for {symbol}"
            ) from err

    def fetch_ohlcv(
        self,
        symbol: str,
        start: str,
        end: str,
        frequency: str = "daily",
        exchange: str | None = None,
    ) -> pl.DataFrame:
        """Fetch OHLCV data for a symbol.

        Args:
            symbol: Stock symbol (e.g., "AAPL")
            start: Start date (YYYY-MM-DD), inclusive
            end: End date (YYYY-MM-DD), inclusive
            frequency: Data frequency: daily, weekly, monthly (adjusted for splits and
                dividends), or minute, 5minute, hourly (raw, stamped in UTC at the bar's start)
            exchange: Exchange code (e.g., "US", "LSE", "FRA")

        Returns:
            Polars DataFrame with OHLCV data

        Example:
            >>> provider = EODHDProvider(api_key="your_key")
            >>> df = provider.fetch_ohlcv("AAPL", "2024-01-01", "2024-01-31", exchange="US")
            >>> df = provider.fetch_ohlcv("VOD", "2024-01-01", "2024-01-31", exchange="LSE")
        """
        exchange_code = exchange or self.default_exchange
        if "." in symbol:
            formatted_symbol = symbol.upper()
        else:
            formatted_symbol = f"{symbol.upper()}.{exchange_code.upper()}"

        self.logger.info(
            f"Fetching {frequency} OHLCV",
            symbol=formatted_symbol,
            start=start,
            end=end,
        )

        raw_data = self._fetch_raw_data(symbol, start, end, frequency, exchange=exchange_code)
        df = self._transform_data(raw_data, symbol)
        df = self._validate_ohlcv(df, self.name, symbol)

        self.logger.info(f"Fetched {len(df)} records", symbol=formatted_symbol)

        return df

    def fetch_fundamentals(
        self,
        symbol: str,
        exchange: str | None = None,
    ) -> dict[str, Any]:
        """Fetch raw EODHD fundamentals for a symbol."""
        formatted_symbol = self._format_symbol(symbol, exchange)
        return self._request_json(f"/fundamentals/{formatted_symbol}", {"fmt": "json"})

    def fetch_financials(
        self,
        symbol: str,
        statement: str = "income",
        period: str = "annual",
        exchange: str | None = None,
    ) -> pl.DataFrame:
        """Fetch EODHD financial statements in canonical long form."""
        try:
            statement_type = normalize_statement_type(statement)
            period_type = normalize_period_type(period)
        except ValueError as err:
            raise DataValidationError("eodhd", str(err)) from err

        if period_type == "ttm":
            raise DataValidationError(
                "eodhd",
                "EODHD fundamentals support annual and quarterly statements",
                field="period",
                value=period,
            )

        data = self.fetch_fundamentals(symbol, exchange=exchange)
        section = data.get("Financials", {}).get(
            self.FINANCIAL_STATEMENT_SECTION_MAP[statement_type], {}
        )
        records = sequence_or_mapping_values(
            section.get(self.FINANCIAL_PERIOD_SECTION_MAP[period_type])
        )
        currency = section.get("currency_symbol") or data.get("General", {}).get("CurrencyCode")
        rows = records_to_financials_rows(
            records,
            symbol=symbol,
            provider=self.name,
            statement_type=statement_type,
            period_type=period_type,
            currency=currency,
            source="fundamentals",
        )
        return rows_to_financials_frame(rows)

    def fetch_company_metrics(
        self,
        symbol: str,
        *,
        exchange: str | None = None,
        metrics: list[str] | None = None,
    ) -> pl.DataFrame:
        """Fetch numeric company metrics from EODHD fundamentals."""
        data = self.fetch_fundamentals(symbol, exchange=exchange)
        currency = data.get("General", {}).get("CurrencyCode")
        values: dict[str, Any] = {}
        for section_name in ["Highlights", "Valuation", "Technicals", "SharesStats"]:
            section = data.get(section_name, {})
            if isinstance(section, dict):
                values.update({f"{section_name}.{key}": value for key, value in section.items()})

        rows = numeric_mapping_to_metric_rows(
            values,
            symbol=symbol,
            provider=self.name,
            currency=currency,
            source="fundamentals",
            metrics=metrics,
        )
        return rows_to_company_metrics_frame(rows)

    def _format_symbol(self, symbol: str, exchange: str | None = None) -> str:
        exchange_code = exchange or self.default_exchange
        if "." in symbol:
            return symbol.upper()
        return f"{symbol.upper()}.{exchange_code.upper()}"

    def _request_json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        endpoint = f"{self.base_url}{path}"
        request_params = {"api_token": self.api_key, **params}
        try:
            self.rate_limiter.acquire(blocking=True)
            response = self.session.get(endpoint, params=request_params)
            if response.status_code == 429:
                raise RateLimitError(provider="eodhd", retry_after=180.0)
            if response.status_code in [401, 403]:
                raise AuthenticationError(
                    provider="eodhd", message="Invalid API key or unauthorized access"
                )
            if response.status_code == 404:
                raise DataNotAvailableError(provider="eodhd", symbol=path)
            if response.status_code != 200:
                raise NetworkError(
                    provider="eodhd", message=f"HTTP {response.status_code}: {response.text}"
                )
            try:
                data = response.json()
            except Exception as err:
                raise NetworkError(
                    provider="eodhd", message="Failed to parse JSON response"
                ) from err
            if not data:
                raise DataNotAvailableError(provider="eodhd", symbol=path)
            if isinstance(data, dict) and "errors" in data:
                raise ProviderError(provider="eodhd", message=f"API error: {data['errors']}")
            if not isinstance(data, dict):
                raise DataValidationError("eodhd", "Expected JSON object response")
            return data
        except (
            AuthenticationError,
            RateLimitError,
            NetworkError,
            ProviderError,
            DataNotAvailableError,
            DataValidationError,
        ):
            raise
        except Exception as err:
            raise NetworkError(provider="eodhd", message=f"Request failed: {endpoint}") from err

    async def _fetch_raw_data_async(
        self,
        symbol: str,
        start: str,
        end: str,
        frequency: str = "daily",
        exchange: str | None = None,
    ) -> list[dict[str, Any]]:
        """Async fetch raw data from EODHD API."""
        exchange_code = exchange or self.default_exchange

        # Map frequency to EODHD period
        period = self.FREQUENCY_MAP.get(frequency.lower())
        if not period:
            raise DataValidationError(
                provider="eodhd",
                message=f"Unsupported frequency '{frequency}'. "
                f"Supported: {list(self.FREQUENCY_MAP.keys())}",
                field="frequency",
                value=frequency,
            )

        # Format symbol with exchange: AAPL.US
        if "." in symbol:
            formatted_symbol = symbol.upper()
        else:
            formatted_symbol = f"{symbol.upper()}.{exchange_code.upper()}"

        # Build request
        endpoint = f"{self.base_url}/eod/{formatted_symbol}"
        params = {
            "api_token": self.api_key,
            "fmt": "json",
            "period": period,
            "from": start,
            "to": end,
        }

        try:
            self.rate_limiter.acquire(blocking=True)
            response = await self._aget(endpoint, params=params)

            # Check for errors
            if response.status_code == 429:
                raise RateLimitError(provider="eodhd", retry_after=180.0)
            if response.status_code in [401, 403]:
                raise AuthenticationError(
                    provider="eodhd", message="Invalid API key or unauthorized access"
                )
            if response.status_code == 404:
                raise DataNotAvailableError(
                    provider="eodhd", symbol=formatted_symbol, start=start, end=end
                )
            if response.status_code != 200:
                raise NetworkError(
                    provider="eodhd", message=f"HTTP {response.status_code}: {response.text}"
                )

            # Parse JSON
            try:
                data = response.json()
            except Exception as err:
                raise NetworkError(
                    provider="eodhd", message="Failed to parse JSON response"
                ) from err

            # Check if data is empty
            if not data:
                raise DataNotAvailableError(provider="eodhd", symbol=formatted_symbol)

            # Check for API-level errors
            if isinstance(data, dict) and "errors" in data:
                raise ProviderError(provider="eodhd", message=f"API error: {data['errors']}")

            # Check for tier limitation warnings
            if (
                isinstance(data, list)
                and len(data) == 1
                and isinstance(data[0], dict)
                and "warning" in data[0]
            ):
                raise DataNotAvailableError(
                    provider="eodhd",
                    symbol=formatted_symbol,
                    details={
                        "warning": data[0]["warning"],
                        "tier_limitation": "Requested history is unavailable for the current account plan",
                    },
                )

            return data

        except (
            AuthenticationError,
            RateLimitError,
            NetworkError,
            ProviderError,
            DataNotAvailableError,
        ):
            raise
        except Exception as err:
            raise NetworkError(provider="eodhd", message=f"Request failed: {endpoint}") from err

    async def fetch_ohlcv_async(
        self,
        symbol: str,
        start: str,
        end: str,
        frequency: str = "daily",
        exchange: str | None = None,
    ) -> pl.DataFrame:
        """Async fetch OHLCV data for a symbol.

        This fetches multiple symbols
        concurrently using asyncio.gather() or async_batch_load().

        Args:
            symbol: Stock symbol (e.g., "AAPL")
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            frequency: Data frequency (daily, weekly, monthly)
            exchange: Exchange code (e.g., "US", "LSE", "FRA")

        Returns:
            Polars DataFrame with OHLCV data

        Example:
            async with EODHDProvider(api_key="key") as provider:
                df = await provider.fetch_ohlcv_async("AAPL", "2024-01-01", "2024-06-30")
        """
        if frequency.lower() in self.INTRADAY_INTERVALS:
            # Intraday ranges take several requests; the synchronous path owns their retries.
            return await asyncio.to_thread(
                self.fetch_ohlcv, symbol, start, end, frequency, exchange
            )

        exchange_code = exchange or self.default_exchange
        if "." in symbol:
            formatted_symbol = symbol.upper()
        else:
            formatted_symbol = f"{symbol.upper()}.{exchange_code.upper()}"

        self.logger.info(
            f"Fetching {frequency} OHLCV (async)",
            symbol=formatted_symbol,
            start=start,
            end=end,
        )

        raw_data = await self._fetch_raw_data_async(
            symbol, start, end, frequency, exchange=exchange_code
        )
        df = self._transform_data(raw_data, symbol)

        self.logger.info(f"Fetched {len(df)} records (async)", symbol=formatted_symbol)

        return df

    def close(self) -> None:
        """Close HTTP client."""
        if hasattr(self, "session"):
            self.session.close()
            self._log_close_event("Closed EODHD API client")
