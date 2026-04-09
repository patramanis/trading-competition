from __future__ import annotations

from collections import deque
import random
import sys
import time

import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from config.settings import (
    ALL_TICKERS,
    HISTORICAL_DATA_DIR,
    MARKET_DATA_MAX_REQUESTS_PER_5M,
    MARKET_DATA_MIN_INTERVAL_SECONDS,
    TOTAL_TICKERS,
    get_yfinance_symbol,
    is_market_open,
)
from data.storage import save_historical


class DataFetcher:
    def __init__(self) -> None:
        self._last_live_fetch_at = 0.0
        self._last_request_at: dict[str, float] = {}
        self._request_windows: dict[str, deque[float]] = {}

    @staticmethod
    def _empty_price_frame() -> pd.DataFrame:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume", "Returns"])

    @staticmethod
    def _invert_usdjpy_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
        """Convert JPY=X (JPY per USD) to USDJPY (USD per JPY) by inverting prices."""
        if df.empty:
            return df
        inverted = df.copy()
        inverted["Open"] = 1.0 / df["Open"]
        inverted["Close"] = 1.0 / df["Close"]
        # High/Low swap because inverting flips the direction
        inverted["High"] = 1.0 / df["Low"]
        inverted["Low"] = 1.0 / df["High"]
        if "Returns" in inverted.columns:
            inverted["Returns"] = np.log(inverted["Close"] / inverted["Close"].shift(1))
        return inverted

    @staticmethod
    def _normalize_ohlcv(raw_data: pd.DataFrame) -> pd.DataFrame:
        if raw_data.empty:
            return DataFetcher._empty_price_frame()

        data = raw_data.copy()
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        required_columns = ["Open", "High", "Low", "Close"]
        missing_columns = [column for column in required_columns if column not in data.columns]
        if missing_columns:
            raise ValueError(f"Downloaded data is missing required columns: {missing_columns}")

        if "Volume" not in data.columns:
            data["Volume"] = 0

        normalized = data.loc[:, ["Open", "High", "Low", "Close", "Volume"]].copy()
        normalized = normalized.apply(pd.to_numeric, errors="coerce")
        normalized = normalized.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
        normalized["Returns"] = np.log(normalized["Close"] / normalized["Close"].shift(1))
        return normalized

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(5),
        retry=retry_if_exception_type((Exception,)),
        reraise=True,
    )
    def _fetch_historical_with_retry(
        self,
        ticker: str,
        period: str = "10y",
        interval: str = "1d",
    ) -> pd.DataFrame:
        return self.fetch_historical(ticker=ticker, period=period, interval=interval)

    def fetch_historical(
        self,
        ticker: str,
        period: str = "10y",
        interval: str = "1d",
    ) -> pd.DataFrame:
        self._throttle_provider(
            provider="yfinance_historical",
            min_interval=MARKET_DATA_MIN_INTERVAL_SECONDS,
            max_requests=MARKET_DATA_MAX_REQUESTS_PER_5M,
            window_seconds=300,
        )
        yf_symbol = get_yfinance_symbol(ticker)
        logger.debug("Fetching historical data for {} using {}", ticker, yf_symbol)
        raw_data = yf.download(
            yf_symbol,
            period=period,
            interval=interval,
            auto_adjust=False,
            progress=False,
            threads=False,
            timeout=20,
        )

        if raw_data.empty:
            logger.warning("Historical download returned no rows for {} ({})", ticker, yf_symbol)
            return self._empty_price_frame()

        if ticker == "USDJPY":
            logger.info(
                "USDJPY uses yfinance symbol JPY=X — inverting OHLCV to match competition quote convention."
            )

        normalized = self._normalize_ohlcv(raw_data)
        if normalized.empty:
            logger.warning("Historical data for {} normalized to an empty frame", ticker)
            return normalized

        if ticker == "USDJPY":
            normalized = self._invert_usdjpy_ohlcv(normalized)

        return normalized

    def fetch_all_historical(self, period: str = "10y", interval: str = "1d") -> dict[str, pd.DataFrame]:
        historical_data: dict[str, pd.DataFrame] = {}

        for index, ticker in enumerate(ALL_TICKERS, start=1):
            logger.info("Downloading {}... ({}/{})", ticker, index, TOTAL_TICKERS)
            try:
                historical_data[ticker] = self._fetch_historical_with_retry(
                    ticker=ticker,
                    period=period,
                    interval=interval,
                )
            except Exception as exc:
                logger.error("Historical download failed for {}: {}", ticker, exc.__class__.__name__)
                historical_data[ticker] = self._empty_price_frame()

            if index < TOTAL_TICKERS:
                time.sleep(2)

        return historical_data

    def fetch_intraday(self, ticker: str, period: str = "5d", interval: str = "1h") -> pd.DataFrame:
        """Fetch intraday (hourly) data for more responsive TA signals."""
        self._throttle_provider(
            provider="yfinance_intraday",
            min_interval=MARKET_DATA_MIN_INTERVAL_SECONDS,
            max_requests=MARKET_DATA_MAX_REQUESTS_PER_5M,
            window_seconds=300,
        )
        yf_symbol = get_yfinance_symbol(ticker)
        logger.info("MARKET REQUEST: intraday {} -> {} [{} {}]", ticker, yf_symbol, period, interval)
        try:
            raw_data = yf.download(
                yf_symbol,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=True,
                threads=False,
                timeout=20,
            )
            if raw_data.empty:
                return self._empty_price_frame()
            normalized = self._normalize_ohlcv(raw_data)
            if normalized.empty:
                return self._empty_price_frame()
            if ticker == "USDJPY":
                normalized = self._invert_usdjpy_ohlcv(normalized)
            return normalized
        except Exception as exc:
            logger.error("Intraday fetch failed for {}: {}", ticker, exc)
            return self._empty_price_frame()

    def fetch_all_intraday(self) -> dict[str, pd.DataFrame]:
        """Fetch intraday data for all tickers with rate limiting."""
        result: dict[str, pd.DataFrame] = {}
        for ticker in ALL_TICKERS:
            time.sleep(2)
            result[ticker] = self.fetch_intraday(ticker)
            logger.info("Intraday data for {}: {} rows", ticker, len(result[ticker]))
        return result

    def _respect_live_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_live_fetch_at
        if elapsed < 5:
            sleep_for = 5 - elapsed
            logger.debug("Sleeping {:.2f}s to respect live price rate limit", sleep_for)
            time.sleep(sleep_for)

    # ------------------------------------------------------------------
    # Batch download helpers (single yfinance call for the whole universe)
    # ------------------------------------------------------------------

    def fetch_all_live_prices_batch(
        self,
        tickers: list[str] | tuple[str, ...] | None = None,
        open_only: bool = True,
    ) -> dict[str, float]:
        """Download 1-min price data for *all* requested tickers in a single
        ``yfinance.download`` call. This replaces the per-ticker loop and
        slashes the number of HTTP requests from N to 1.
        """
        from config.settings import get_yfinance_symbol

        selected = list(tickers) if tickers is not None else list(ALL_TICKERS)
        if open_only:
            selected = [t for t in selected if is_market_open(t)]
        if not selected:
            return {}

        yf_symbols = [get_yfinance_symbol(t) for t in selected]
        symbol_to_ticker: dict[str, str] = {}
        for t in selected:
            symbol_to_ticker[get_yfinance_symbol(t)] = t

        self._throttle_provider(
            provider="yfinance_live_batch",
            min_interval=MARKET_DATA_MIN_INTERVAL_SECONDS,
            max_requests=MARKET_DATA_MAX_REQUESTS_PER_5M,
            window_seconds=300,
        )

        logger.info("BATCH MARKET REQUEST: live prices for {} tickers: {}", len(yf_symbols), yf_symbols)
        try:
            raw = yf.download(
                yf_symbols,
                period="1d",
                interval="1m",
                auto_adjust=False,
                progress=False,
                threads=False,
                timeout=30,
            )
        except Exception as exc:
            logger.error("Batch live download failed: {}", exc)
            return {}
        self._last_live_fetch_at = time.monotonic()

        if raw.empty:
            logger.warning("Batch live download returned no data")
            return {}

        prices: dict[str, float] = {}

        if len(selected) == 1:
            # Single ticker — columns are NOT MultiIndex
            cols = raw.columns
            if isinstance(cols, pd.MultiIndex):
                raw.columns = cols.get_level_values(0)
            if "Close" in raw.columns:
                close_series = raw["Close"].dropna()
                if not close_series.empty:
                    price = float(close_series.iloc[-1])
                    ticker = selected[0]
                    if ticker == "USDJPY" and price > 0:
                        price = 1.0 / price
                    prices[ticker] = price
        else:
            # Multiple tickers — MultiIndex (PriceCol, Ticker)
            if isinstance(raw.columns, pd.MultiIndex):
                for yf_sym, ticker in symbol_to_ticker.items():
                    try:
                        if yf_sym in raw["Close"].columns:
                            close_series = raw["Close"][yf_sym].dropna()
                            if not close_series.empty:
                                price = float(close_series.iloc[-1])
                                if ticker == "USDJPY" and price > 0:
                                    price = 1.0 / price
                                prices[ticker] = price
                    except (KeyError, IndexError):
                        pass

        logger.info("Batch price fetch: got {} prices from {} requested", len(prices), len(selected))
        return prices

    def fetch_all_intraday_batch(
        self,
        tickers: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Download 5-day hourly data for all tickers in a single call."""
        from config.settings import get_yfinance_symbol

        selected = list(tickers) if tickers is not None else list(ALL_TICKERS)
        if not selected:
            return {}

        yf_symbols = [get_yfinance_symbol(t) for t in selected]
        symbol_to_ticker: dict[str, str] = {}
        for t in selected:
            symbol_to_ticker[get_yfinance_symbol(t)] = t

        self._throttle_provider(
            provider="yfinance_intraday_batch",
            min_interval=MARKET_DATA_MIN_INTERVAL_SECONDS,
            max_requests=MARKET_DATA_MAX_REQUESTS_PER_5M,
            window_seconds=300,
        )

        logger.info("BATCH MARKET REQUEST: intraday for {} tickers", len(yf_symbols))
        try:
            raw = yf.download(
                yf_symbols,
                period="5d",
                interval="1h",
                progress=False,
                auto_adjust=True,
                threads=False,
                timeout=30,
            )
        except Exception as exc:
            logger.error("Batch intraday download failed: {}", exc)
            return {}

        if raw.empty:
            return {}

        result: dict[str, pd.DataFrame] = {}

        if len(selected) == 1:
            normalized = self._normalize_ohlcv(raw)
            ticker = selected[0]
            if ticker == "USDJPY" and not normalized.empty:
                normalized = self._invert_usdjpy_ohlcv(normalized)
            if not normalized.empty:
                result[ticker] = normalized
        else:
            if isinstance(raw.columns, pd.MultiIndex):
                for yf_sym, ticker in symbol_to_ticker.items():
                    try:
                        cols: dict[str, pd.Series] = {}
                        for price_col in ("Open", "High", "Low", "Close", "Volume"):
                            if (price_col, yf_sym) in raw.columns:
                                cols[price_col] = raw[(price_col, yf_sym)]
                        if not cols or "Close" not in cols:
                            continue
                        ticker_df = pd.DataFrame(cols, index=raw.index).dropna(subset=["Close"])
                        if ticker_df.empty:
                            continue
                        if "Volume" not in ticker_df.columns:
                            ticker_df["Volume"] = 0
                        ticker_df["Returns"] = np.log(
                            ticker_df["Close"] / ticker_df["Close"].shift(1)
                        )
                        if ticker == "USDJPY":
                            ticker_df = self._invert_usdjpy_ohlcv(ticker_df)
                        result[ticker] = ticker_df
                    except Exception as exc:
                        logger.warning("Intraday extraction failed for {}: {}", ticker, exc)

        logger.info(
            "Batch intraday fetch: got {} datasets from {} requested", len(result), len(selected)
        )
        return result

    def _throttle_provider(
        self,
        provider: str,
        min_interval: float,
        max_requests: int,
        window_seconds: int,
    ) -> None:
        now = time.monotonic()
        request_window = self._request_windows.setdefault(provider, deque())
        while request_window and now - request_window[0] > window_seconds:
            request_window.popleft()

        if len(request_window) >= max_requests:
            sleep_for = (window_seconds - (now - request_window[0])) + random.uniform(1.0, 3.0)
            logger.warning("External request budget reached for {}. Cooling down for {:.1f}s", provider, sleep_for)
            time.sleep(max(sleep_for, 0.0))
            now = time.monotonic()
            while request_window and now - request_window[0] > window_seconds:
                request_window.popleft()

        elapsed = now - self._last_request_at.get(provider, 0.0)
        if elapsed < min_interval:
            sleep_for = (min_interval - elapsed) + random.uniform(0.25, 1.0)
            logger.debug("Delaying {} for {:.2f}s to respect provider pacing", provider, sleep_for)
            time.sleep(max(sleep_for, 0.0))

        request_at = time.monotonic()
        self._last_request_at[provider] = request_at
        request_window.append(request_at)

    def fetch_live_price(self, ticker: str, allow_closed: bool = False) -> float:
        if not allow_closed and not is_market_open(ticker):
            raise ValueError(f"Market is closed for {ticker}")

        self._respect_live_rate_limit()
        self._throttle_provider(
            provider="yfinance_live",
            min_interval=MARKET_DATA_MIN_INTERVAL_SECONDS,
            max_requests=MARKET_DATA_MAX_REQUESTS_PER_5M,
            window_seconds=300,
        )
        yf_symbol = get_yfinance_symbol(ticker)
        logger.info("MARKET REQUEST: live_price {} -> {}", ticker, yf_symbol)

        raw_data = yf.download(
            yf_symbol,
            period="1d",
            interval="1m",
            auto_adjust=False,
            progress=False,
            threads=False,
            timeout=20,
        )
        self._last_live_fetch_at = time.monotonic()

        if raw_data.empty:
            logger.warning(
                "Live download returned no rows for {} ({}). Falling back to the latest daily close.",
                ticker,
                yf_symbol,
            )
            fallback = self.fetch_historical(ticker=ticker, period="5d", interval="1d")
            if fallback.empty:
                raise ValueError(f"No live or fallback price data available for {ticker}")
            return float(fallback["Close"].iloc[-1])

        normalized = self._normalize_ohlcv(raw_data)
        if normalized.empty:
            raise ValueError(f"Unable to extract a live price for {ticker}")

        if ticker == "USDJPY":
            normalized = self._invert_usdjpy_ohlcv(normalized)

        return float(normalized["Close"].iloc[-1])

    def fetch_all_live_prices(self, tickers: list[str] | tuple[str, ...] | None = None, open_only: bool = True) -> dict[str, float]:
        live_prices: dict[str, float] = {}
        selected_tickers = tuple(tickers) if tickers is not None else ALL_TICKERS

        for index, ticker in enumerate(selected_tickers, start=1):
            if open_only and not is_market_open(ticker):
                logger.info("Skipping live price fetch for {} because the market is closed", ticker)
                continue

            try:
                live_prices[ticker] = self.fetch_live_price(ticker, allow_closed=not open_only)
            except Exception as exc:
                logger.error("Live price fetch failed for {}: {}", ticker, exc.__class__.__name__)

            if index < len(selected_tickers):
                time.sleep(3)

        return live_prices


if __name__ == "__main__":
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    fetcher = DataFetcher()
    historical = fetcher.fetch_all_historical()
    save_historical(historical, base_path=HISTORICAL_DATA_DIR)

    populated = sum(0 if frame.empty else 1 for frame in historical.values())
    logger.info(
        "Historical download finished. Saved {} non-empty datasets out of {} to {}",
        populated,
        TOTAL_TICKERS,
        HISTORICAL_DATA_DIR,
    )