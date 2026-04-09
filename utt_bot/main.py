from __future__ import annotations

import argparse
import asyncio
from collections import deque
from datetime import UTC, datetime, timedelta
import json
import math
from pathlib import Path
import random
import sys
import time
import tracemalloc
from typing import Any

import pandas as pd
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from loguru import logger

from config.settings import (
    CIRCUIT_BREAKER_COOLDOWN_SECONDS,
    CIRCUIT_BREAKER_FAILURE_THRESHOLD,
    CIRCUIT_BREAKER_WINDOW_SECONDS,
    get_execution_price,
    get_greece_time,
    get_tradeable_tickers,
    get_zagreb_time,
    HISTORICAL_DATA_DIR,
    INITIAL_CAPITAL,
    is_market_open,
    LOG_COMPRESSION,
    LOG_RETENTION,
    LOG_ROTATION,
    PAIR_RELATIONSHIPS,
    TICKER_MAP,
)
from data.fetcher import DataFetcher
from data.storage import load_all_historical, save_historical
from execution.playwright_broker import PlaywrightBroker
from monitoring.watchdog import Watchdog
from risk.garch_model import GARCHRiskModel
from risk.manager import CompetitionRiskManager
from signals.ensemble import EnsembleSignalCombiner
from signals.sentiment import RSS_FEEDS, SentimentAnalyzer
from signals.technical import TechnicalAnalyzer

# Build a lookup: base ticker → preferred inverse ETF for converting short signals.
# E.g. short SPY → buy SPXU, short QQQ → buy SQQQ, short OIL → buy SCO.
_SHORT_TO_INVERSE: dict[str, str] = {}
for _ticker, _rel in PAIR_RELATIONSHIPS.items():
    _inverses = _rel.get("inverse", [])
    if isinstance(_inverses, list) and _inverses:
        # Prefer bear ETFs (SPXU over VIXY for SPY)
        for _inv in _inverses:
            if PAIR_RELATIONSHIPS.get(_inv, {}).get("direction") == "bear":
                _SHORT_TO_INVERSE[_ticker] = _inv
                break
        else:
            _SHORT_TO_INVERSE[_ticker] = _inverses[0]


class MockBroker:
    def __init__(self, headless: bool = True) -> None:
        self.headless = headless
        self.is_connected = True
        self.is_simulated = True

    async def start(self) -> None:
        logger.info("MockBroker started")

    async def check_login(self) -> bool:
        return True

    async def get_current_price(self, ticker: str) -> float | None:
        logger.info("MockBroker price request for {}", ticker)
        return None

    async def get_position_info(self, ticker: str) -> dict[str, Any]:
        return {
            "ticker": ticker,
            "owned_shares": 0,
            "available_shares": 0,
            "avg_entry": 0.0,
            "cash_balance": 0.0,
        }

    async def execute_buy(self, ticker: str, num_shares: int) -> dict[str, Any]:
        logger.warning("MOCK BUY: {} x{} shares", ticker, num_shares)
        return {
            "success": True,
            "action": "buy",
            "ticker": ticker,
            "shares": int(num_shares),
            "verified_owned": int(num_shares),
            "avg_entry": 0.0,
            "cash_after": None,
            "timestamp": datetime.now().isoformat(),
            "mock": True,
        }

    async def execute_sell(self, ticker: str, num_shares: int) -> dict[str, Any]:
        logger.warning("MOCK SELL: {} x{} shares", ticker, num_shares)
        return {
            "success": True,
            "action": "sell",
            "ticker": ticker,
            "shares_requested": int(num_shares),
            "shares_sold_confirmed": int(num_shares),
            "owned_before": int(num_shares),
            "owned_after": 0,
            "avg_entry": 0.0,
            "cash_after": None,
            "timestamp": datetime.now().isoformat(),
            "mock": True,
        }

    async def get_portfolio_summary(self) -> dict[str, Any]:
        return {"success": True, "total_value": None, "has_holdings": False, "has_open_orders": False}

    async def get_portfolio(self) -> dict[str, Any]:
        return await self.get_portfolio_summary()

    async def get_daily_pnl(self) -> float | None:
        return 0.0

    async def close(self) -> None:
        logger.info("MockBroker closed")


class TradingBot:
    def __init__(self, config_path: str = "config/optimized_params.json") -> None:
        self.project_root = Path(__file__).resolve().parent
        self.config_path = Path(config_path)
        if not self.config_path.is_absolute():
            self.config_path = self.project_root / self.config_path

        self.state_path = self.project_root / "state" / "bot_state.json"
        self.logs_dir = self.project_root / "logs"
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.project_root / "screenshots").mkdir(parents=True, exist_ok=True)
        HISTORICAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

        self._setup_logging()
        tracemalloc.start()

        self.params = self._load_params(self.config_path)
        ta_weights = self.params.get("ta_weights", {})
        risk_params = self.params.get("risk", {})
        ensemble_config = self.params.get("ensemble_config", {})

        self.data_fetcher = DataFetcher()
        self.ta = TechnicalAnalyzer(
            rsi_oversold=float(self.params.get("rsi_oversold", 25)),
            rsi_overbought=float(self.params.get("rsi_overbought", 75)),
            weights=ta_weights if isinstance(ta_weights, dict) else None,
        )
        self.sentiment = SentimentAnalyzer()
        self.garch = GARCHRiskModel()
        self.risk_manager = CompetitionRiskManager(
            initial_capital=INITIAL_CAPITAL,
            daily_stop_loss=float(risk_params.get("daily_stop_loss", -350)),
            daily_take_profit=float(risk_params.get("daily_take_profit", 350)),
            per_trade_stop_loss=float(risk_params.get("per_trade_stop_loss", -100)),
            per_trade_take_profit=float(risk_params.get("per_trade_take_profit", 150)),
            max_position_pct=float(risk_params.get("max_position_pct", 0.15)),
            max_open_trades=int(risk_params.get("max_open_trades", len(TICKER_MAP))),
        )
        self.ensemble = EnsembleSignalCombiner(config=ensemble_config if isinstance(ensemble_config, dict) else None)
        self.broker: PlaywrightBroker | MockBroker = PlaywrightBroker(headless=True)

        self.historical_data: dict[str, pd.DataFrame] = {}
        self.scheduler: AsyncIOScheduler | None = None
        self.initialized = False
        self._cycle_lock = asyncio.Lock()
        self._external_failure_times: deque[datetime] = deque()
        self._circuit_breaker_state = "closed"
        self._circuit_breaker_open_until: datetime | None = None
        self._circuit_breaker_reason = ""
        self._market_closed_until: dict[str, float] = {}  # ticker -> monotonic ts when cache expires
        self._last_prices: dict[str, float] = {}
        self._last_raw_prices: dict[str, float] = {}

        self.watchdog = Watchdog(
            risk_manager=self.risk_manager,
            broker=self.broker,
            data_fetcher=self.data_fetcher,
            sentiment_analyzer=self.sentiment,
        )

        if self.state_path.exists():
            try:
                self.risk_manager.load_state(self.state_path)
                logger.info("Loaded saved bot state from {}", self.state_path)
            except Exception as exc:
                logger.error("Failed to load saved state from {}: {}", self.state_path, exc.__class__.__name__)

        self._sync_watchdog_dependencies()

    @staticmethod
    def _load_params(config_path: Path) -> dict[str, Any]:
        if not config_path.exists():
            logger.warning("Config file not found at {}. Using safe defaults.", config_path)
            return {}

        try:
            return json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.exception("Failed to load config {}: {}", config_path, exc)
            return {}

    def _setup_logging(self) -> None:
        logger.remove()
        logger.add(sys.stderr, level="INFO", backtrace=False, diagnose=False)
        logger.add(
            self.logs_dir / "bot_{time}.log",
            rotation=LOG_ROTATION,
            retention=LOG_RETENTION,
            compression=LOG_COMPRESSION,
            enqueue=True,
            backtrace=False,
            diagnose=False,
            level="INFO",
        )

    def _save_state(self) -> None:
        try:
            self.risk_manager.save_state(self.state_path)
        except Exception as exc:
            logger.error("Failed to save bot state: {}", exc.__class__.__name__)

    def _sync_watchdog_dependencies(self) -> None:
        self.watchdog.risk_manager = self.risk_manager
        self.watchdog.broker = self.broker
        self.watchdog.data_fetcher = self.data_fetcher
        self.watchdog.sentiment = self.sentiment

    def refresh_reporting(self, context: str) -> None:
        self.watchdog.refresh_reports(getattr(self, "_last_prices", None), context=context)

    def _prune_external_failures(self, reference_time: datetime | None = None) -> None:
        now = reference_time or datetime.now(UTC)
        window_start = now - timedelta(seconds=CIRCUIT_BREAKER_WINDOW_SECONDS)
        while self._external_failure_times and self._external_failure_times[0] < window_start:
            self._external_failure_times.popleft()

    def _remaining_circuit_breaker_seconds(self) -> int:
        if self._circuit_breaker_open_until is None:
            return 0
        remaining = (self._circuit_breaker_open_until - datetime.now(UTC)).total_seconds()
        return max(0, int(math.ceil(remaining)))

    def _trip_circuit_breaker(self, reason: str) -> None:
        now = datetime.now(UTC)
        already_open = self._circuit_breaker_open_until is not None and now < self._circuit_breaker_open_until
        self._circuit_breaker_state = "open"
        self._circuit_breaker_open_until = now + timedelta(seconds=CIRCUIT_BREAKER_COOLDOWN_SECONDS)
        self._circuit_breaker_reason = reason
        if already_open:
            logger.warning("Circuit breaker cooldown extended after external failure: {}", reason)
            return

        cooldown_minutes = max(1, int(math.ceil(CIRCUIT_BREAKER_COOLDOWN_SECONDS / 60)))
        logger.critical(
            "Circuit breaker opened for {} minutes after repeated external failures: {}",
            cooldown_minutes,
            reason,
        )
        self.risk_manager.send_notification(
            f"Safe degraded mode enabled for {cooldown_minutes} minutes after repeated external failures",
            level="critical",
        )
        self._save_state()

    def _record_external_failure(self, operation: str, error_name: str) -> None:
        now = datetime.now(UTC)
        self._prune_external_failures(now)
        self._external_failure_times.append(now)
        failure_count = len(self._external_failure_times)
        if self._circuit_breaker_state == "half_open":
            failure_count = CIRCUIT_BREAKER_FAILURE_THRESHOLD

        logger.error(
            "External operation failed: {} ({}/{}) {}",
            operation,
            failure_count,
            CIRCUIT_BREAKER_FAILURE_THRESHOLD,
            error_name,
        )

        if self._circuit_breaker_state == "half_open" or failure_count >= CIRCUIT_BREAKER_FAILURE_THRESHOLD:
            self._trip_circuit_breaker(f"{operation}:{error_name}")

    def _record_external_success(self, operation: str) -> None:
        self._prune_external_failures()
        if self._circuit_breaker_state != "half_open":
            return

        self._circuit_breaker_state = "closed"
        self._circuit_breaker_open_until = None
        self._circuit_breaker_reason = ""
        self._external_failure_times.clear()
        logger.warning("Circuit breaker closed after successful external probe: {}", operation)

    def _allow_outbound_requests(self, context: str) -> bool:
        if self._circuit_breaker_state != "open":
            return True

        remaining_seconds = self._remaining_circuit_breaker_seconds()
        if remaining_seconds > 0:
            logger.warning(
                "Circuit breaker active during {}. Skipping outbound requests for {} more seconds.",
                context,
                remaining_seconds,
            )
            return False

        self._circuit_breaker_state = "half_open"
        self._circuit_breaker_open_until = None
        logger.warning("Circuit breaker cooldown elapsed. Allowing a probe cycle during {}.", context)
        return True

    async def _wait_for_manual_login(self) -> None:
        while True:
            try:
                if await self.broker.check_login():
                    return
                logger.critical("Broker not logged in. Waiting 60 seconds before retrying.")
            except Exception as exc:
                logger.exception("Login check failed during initialization: {}", exc)
            await asyncio.sleep(60)

    def _refresh_historical_cache(self) -> dict[str, pd.DataFrame]:
        historical_data = load_all_historical(HISTORICAL_DATA_DIR)
        if all(frame.empty for frame in historical_data.values()):
            logger.info("No local historical data found. Downloading fresh data.")
            historical_data = self.data_fetcher.fetch_all_historical()
            save_historical(historical_data, HISTORICAL_DATA_DIR)
        return historical_data

    @staticmethod
    def _build_live_row(ticker: str, price: float, previous_close: float | None) -> pd.DataFrame:
        del ticker
        timestamp = pd.Timestamp.utcnow().tz_convert(None).floor("min")
        if previous_close is None or previous_close <= 0:
            returns = 0.0
        else:
            ratio = price / previous_close
            returns = 0.0 if ratio <= 0 else float(math.log(ratio))
        return pd.DataFrame(
            {
                "Open": [price],
                "High": [price],
                "Low": [price],
                "Close": [price],
                "Volume": [0.0],
                "Returns": [returns],
            },
            index=[timestamp],
        )

    def _merge_live_prices_into_history(self, prices: dict[str, float]) -> None:
        for ticker in TICKER_MAP:
            frame = self.historical_data.get(ticker, pd.DataFrame())
            if not frame.empty and not isinstance(frame.index, pd.DatetimeIndex):
                normalized_frame = frame.copy()
                normalized_frame.index = pd.to_datetime(normalized_frame.index, errors="coerce")
                normalized_frame = normalized_frame[normalized_frame.index.notna()]
                frame = normalized_frame
            price = prices.get(ticker)
            if price is None:
                continue

            previous_close = None
            if not frame.empty and "Close" in frame.columns:
                previous_close = float(frame["Close"].iloc[-1])

            live_row = self._build_live_row(ticker, float(price), previous_close)
            merged = pd.concat([frame, live_row]) if not frame.empty else live_row
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            self.historical_data[ticker] = merged

    def _prepare_ta_signal_map(self) -> dict[str, float]:
        ta_payload = self.ta.get_all_signals(self.historical_data)
        return {ticker: float(signal_data.get("signal", 0.0)) for ticker, signal_data in ta_payload.items()}

    def _prepare_ta_signal_map_from(self, data: dict[str, pd.DataFrame]) -> dict[str, float]:
        ta_payload = self.ta.get_all_signals(data)
        return {ticker: float(signal_data.get("signal", 0.0)) for ticker, signal_data in ta_payload.items()}

    def _get_last_known_market_price(self, ticker: str) -> float | None:
        history = self.historical_data.get(ticker)
        if history is None or history.empty or "Close" not in history.columns:
            return None

        try:
            market_price = float(history["Close"].iloc[-1])
        except (TypeError, ValueError, IndexError):
            return None

        return market_price if market_price > 0 else None

    def _get_execution_price_with_fallback(self, ticker: str, execution_prices: dict[str, float]) -> float | None:
        current_price = execution_prices.get(ticker)
        if current_price is not None and float(current_price) > 0:
            return float(current_price)

        market_price = self._get_last_known_market_price(ticker)
        if market_price is None:
            return None

        execution_price = get_execution_price(ticker, market_price)
        execution_prices[ticker] = execution_price
        logger.info(
            "Using last known price for {} (market may be closed): market=${:.2f} execution=${:.2f}",
            ticker,
            market_price,
            execution_price,
        )
        return execution_price

    def _prepare_garch_forecasts(self) -> dict[str, dict[str, Any]]:
        forecasts = self.garch.get_all_forecasts(self.historical_data)
        enriched: dict[str, dict[str, Any]] = {}
        for ticker, forecast in forecasts.items():
            sizing = self.garch.calculate_position_size(ticker, self.risk_manager.capital)
            enriched[ticker] = {**forecast, **sizing}
        return enriched

    def _log_entry_diagnostics(
        self,
        diagnostics: list[dict[str, Any]],
        execution_prices: dict[str, float],
    ) -> None:
        open_tickers = self._open_position_tickers()
        for diagnostic in diagnostics:
            ticker = str(diagnostic["ticker"])
            current_price = execution_prices.get(ticker)
            shares = int(float(diagnostic["size_dollars"]) / current_price) if current_price not in (None, 0) else 0
            reason = str(diagnostic["reason"])

            if reason == "decision_candidate":
                market_type = str(TICKER_MAP.get(ticker, {}).get("market_hours", "unknown"))
                if ticker in open_tickers:
                    reason = "already_open"
                elif not is_market_open(ticker) and market_type != "24/7":
                    reason = "market_closed"
                elif current_price is None or current_price <= 0:
                    reason = "no_execution_price"
                elif shares < 1:
                    reason = f"lt_1_share(size=${float(diagnostic['size_dollars']):.0f},price=${float(current_price):.2f})"

            logger.info(
                "SIGNAL {} | open={} | profile={} | ta={:.3f} | sent={:.3f} | combined={:.3f} | final={:.3f} | threshold={:.3f} | min_conf={:.3f} | regime={} | size=${:.0f} | shares={} | {}",
                ticker,
                is_market_open(ticker),
                str(diagnostic["strategy_profile"]),
                float(diagnostic["ta_component"]),
                float(diagnostic["sentiment_component"]),
                float(diagnostic["combined_signal"]),
                float(diagnostic["signal_strength"]),
                float(diagnostic["buy_threshold"]),
                float(diagnostic["min_confidence"]),
                str(diagnostic["vol_regime"]),
                float(diagnostic["size_dollars"]),
                shares,
                reason,
            )

    async def _human_delay(self, min_sec: float = 1.0, max_sec: float = 2.0) -> None:
        await asyncio.sleep(random.uniform(min_sec, max_sec))

    def _open_position_tickers(self) -> set[str]:
        return {str(position.get("ticker", "")) for position in self.risk_manager.open_positions}

    @staticmethod
    def _to_execution_prices(raw_prices: dict[str, float]) -> dict[str, float]:
        return {
            ticker: get_execution_price(ticker, float(price))
            for ticker, price in raw_prices.items()
            if price is not None and float(price) > 0
        }

    async def initialize(self) -> None:
        self._sync_watchdog_dependencies()
        await self.broker.start()
        if not await self.broker.check_login():
            logger.critical("Broker session is not authenticated. Waiting for manual login.")
            await self._wait_for_manual_login()

        self.historical_data = self._refresh_historical_cache()

        for ticker, frame in self.historical_data.items():
            if frame.empty or "Returns" not in frame.columns:
                logger.warning("Skipping initial GARCH fit for {} due to missing historical returns", ticker)
                continue
            self.garch.fit_garch(frame["Returns"], ticker)

        self.sentiment.analyze_headline("Market conditions stable at initialization")
        self.initialized = True

        status = self.risk_manager.get_status()
        logger.info(
            "=== BOT INITIALIZED | Capital: ${:.0f} | Day: {} | Points: {} ===",
            float(status["capital"]),
            int(status["day_number"]),
            int(status["total_points"]),
        )
        self.refresh_reporting("initialize")

        # Reconcile internal state with platform portfolio on startup
        logger.info("Running startup portfolio reconciliation...")
        await self.reconcile_state_with_broker(context="startup_reconcile")

    async def reconcile_state_with_broker(self, context: str = "startup_reconcile") -> dict[str, Any]:
        summary = await self.verify_portfolio(context=context)

        # On startup, scan ALL tradeable tickers for untracked platform positions
        if context == "startup_reconcile":
            untracked = await self._detect_untracked_platform_positions()
            if untracked:
                summary["untracked_positions"] = untracked
                for pos in untracked:
                    ticker = pos["ticker"]
                    shares = pos["shares"]
                    avg_entry = pos["avg_entry"]
                    self.risk_manager.record_buy(ticker, shares, avg_entry)
                    self.risk_manager.open_position(
                        ticker=ticker,
                        direction="long",
                        size=float(shares * avg_entry),
                        entry_price=avg_entry,
                        force=True,
                    )
                    logger.critical(
                        "RECOVERED UNTRACKED POSITION: {} — {} shares @ ${:.4f}",
                        ticker, shares, avg_entry,
                    )
                    self.risk_manager.send_notification(
                        f"Recovered untracked position: {ticker} {shares} shares @ ${avg_entry:.4f}",
                        level="critical",
                    )

        # After successful reconciliation, re-enable trading if it was disabled
        # due to a portfolio mismatch (now resolved by auto-reconciliation)
        # or due to consecutive errors from a previous session (now stale).
        if not self.risk_manager.is_trading_enabled:
            reason = self.risk_manager.trading_disabled_reason.lower()
            if "portfolio mismatch" in reason or "mismatch" in reason or "consecutive errors" in reason:
                logger.info(
                    "Re-enabling trading after reconciliation (was disabled: {})",
                    self.risk_manager.trading_disabled_reason,
                )
                self.risk_manager.resume_trading()
                self.watchdog.resume_bot()

        self._save_state()
        self.refresh_reporting(context)
        return summary

    async def _detect_untracked_platform_positions(self) -> list[dict[str, Any]]:
        untracked: list[dict[str, Any]] = []
        known_tickers = set(self.risk_manager.share_inventory.keys())
        for ticker in get_tradeable_tickers():
            if ticker in known_tickers:
                continue
            try:
                position = await self.broker.get_position_info(ticker)
                platform_shares = int(position.get("owned_shares", 0))
                if platform_shares > 0:
                    avg_entry = float(position.get("avg_entry", 0.0) or 0.0)
                    logger.warning(
                        "UNTRACKED PLATFORM POSITION: {} — {} shares @ ${:.4f}",
                        ticker, platform_shares, avg_entry,
                    )
                    untracked.append({
                        "ticker": ticker,
                        "shares": platform_shares,
                        "avg_entry": avg_entry,
                    })
                await self._human_delay(0.5, 1.0)
            except Exception as exc:
                logger.warning("Failed to check platform position for {}: {}", ticker, exc)
        return untracked

    async def run_single_live_test(self, forced_ticker: str | None = None) -> dict[str, Any]:
        await self.initialize()

        if not await self.broker.check_login():
            raise RuntimeError("Broker login is required for single live test")

        if forced_ticker is not None and not is_market_open(forced_ticker):
            raise RuntimeError(f"Single live test blocked: market is closed for {forced_ticker} in Europe/Zagreb hours")

        candidate_tickers = (forced_ticker,) if forced_ticker else get_tradeable_tickers()
        prices = self.data_fetcher.fetch_all_live_prices(tickers=candidate_tickers)
        valid_prices = {
            ticker: float(price)
            for ticker, price in prices.items()
            if price is not None and float(price) > 0
        }
        if not valid_prices:
            raise RuntimeError("No live prices available for single live test")

        execution_prices = self._to_execution_prices(valid_prices)

        test_ticker = forced_ticker if forced_ticker else min(execution_prices, key=execution_prices.get)
        if test_ticker not in execution_prices:
            raise ValueError(f"Requested single live test ticker {test_ticker} has no valid live price")

        market_price = valid_prices[test_ticker]
        test_price = execution_prices[test_ticker]
        logger.warning(
            "SINGLE LIVE TEST: attempting 1-share buy for {} at execution price ${:.4f} (market {:.4f})",
            test_ticker,
            test_price,
            market_price,
        )

        result = await self.broker.execute_buy(test_ticker, 1)
        if result.get("success"):
            actual_price = float(result.get("avg_entry", test_price) or test_price)
            self.risk_manager.record_buy(test_ticker, 1, actual_price)
            self.risk_manager.open_position(
                ticker=test_ticker,
                direction="long",
                size=actual_price,
                entry_price=actual_price,
            )
            await self.verify_portfolio()
            self._save_state()
            logger.success(
                "SINGLE LIVE TEST COMPLETE: bought 1 share of {} at ${:.4f}. Sell manually on the platform.",
                test_ticker,
                actual_price,
            )
        else:
            logger.error("SINGLE LIVE TEST FAILED: {}", result.get("error", "unknown_error"))

        await self.broker.close()
        return {
            "ticker": test_ticker,
            "price": test_price,
            "result": result,
        }

    async def trading_cycle(self) -> None:
        if self._cycle_lock.locked():
            logger.warning("Trading cycle skipped because a previous cycle is still running")
            return

        async with self._cycle_lock:
            logger.info("--- Trading Cycle Start ---")
            try:
                if self.watchdog.is_paused:
                    logger.warning("Trading cycle skipped - bot is paused: {}", self.watchdog.pause_reason)
                    if self.watchdog.should_run_health_check():
                        await self.watchdog.run_health_check(getattr(self, "_last_prices", None))
                    self._save_state()
                    return

                if not self._allow_outbound_requests("trading_cycle"):
                    self._save_state()
                    return

                status = self.risk_manager.check_daily_limits()
                if status != "OK":
                    logger.info("Trading paused: {}", status)
                    self._save_state()
                    return

                try:
                    if not await self.broker.check_login():
                        logger.critical("Broker session expired. Skipping cycle (will retry next cycle).")
                        self.watchdog.record_error("LoginExpired", "Broker session expired", "broker")
                        self._save_state()
                        return
                    self._record_external_success("broker.check_login")
                except Exception as exc:
                    self._record_external_failure("broker.check_login", exc.__class__.__name__)
                    self.watchdog.record_error("LoginCheckError", str(exc), "broker")
                    logger.error("Login check failed: {}. Skipping cycle.", exc.__class__.__name__)
                    self._save_state()
                    return

                # --- Portfolio sync: read platform portfolio state each cycle ---
                try:
                    portfolio = await self.broker.get_portfolio_summary()
                    if portfolio.get("success"):
                        logger.info(
                            "Portfolio sync: total_value=${} | holdings={} | orders={}",
                            portfolio.get("total_value"),
                            portfolio.get("has_holdings"),
                            portfolio.get("has_open_orders"),
                        )
                except Exception as exc:
                    logger.warning("Portfolio sync failed: {} — continuing", exc.__class__.__name__)

                try:
                    tradeable_tickers = get_tradeable_tickers()
                    logger.info(
                        "REQUEST PLAN: tradeable_tickers={} | live_prices={} | intraday={} | rss_feeds={}",
                        list(tradeable_tickers),
                        len(tradeable_tickers),
                        len(tradeable_tickers),
                        len(RSS_FEEDS),
                    )
                    if not tradeable_tickers:
                        logger.info(
                            "No tickers are currently estimated open. Continuing with cached prices only. Greece={} | Zagreb={}",
                            get_greece_time().strftime("%Y-%m-%d %H:%M:%S %Z"),
                            get_zagreb_time().strftime("%Y-%m-%d %H:%M:%S %Z"),
                        )
                        prices: dict[str, float] = {}
                    else:
                        # Batch download — single yfinance call for all tickers
                        prices = self.data_fetcher.fetch_all_live_prices_batch(
                            tickers=tradeable_tickers,
                        )
                    self._record_external_success("market_data.fetch_all_live_prices")
                except Exception as exc:
                    self._record_external_failure("market_data.fetch_all_live_prices", exc.__class__.__name__)
                    logger.error("Price fetch failed: {}", exc)
                    self.watchdog.record_error("PriceFetchError", str(exc), "data_fetcher")
                    self._save_state()
                    return

                self._last_raw_prices = {ticker: float(price) for ticker, price in prices.items() if price is not None}
                execution_prices = self._to_execution_prices(self._last_raw_prices)
                self._last_prices = dict(execution_prices)
                self._merge_live_prices_into_history(prices)

                stops_hit = self.risk_manager.check_position_stops(execution_prices)
                for stop in stops_hit:
                    if not self._allow_outbound_requests("stop_close"):
                        self._save_state()
                        return

                    ticker = str(stop.get("ticker", ""))
                    market_type = str(TICKER_MAP.get(ticker, {}).get("market_hours", "unknown"))
                    if not is_market_open(ticker) and market_type != "24/7":
                        logger.info("Skipping stop execution for {} - market likely closed ({})", ticker, market_type)
                        continue
                    cached_until = self._market_closed_until.get(ticker, 0)
                    if time.monotonic() < cached_until:
                        logger.info("Skipping stop-close for {} — cached market closed ({:.0f}s left)", ticker, cached_until - time.monotonic())
                        continue
                    owned = self.risk_manager.get_owned_shares(ticker)
                    if owned <= 0:
                        continue

                    try:
                        result = await self.broker.execute_sell(ticker, owned)
                    except Exception as exc:
                        self._record_external_failure("broker.execute_sell", exc.__class__.__name__)
                        self.watchdog.record_error("TradeExecutionError", f"{ticker}: {exc}", "broker")
                        self._save_state()
                        return

                    if result.get("success"):
                        self._record_external_success("broker.execute_sell")
                        exit_price = float(stop["exit_price"])
                        self.risk_manager.record_sell(ticker, owned, exit_price)
                        self.risk_manager.close_position(
                            str(stop["position_id"]),
                            exit_price,
                            reason=str(stop["reason"]).lower(),
                        )
                        await self.verify_portfolio(context=f"stop_close:{ticker}")
                    else:
                        error_name = str(result.get("error", "request_failed"))
                        if error_name == "market_closed":
                            self._market_closed_until[ticker] = time.monotonic() + 900
                            logger.info("Skipping stop-close for {} — platform reports market closed (cached 15m)", ticker)
                            continue
                        self._record_external_failure("broker.execute_sell", error_name)
                        self.watchdog.record_error("TradeExecutionError", f"{ticker}: {error_name}", "broker")
                        logger.error("Failed to close {}: {}", ticker, error_name)
                        await self.verify_portfolio(context=f"stop_close_failed:{ticker}")
                        if self._circuit_breaker_state == "open":
                            self._save_state()
                            return

                try:
                    # Batch intraday download — single yfinance call
                    intraday_data = self.data_fetcher.fetch_all_intraday_batch(
                        tickers=list(tradeable_tickers),
                    )

                    ta_input: dict[str, pd.DataFrame] = {}
                    for ticker in TICKER_MAP:
                        if ticker in intraday_data and len(intraday_data[ticker]) >= 30:
                            ta_input[ticker] = intraday_data[ticker]
                        elif ticker in self.historical_data:
                            ta_input[ticker] = self.historical_data[ticker]
                        else:
                            ta_input[ticker] = pd.DataFrame()

                    ta_signals = self._prepare_ta_signal_map_from(ta_input)
                except Exception as exc:
                    logger.error("Intraday fetch failed, using daily data: {}", exc)
                    ta_signals = self._prepare_ta_signal_map()

                if not self._allow_outbound_requests("sentiment_fetch"):
                    self._save_state()
                    return

                try:
                    sentiment_signals = self.sentiment.get_sentiment_scores()
                    self._record_external_success("sentiment.get_sentiment_scores")
                except Exception as exc:
                    self._record_external_failure("sentiment.get_sentiment_scores", exc.__class__.__name__)
                    self.watchdog.record_error("SentimentFetchError", str(exc), "sentiment")
                    self._save_state()
                    return

                garch_forecasts = self._prepare_garch_forecasts()
                corr_matrix = self.garch.get_correlation_matrix(self.historical_data)

                combined_signals = self.ensemble.combine_signals(ta_signals, sentiment_signals)
                filtered_signals = self.ensemble.apply_vol_filter(combined_signals, garch_forecasts)
                exits = self.ensemble.get_exit_decisions(self.risk_manager.open_positions, filtered_signals)
                for exit_decision in exits:
                    if not self._allow_outbound_requests("exit_close"):
                        self._save_state()
                        return

                    ticker = str(exit_decision["ticker"])
                    market_type = str(TICKER_MAP.get(ticker, {}).get("market_hours", "unknown"))
                    if not is_market_open(ticker) and market_type != "24/7":
                        logger.info("Skipping exit execution for {} - market likely closed ({})", ticker, market_type)
                        continue
                    cached_until = self._market_closed_until.get(ticker, 0)
                    if time.monotonic() < cached_until:
                        logger.info("Skipping exit-close for {} — cached market closed ({:.0f}s left)", ticker, cached_until - time.monotonic())
                        continue
                    owned = self.risk_manager.get_owned_shares(ticker)
                    if owned <= 0:
                        continue

                    try:
                        result = await self.broker.execute_sell(ticker, owned)
                    except Exception as exc:
                        self._record_external_failure("broker.execute_sell", exc.__class__.__name__)
                        self.watchdog.record_error("TradeExecutionError", f"{ticker}: {exc}", "broker")
                        self._save_state()
                        return

                    if result.get("success"):
                        self._record_external_success("broker.execute_sell")
                        sell_price = self._get_execution_price_with_fallback(ticker, execution_prices)
                        if sell_price is None:
                            sell_price = float(result.get("avg_entry", 0.0) or 0.0)
                        if sell_price <= 0:
                            logger.warning("No exit price available for {}, skipping P&L update", ticker)
                            continue
                        realized_pnl = self.risk_manager.record_sell(ticker, owned, sell_price)
                        matching_positions = [position for position in self.risk_manager.open_positions if str(position.get("ticker", "")) == ticker]
                        for position in matching_positions:
                            self.risk_manager.close_position(
                                str(position["id"]),
                                sell_price,
                                reason=str(exit_decision["reason"]),
                            )
                        await self.verify_portfolio(context=f"exit_close:{ticker}")
                        logger.info("EXIT: Sold {} x{} shares | P&L: ${:.2f}", ticker, owned, realized_pnl)
                    elif not result.get("success"):
                        error_name = str(result.get("error", "request_failed"))
                        if error_name == "market_closed":
                            self._market_closed_until[ticker] = time.monotonic() + 900
                            logger.info("Skipping exit-close for {} — platform reports market closed (cached 15m)", ticker)
                            continue
                        self._record_external_failure("broker.execute_sell", error_name)
                        self.watchdog.record_error("TradeExecutionError", f"{ticker}: {error_name}", "broker")
                        await self.verify_portfolio(context=f"exit_close_failed:{ticker}")
                        if self._circuit_breaker_state == "open":
                            self._save_state()
                            return

                decisions, entry_diagnostics = self.ensemble.generate_decisions_with_diagnostics(
                    ta_signals=ta_signals,
                    sentiment_signals=sentiment_signals,
                    garch_forecasts=garch_forecasts,
                    risk_manager=self.risk_manager,
                    corr_matrix=corr_matrix,
                    current_time=datetime.now(tz=UTC),
                )
                self._log_entry_diagnostics(entry_diagnostics, execution_prices)

                open_tickers = self._open_position_tickers()
                max_new_trades_per_cycle = int(self.ensemble.config.get("max_new_trades_per_cycle", 6))
                trades_executed_this_cycle = 0
                cumulative_spent = 0.0
                for decision in decisions:
                    if trades_executed_this_cycle >= max_new_trades_per_cycle:
                        logger.info("Reached max {} new trades per cycle", max_new_trades_per_cycle)
                        break

                    ticker = str(decision["ticker"])
                    direction = str(decision.get("direction", "long"))

                    # Platform only supports buy/sell, not short selling.
                    # Convert short signals on base assets to BUY on their inverse ETF.
                    if direction != "long":
                        inverse_ticker = _SHORT_TO_INVERSE.get(ticker)
                        if inverse_ticker and inverse_ticker in TICKER_MAP:
                            logger.info(
                                "Converting short {} → long {} (inverse ETF proxy)",
                                ticker,
                                inverse_ticker,
                            )
                            ticker = inverse_ticker
                            direction = "long"
                            # Update price for the inverse ticker
                            decision = dict(decision)
                            decision["ticker"] = ticker
                            decision["direction"] = direction
                        else:
                            logger.info("Skipping {} — short signal, no inverse ETF available", ticker)
                            continue

                    if ticker in open_tickers:
                        logger.info("Skipping {} because a position is already open", ticker)
                        continue

                    market_type = str(TICKER_MAP.get(ticker, {}).get("market_hours", "unknown"))
                    if not is_market_open(ticker) and market_type != "24/7":
                        logger.info("Skipping {} - market likely closed ({})", ticker, market_type)
                        continue

                    can_trade, reason = self.risk_manager.can_open_trade()
                    if not can_trade:
                        logger.info("Cannot open trade: {}", reason)
                        break

                    current_price = self._get_execution_price_with_fallback(ticker, execution_prices)
                    if current_price is None or current_price <= 0:
                        logger.warning("No price available for {}, skipping", ticker)
                        continue

                    num_shares = int(float(decision["size_dollars"]) / current_price)
                    if num_shares < 1:
                        logger.info("Skipping {} — position too small for 1 share at ${:.2f}", ticker, current_price)
                        continue

                    # Skip tickers recently reported as market-closed by platform
                    cached_until = self._market_closed_until.get(ticker, 0)
                    if time.monotonic() < cached_until:
                        logger.info("Skipping {} — cached market closed ({:.0f}s left)", ticker, cached_until - time.monotonic())
                        continue

                    # --- Pre-buy cash balance check ---
                    # Verify the platform actually has enough cash for this trade
                    # before attempting to execute.
                    try:
                        position_info = await self.broker.get_position_info(ticker)
                        cash_available = float(position_info.get("cash_balance", 0.0) or 0.0)
                        # Subtract what we already committed this cycle
                        cash_available = max(0.0, cash_available - cumulative_spent)
                        total_cost = num_shares * current_price
                        if cash_available < total_cost * 0.95:
                            # Not enough cash — reduce shares to fit available cash
                            affordable_shares = int(cash_available * 0.95 / current_price)
                            if affordable_shares < 1:
                                logger.warning(
                                    "Skipping {} — insufficient cash: need ${:.2f}, have ${:.2f}",
                                    ticker,
                                    total_cost,
                                    cash_available,
                                )
                                continue
                            logger.info(
                                "Reduced {} shares from {} to {} to fit cash ${:.2f}",
                                ticker,
                                num_shares,
                                affordable_shares,
                                cash_available,
                            )
                            num_shares = affordable_shares
                    except Exception as exc:
                        logger.warning("Pre-buy cash check failed for {}: {} — proceeding", ticker, exc)

                    if not self._allow_outbound_requests("trade_execution"):
                        self._save_state()
                        return

                    try:
                        result = await self.broker.execute_buy(ticker, num_shares)
                    except Exception as exc:
                        self._record_external_failure("broker.execute_buy", exc.__class__.__name__)
                        self.watchdog.record_error("TradeExecutionError", f"{ticker}: {exc}", "broker")
                        self._save_state()
                        return

                    if result.get("success"):
                        self._record_external_success("broker.execute_buy")
                        actual_price = float(result.get("avg_entry", current_price) or current_price)
                        self.risk_manager.record_buy(ticker, num_shares, actual_price)
                        position = self.risk_manager.open_position(
                            ticker=ticker,
                            direction="long",
                            size=float(num_shares * actual_price),
                            entry_price=actual_price,
                            stop_loss_pct=float(decision["stop_loss_pct"]) if decision.get("stop_loss_pct") is not None else None,
                            take_profit_pct=(
                                float(decision["take_profit_pct"]) if decision.get("take_profit_pct") is not None else None
                            ),
                        )
                        # Store signal strength so the exit logic can scale holding
                        # time and stop/profit targets dynamically.
                        position["signal_strength"] = float(decision.get("signal_strength", 0.0))
                        await self.verify_portfolio(context=f"buy:{ticker}")
                        open_tickers.add(ticker)
                        trades_executed_this_cycle += 1
                        cumulative_spent += float(num_shares * actual_price)
                        logger.success("Trade executed: buy {} x{} shares", ticker, num_shares)
                    else:
                        error_name = str(result.get("error", "request_failed"))
                        # market_closed is expected (platform hours differ from our
                        # local check) — skip the ticker without tripping the
                        # circuit breaker so the bot keeps trading other assets.
                        if error_name == "market_closed":
                            self._market_closed_until[ticker] = time.monotonic() + 900  # 15 min
                            logger.info("Skipping {} — platform reports market closed (cached 15m)", ticker)
                            continue
                        if error_name == "asset_unavailable":
                            self._market_closed_until[ticker] = time.monotonic() + 86400  # 24 h
                            logger.warning("Skipping {} — asset removed from platform (cached 24h)", ticker)
                            continue
                        self._record_external_failure("broker.execute_buy", error_name)
                        self.watchdog.record_error("TradeExecutionError", f"{ticker}: {error_name}", "broker")
                        logger.error("Buy FAILED: {} - {}", ticker, error_name)
                        await self.verify_portfolio(context=f"buy_failed:{ticker}")
                        if result.get("error") == "not_logged_in":
                            self.risk_manager.send_notification("LOGIN REQUIRED!", level="critical")
                            self._save_state()
                            return
                        if self._circuit_breaker_state == "open":
                            self._save_state()
                            return

                self._save_state()
                status = self.risk_manager.get_status()
                logger.info(
                    "Status: Capital=${:.0f} | Daily P&L=${:.0f} | Points={} | Active Days={}",
                    float(status["capital"]),
                    float(status["daily_pnl"]),
                    int(status["total_points"]),
                    int(status["active_days"]),
                )
                self.watchdog.record_success()
            except Exception as exc:
                logger.exception("Unhandled error in trading cycle: {}", exc)
                self.risk_manager.send_notification(f"Trading cycle error: {exc.__class__.__name__}", level="critical")
                should_check = self.watchdog.record_error(
                    error_type=type(exc).__name__,
                    details=str(exc),
                    component="trading_cycle",
                )
                if should_check:
                    await self.watchdog.run_health_check(getattr(self, "_last_prices", None))
                self._save_state()
            finally:
                self.refresh_reporting("trading_cycle")

    async def verify_portfolio(self, context: str = "portfolio_check") -> dict[str, Any]:
        summary: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(),
            "context": context,
            "success": True,
            "mismatch_count": 0,
            "mismatches": [],
        }
        blocking_mismatch_count = 0
        try:
            if getattr(self.broker, "is_simulated", False):
                summary["simulated"] = True
                summary["note"] = "Portfolio verification skipped for simulated broker"
                self.watchdog.record_trade_verification(summary)
                return summary

            portfolio = await self.broker.get_portfolio_summary()
            if not portfolio.get("success"):
                logger.warning("Portfolio verification failed: {}", portfolio.get("error"))
                summary["success"] = False
                summary["error"] = portfolio.get("error")
                self.watchdog.record_trade_verification(summary)
                return summary

            if portfolio.get("has_open_orders"):
                self.risk_manager.send_notification(
                    "WARNING: Platform has open orders that may not have filled",
                    level="critical",
                )
            summary["total_value"] = portfolio.get("total_value")
            summary["has_open_orders"] = bool(portfolio.get("has_open_orders"))

            logger.info(
                "Portfolio check: Total value ${} | holdings={} | open_orders={}",
                portfolio.get("total_value"),
                portfolio.get("has_holdings"),
                portfolio.get("has_open_orders"),
            )

            if (
                not portfolio.get("has_holdings")
                and not portfolio.get("has_open_orders")
                and (self.risk_manager.share_inventory or self.risk_manager.open_positions)
            ):
                logger.warning(
                    "Platform reports no holdings, but internal state contains inventory/positions. Clearing stale internal state."
                )
                summary["reconciled"] = True
                summary["reconciliation_reason"] = "platform_empty"
                summary["cleared_inventory_tickers"] = sorted(self.risk_manager.share_inventory.keys())
                summary["cleared_open_positions"] = len(self.risk_manager.open_positions)
                self.risk_manager.share_inventory.clear()
                self.risk_manager.open_positions.clear()

            open_position_tickers = {
                str(p.get("ticker", "")) for p in self.risk_manager.open_positions
            }
            tickers_to_check = set(self.risk_manager.share_inventory.keys()) | open_position_tickers
            for ticker in sorted(tickers_to_check):
                position = await self.broker.get_position_info(ticker)
                internal_shares = self.risk_manager.get_owned_shares(ticker)
                platform_shares = int(position["owned_shares"])

                if internal_shares != platform_shares:
                    logger.critical(
                        "INVENTORY MISMATCH: {} — internal={} shares, platform={} shares",
                        ticker,
                        internal_shares,
                        platform_shares,
                    )
                    self.risk_manager.send_notification(
                        f"INVENTORY MISMATCH for {ticker}: bot thinks {internal_shares}, platform shows {platform_shares}",
                        level="critical",
                    )
                    summary["mismatches"].append(
                        {
                            "ticker": ticker,
                            "internal_shares": internal_shares,
                            "platform_shares": platform_shares,
                        }
                    )
                    if platform_shares <= 0:
                        self.risk_manager.share_inventory.pop(ticker, None)
                        vanished = [
                            p for p in self.risk_manager.open_positions
                            if p.get("ticker") == ticker
                        ]
                        self.risk_manager.open_positions = [
                            p for p in self.risk_manager.open_positions
                            if p.get("ticker") != ticker
                        ]
                        for p in vanished:
                            entry_price = float(p.get("entry_price", 0.0))
                            closed = dict(p)
                            closed.update(
                                exit_price=entry_price,
                                exit_time=datetime.now(tz=UTC),
                                current_price=entry_price,
                                pnl=0.0,
                                reason="platform_disappeared",
                                status="closed",
                            )
                            self.risk_manager.trade_history.append(closed)
                        if vanished:
                            logger.warning(
                                "Auto-removed {} position(s) for {} (platform shows 0 shares, recorded P&L=$0)",
                                len(vanished),
                                ticker,
                            )
                        summary["mismatches"][-1]["auto_reconciled"] = True
                    else:
                        avg_entry = float(position.get("avg_entry", 0.0) or 0.0)
                        if ticker not in self.risk_manager.share_inventory:
                            self.risk_manager.share_inventory[ticker] = {
                                "shares": platform_shares,
                                "avg_entry": avg_entry,
                                "total_cost": platform_shares * avg_entry,
                            }
                        else:
                            self.risk_manager.share_inventory[ticker]["shares"] = platform_shares
                            self.risk_manager.share_inventory[ticker]["avg_entry"] = avg_entry
                            self.risk_manager.share_inventory[ticker]["total_cost"] = platform_shares * avg_entry
                        logger.warning(
                            "Auto-corrected inventory for {} to {} shares @ ${:.4f} (platform authoritative)",
                            ticker, platform_shares, avg_entry,
                        )
                        summary["mismatches"][-1]["auto_reconciled"] = True

                await self._human_delay(1, 2)
        except Exception as exc:
            logger.exception("Portfolio verification error: {}", exc)
            summary["success"] = False
            summary["error"] = str(exc)
            self.watchdog.record_error("PortfolioVerificationError", str(exc), "broker")

        summary["mismatch_count"] = len(summary["mismatches"])
        summary["blocking_mismatch_count"] = blocking_mismatch_count
        if blocking_mismatch_count > 0:
            summary["success"] = False
            self.watchdog.pause_bot(f"Portfolio mismatch detected during {context}")
        self.watchdog.record_trade_verification(summary)
        return summary

    def _update_historical_data(self) -> None:
        if not self._allow_outbound_requests("historical_refresh"):
            logger.warning("Historical refresh skipped because safe degraded mode is active")
            return

        updated_data: dict[str, pd.DataFrame] = {}
        for ticker in TICKER_MAP:
            try:
                fresh = self.data_fetcher.fetch_historical(ticker=ticker, period="10d", interval="1d")
                self._record_external_success("market_data.fetch_historical")
            except Exception as exc:
                self._record_external_failure("market_data.fetch_historical", exc.__class__.__name__)
                logger.error("Historical refresh failed for {}: {}", ticker, exc.__class__.__name__)
                updated_data[ticker] = self.historical_data.get(ticker, pd.DataFrame())
                if self._circuit_breaker_state == "open":
                    break
                continue

            existing = self.historical_data.get(ticker, pd.DataFrame())
            merged = pd.concat([existing, fresh]) if not existing.empty else fresh
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            updated_data[ticker] = merged

        for ticker in TICKER_MAP:
            if ticker not in updated_data:
                updated_data[ticker] = self.historical_data.get(ticker, pd.DataFrame())

        self.historical_data = updated_data
        save_historical(self.historical_data, HISTORICAL_DATA_DIR)

    async def end_of_day_routine(self) -> None:
        try:
            summary = self.risk_manager.end_of_day()
            if self._allow_outbound_requests("end_of_day_refresh"):
                self._update_historical_data()
                for ticker, frame in self.historical_data.items():
                    if not frame.empty and "Returns" in frame.columns:
                        self.garch.fit_garch(frame["Returns"], ticker)
            else:
                logger.warning("End-of-day refresh skipped because safe degraded mode is active")

            self._save_state()
            summary_message = json.dumps(self.risk_manager._serialize_value(summary), indent=2)
            logger.info("End-of-day summary:\n{}", summary_message)
            unrealized_pnl = 0.0
            if self._last_prices:
                unrealized_pnl = float(sum(self.risk_manager.get_unrealized_pnl_by_ticker(self._last_prices).values()))
            points_info = self.risk_manager.calculate_competition_points(
                float(summary.get("realized_pnl", 0.0)),
                unrealized_pnl,
            )
            logger.info(
                "COMPETITION STATUS: Points today={} | Active={} | Total points={}",
                points_info["points"],
                points_info["is_active"],
                self.risk_manager.total_points,
            )
            self.risk_manager.send_notification(
                f"Day {summary['day_number']} complete | P&L ${summary['total_day_pnl']:.2f} | Points {summary['points']}",
                level="info",
            )
        except Exception as exc:
            logger.error("End-of-day routine failed: {}", exc.__class__.__name__)
            self.risk_manager.send_notification(
                f"End-of-day routine error: {exc.__class__.__name__}",
                level="critical",
            )
            self._save_state()
        finally:
            self.refresh_reporting("end_of_day")

    async def health_check(self) -> dict[str, Any]:
        try:
            await self.verify_portfolio(context="scheduled_health_check")
            status = await self.watchdog.run_health_check(getattr(self, "_last_prices", None))
            report = self.watchdog.generate_gemini_report()
            report_path = self.project_root / "state" / "gemini_report.txt"
            report_path.write_text(report, encoding="utf-8")
            logger.info("Health check status: {}", status.get("overall", "UNKNOWN"))
            logger.info("Gemini report saved to: {}", report_path)
            logger.info("Dashboard saved to: {}", self.project_root / "state" / "dashboard.md")
            self.refresh_reporting("health_check")
            return status
        except Exception as exc:
            logger.exception("Health check failed: {}", exc)
            self.refresh_reporting("health_check_error")
            return {
                "timestamp": datetime.now().isoformat(),
                "overall": "CRITICAL",
                "warnings": [],
                "errors": [str(exc)],
                "checks": {},
            }

    async def run(self, skip_initialize: bool = False, skip_initial_health_check: bool = False) -> None:
        if not skip_initialize:
            await self.initialize()
        if not skip_initial_health_check:
            await self.health_check()
        else:
            self.refresh_reporting("run_start")
        self.scheduler = AsyncIOScheduler(timezone="UTC")
        self.scheduler.add_job(
            self.trading_cycle,
            "interval",
            minutes=1,
            id="trading_cycle",
            max_instances=1,
            coalesce=True,
            misfire_grace_time=300,
        )
        self.scheduler.add_job(
            self.end_of_day_routine,
            "cron",
            hour=21,
            minute=0,
            id="end_of_day",
            coalesce=True,
            misfire_grace_time=3600,
        )
        self.scheduler.add_job(
            self.health_check,
            "interval",
            hours=1,
            id="health_check",
            max_instances=1,
            coalesce=True,
            misfire_grace_time=600,
        )
        self.scheduler.start()
        self.refresh_reporting("scheduler_started")

        try:
            while True:
                await asyncio.sleep(60)
        except KeyboardInterrupt:
            logger.info("Bot stopped by user")
        finally:
            if self.scheduler is not None and self.scheduler.running:
                self.scheduler.shutdown(wait=False)
            await self.broker.close()
            self._save_state()
            self.refresh_reporting("run_shutdown")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UTT 2026 Trading Bot")
    parser.add_argument("--headless", action="store_true", help="Run browser headless")
    parser.add_argument("--config", default="config/optimized_params.json")
    parser.add_argument("--dry-run", action="store_true", help="Run without executing trades")
    parser.add_argument("--single-live-test", action="store_true", help="Execute one 1-share live buy of the cheapest asset, then exit")
    parser.add_argument("--single-live-test-ticker", help="Optional ticker override for the single live test")
    args = parser.parse_args()

    if args.dry_run and args.single_live_test:
        parser.error("--dry-run cannot be combined with --single-live-test")

    bot = TradingBot(config_path=args.config)
    if args.dry_run:
        logger.warning("DRY RUN MODE — no trades will be executed")
        bot.broker = MockBroker(headless=args.headless)
    else:
        bot.broker = PlaywrightBroker(headless=args.headless)
    bot._sync_watchdog_dependencies()

    if args.single_live_test:
        asyncio.run(bot.run_single_live_test(forced_ticker=args.single_live_test_ticker))
    else:
        asyncio.run(bot.run())