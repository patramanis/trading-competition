from __future__ import annotations

import argparse
import asyncio
from collections import deque
from datetime import UTC, datetime, timedelta
import json
import math
from pathlib import Path
import shutil
import sys
import tracemalloc
from typing import Any

import pandas as pd
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from loguru import logger

from config.settings import (
    CIRCUIT_BREAKER_COOLDOWN_SECONDS,
    CIRCUIT_BREAKER_FAILURE_THRESHOLD,
    CIRCUIT_BREAKER_WINDOW_SECONDS,
    HISTORICAL_DATA_DIR,
    INITIAL_CAPITAL,
    LOG_COMPRESSION,
    LOG_RETENTION,
    LOG_ROTATION,
    TICKER_MAP,
)
from data.fetcher import DataFetcher
from data.storage import load_all_historical, save_historical
from execution.playwright_broker import PlaywrightBroker
from risk.garch_model import GARCHRiskModel
from risk.manager import CompetitionRiskManager
from signals.ensemble import EnsembleSignalCombiner
from signals.sentiment import SentimentAnalyzer
from signals.technical import TechnicalAnalyzer


class MockBroker:
    def __init__(self, headless: bool = True) -> None:
        self.headless = headless
        self.is_connected = True

    async def start(self) -> None:
        logger.info("MockBroker started")

    async def check_login(self) -> bool:
        return True

    async def get_current_price(self, ticker: str) -> float | None:
        logger.info("MockBroker price request for {}", ticker)
        return None

    async def execute_trade(self, ticker: str, direction: str, amount: int | float) -> dict[str, Any]:
        logger.warning("MOCK EXECUTE: {} {} ${:.0f}", direction, ticker, float(amount))
        return {
            "success": True,
            "ticker": ticker,
            "direction": direction,
            "amount": float(amount),
            "timestamp": datetime.now().isoformat(),
            "mock": True,
        }

    async def close_position(self, ticker: str) -> dict[str, Any]:
        logger.warning("MOCK CLOSE: {}", ticker)
        return {
            "success": True,
            "ticker": ticker,
            "timestamp": datetime.now().isoformat(),
            "mock": True,
        }

    async def get_portfolio(self) -> dict[str, Any]:
        return {"success": True, "balance": None, "positions": []}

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

        if self.state_path.exists():
            try:
                self.risk_manager.load_state(self.state_path)
                logger.info("Loaded saved bot state from {}", self.state_path)
            except Exception as exc:
                logger.error("Failed to load saved state from {}: {}", self.state_path, exc.__class__.__name__)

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

    def _prepare_garch_forecasts(self) -> dict[str, dict[str, Any]]:
        forecasts = self.garch.get_all_forecasts(self.historical_data)
        enriched: dict[str, dict[str, Any]] = {}
        for ticker, forecast in forecasts.items():
            sizing = self.garch.calculate_position_size(ticker, self.risk_manager.capital)
            enriched[ticker] = {**forecast, **sizing}
        return enriched

    def _open_position_tickers(self) -> set[str]:
        return {str(position.get("ticker", "")) for position in self.risk_manager.open_positions}

    async def initialize(self) -> None:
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

    async def trading_cycle(self) -> None:
        if self._cycle_lock.locked():
            logger.warning("Trading cycle skipped because a previous cycle is still running")
            return

        async with self._cycle_lock:
            logger.info("--- Trading Cycle Start ---")
            try:
                if not self._allow_outbound_requests("trading_cycle"):
                    self._save_state()
                    return

                status = self.risk_manager.check_daily_limits()
                if status != "OK":
                    logger.info("Trading paused: {}", status)
                    self._save_state()
                    return

                try:
                    prices = self.data_fetcher.fetch_all_live_prices()
                    self._record_external_success("market_data.fetch_all_live_prices")
                except Exception as exc:
                    self._record_external_failure("market_data.fetch_all_live_prices", exc.__class__.__name__)
                    self._save_state()
                    return

                self._merge_live_prices_into_history(prices)

                stops_hit = self.risk_manager.check_position_stops(prices)
                for stop in stops_hit:
                    if not self._allow_outbound_requests("stop_close"):
                        self._save_state()
                        return

                    ticker = str(stop.get("ticker", ""))
                    try:
                        result = await self.broker.close_position(ticker)
                    except Exception as exc:
                        self._record_external_failure("broker.close_position", exc.__class__.__name__)
                        self._save_state()
                        return

                    if result.get("success"):
                        self._record_external_success("broker.close_position")
                        self.risk_manager.close_position(
                            str(stop["position_id"]),
                            float(stop["exit_price"]),
                            reason=str(stop["reason"]).lower(),
                        )
                    else:
                        error_name = str(result.get("error", "request_failed"))
                        self._record_external_failure("broker.close_position", error_name)
                        logger.error("Failed to close {}: {}", ticker, error_name)
                        if self._circuit_breaker_state == "open":
                            self._save_state()
                            return

                ta_signals = self._prepare_ta_signal_map()
                if not self._allow_outbound_requests("sentiment_fetch"):
                    self._save_state()
                    return

                try:
                    sentiment_signals = self.sentiment.get_sentiment_scores()
                    self._record_external_success("sentiment.get_sentiment_scores")
                except Exception as exc:
                    self._record_external_failure("sentiment.get_sentiment_scores", exc.__class__.__name__)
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
                    try:
                        result = await self.broker.close_position(ticker)
                    except Exception as exc:
                        self._record_external_failure("broker.close_position", exc.__class__.__name__)
                        self._save_state()
                        return

                    if result.get("success") and ticker in prices:
                        self._record_external_success("broker.close_position")
                        self.risk_manager.close_position(
                            str(exit_decision["position_id"]),
                            float(prices[ticker]),
                            reason=str(exit_decision["reason"]),
                        )
                    elif not result.get("success"):
                        error_name = str(result.get("error", "request_failed"))
                        self._record_external_failure("broker.close_position", error_name)
                        if self._circuit_breaker_state == "open":
                            self._save_state()
                            return

                decisions = self.ensemble.generate_decisions(
                    ta_signals=ta_signals,
                    sentiment_signals=sentiment_signals,
                    garch_forecasts=garch_forecasts,
                    risk_manager=self.risk_manager,
                    corr_matrix=corr_matrix,
                )

                open_tickers = self._open_position_tickers()
                for decision in decisions:
                    if decision["ticker"] in open_tickers:
                        logger.info("Skipping {} because a position is already open", decision["ticker"])
                        continue

                    can_trade, reason = self.risk_manager.can_open_trade()
                    if not can_trade:
                        logger.info("Cannot open trade: {}", reason)
                        break

                    if decision["ticker"] not in prices:
                        logger.warning("Skipping {} because no live price was available", decision["ticker"])
                        continue

                    if not self._allow_outbound_requests("trade_execution"):
                        self._save_state()
                        return

                    try:
                        result = await self.broker.execute_trade(
                            ticker=decision["ticker"],
                            direction=decision["direction"],
                            amount=int(round(decision["size_dollars"])),
                        )
                    except Exception as exc:
                        self._record_external_failure("broker.execute_trade", exc.__class__.__name__)
                        self._save_state()
                        return

                    if result.get("success"):
                        self._record_external_success("broker.execute_trade")
                        self.risk_manager.open_position(
                            ticker=decision["ticker"],
                            direction=decision["direction"],
                            size=float(decision["size_dollars"]),
                            entry_price=float(prices[decision["ticker"]]),
                        )
                        open_tickers.add(decision["ticker"])
                        logger.success(
                            "Trade executed: {} {} ${:.0f}",
                            decision["direction"],
                            decision["ticker"],
                            float(decision["size_dollars"]),
                        )
                    else:
                        error_name = str(result.get("error", "request_failed"))
                        self._record_external_failure("broker.execute_trade", error_name)
                        logger.error("Trade FAILED: {} - {}", decision["ticker"], error_name)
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
            except Exception as exc:
                logger.error("Unhandled error in trading cycle: {}", exc.__class__.__name__)
                self.risk_manager.send_notification(
                    f"Trading cycle error: {exc.__class__.__name__}",
                    level="critical",
                )
                self._save_state()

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

    async def health_check(self) -> None:
        try:
            feed_ok = False
            logged_in = None
            outbound_probe_attempted = False
            if self._allow_outbound_requests("health_check"):
                outbound_probe_attempted = True
                try:
                    logged_in = await self.broker.check_login()
                    self._record_external_success("broker.check_login")
                except Exception as exc:
                    self._record_external_failure("broker.check_login", exc.__class__.__name__)
                    logger.error("Health check broker test failed: {}", exc.__class__.__name__)

                sample_ticker = next(iter(TICKER_MAP))
                try:
                    feed_ok = self.data_fetcher.fetch_live_price(sample_ticker) > 0
                    self._record_external_success("market_data.fetch_live_price")
                except Exception as exc:
                    self._record_external_failure("market_data.fetch_live_price", exc.__class__.__name__)
                    logger.error("Health check price feed test failed: {}", exc.__class__.__name__)
            else:
                logger.warning("Health check running in degraded mode; outbound probes were skipped")

            screenshot_usage = shutil.disk_usage(self.project_root / "screenshots")
            current_memory, peak_memory = tracemalloc.get_traced_memory()
            logger.info(
                "Health check | logged_in={} | data_feed_ok={} | screenshots_free_gb={:.2f} | memory_mb={:.1f}/{:.1f}",
                logged_in,
                feed_ok,
                screenshot_usage.free / (1024 ** 3),
                current_memory / (1024 ** 2),
                peak_memory / (1024 ** 2),
            )

            if logged_in is False:
                self.risk_manager.send_notification("Health check: broker login required", level="critical")
            if outbound_probe_attempted and not feed_ok:
                self.risk_manager.send_notification("Health check: market data feed unavailable", level="critical")
            if screenshot_usage.free < 1_000_000_000:
                self.risk_manager.send_notification("Health check: low disk space for screenshots", level="critical")
        except Exception as exc:
            logger.error("Health check failed: {}", exc.__class__.__name__)
            self.risk_manager.send_notification(f"Health check error: {exc.__class__.__name__}", level="critical")

    async def run(self) -> None:
        await self.initialize()
        self.scheduler = AsyncIOScheduler(timezone="UTC")
        self.scheduler.add_job(self.trading_cycle, "interval", minutes=15, id="trading_cycle", max_instances=1)
        self.scheduler.add_job(self.end_of_day_routine, "cron", hour=21, minute=0, id="end_of_day")
        self.scheduler.add_job(self.health_check, "interval", hours=1, id="health_check", max_instances=1)
        self.scheduler.start()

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UTT 2026 Trading Bot")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--config", default="config/optimized_params.json")
    parser.add_argument("--dry-run", action="store_true", help="Run without executing trades")
    args = parser.parse_args()

    bot = TradingBot(config_path=args.config)
    if args.dry_run:
        logger.warning("DRY RUN MODE — no trades will be executed")
        bot.broker = MockBroker(headless=args.headless)
    else:
        bot.broker = PlaywrightBroker(headless=args.headless)

    asyncio.run(bot.run())