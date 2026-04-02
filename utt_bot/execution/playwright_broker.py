from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import random
import re
import time
from typing import Any

from loguru import logger
from playwright.async_api import BrowserContext, Page, Playwright, TimeoutError, async_playwright

from config.settings import (
    BROKER_BASE_URL,
    BROKER_MAX_ACTIONS_PER_15M,
    BROKER_MIN_ACTION_INTERVAL_SECONDS,
    MAX_LOCAL_LOG_BYTES,
    PROJECT_ROOT,
)

BUY_BUTTON = "button:has-text('Buy')"
SELL_BUTTON = "button:has-text('Sell')"
PRICE_DISPLAY = "div:has(> p:has-text('Latest Price')) p.text-base.font-semibold"
BALANCE_DISPLAY = "div:has(> p:has-text('Cash Balance')) p.text-sm.font-semibold"
LOGIN_INDICATOR = "button:has-text('Logout')"
PORTFOLIO_LINK = "a[href='/trader/portfolio']"

ORDER_MODAL = "section[role='dialog']"
AMOUNT_INPUT = "section[role='dialog'] input[type='number']"
REVIEW_ORDER_BUTTON = "section[role='dialog'] button:has-text('Review order')"
SUBMIT_ORDER_BUTTON = "section[role='dialog'] button:has-text('Submit')"


class PlaywrightBroker:
    def __init__(self, headless: bool = True, user_data_dir: str = "./browser_data") -> None:
        self.headless = headless
        self.base_url = BROKER_BASE_URL.rstrip("/")
        base_user_data_dir = Path(user_data_dir)
        if user_data_dir in {"./browser_data", "browser_data"}:
            self.user_data_dir = PROJECT_ROOT / "state" / "browser_data"
        elif base_user_data_dir.is_absolute():
            self.user_data_dir = base_user_data_dir
        else:
            self.user_data_dir = PROJECT_ROOT / base_user_data_dir
        self.user_data_dir.mkdir(parents=True, exist_ok=True)
        self.browser: BrowserContext | None = None
        self.page: Page | None = None
        self.playwright: Playwright | None = None
        self.is_connected = False
        self.last_action_time: datetime | None = None
        self.min_action_interval = BROKER_MIN_ACTION_INTERVAL_SECONDS
        self._action_window: deque[float] = deque()
        self.screenshot_dir = PROJECT_ROOT / "screenshots"
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        self.execution_log_path = PROJECT_ROOT / "state" / "execution_log.jsonl"
        self.execution_log_path.parent.mkdir(parents=True, exist_ok=True)

    def _require_base_url(self) -> str:
        if not self.base_url:
            raise RuntimeError("BOT_BROKER_BASE_URL must be configured in the local environment for live execution")
        return self.base_url

    async def start(self) -> None:
        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch_persistent_context(
            user_data_dir=str(self.user_data_dir),
            headless=self.headless,
            viewport={"width": 1920, "height": 1080},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            ),
            locale="en-US",
            timezone_id="America/New_York",
        )
        self.page = self.browser.pages[0] if self.browser.pages else await self.browser.new_page()

    async def check_login(self) -> bool:
        if self.page is None:
            raise RuntimeError("Browser not started. Call start() first.")

        base_url = self._require_base_url()
        await self._rate_limit()
        await self.page.goto(base_url, wait_until="domcontentloaded")
        await self._human_delay(1.0, 2.0)

        if await self.page.locator(LOGIN_INDICATOR).count() == 0:
            await self._take_screenshot("login_required")
            logger.warning("Broker session requires manual login")
            self.is_connected = False
            return False

        self.is_connected = True
        return True

    async def _human_delay(self, min_sec: float = 1.0, max_sec: float = 3.0) -> None:
        await asyncio.sleep(random.uniform(min_sec, max_sec))

    async def _rate_limit(self) -> None:
        now_monotonic = time.monotonic()
        while self._action_window and now_monotonic - self._action_window[0] > 900:
            self._action_window.popleft()

        if len(self._action_window) >= BROKER_MAX_ACTIONS_PER_15M:
            wait_seconds = (900 - (now_monotonic - self._action_window[0])) + random.uniform(5, 15)
            logger.warning("Broker request budget reached. Cooling down for {:.1f}s", wait_seconds)
            await asyncio.sleep(max(wait_seconds, 0.0))
            now_monotonic = time.monotonic()
            while self._action_window and now_monotonic - self._action_window[0] > 900:
                self._action_window.popleft()

        now = datetime.now()
        if self.last_action_time is not None:
            elapsed = (now - self.last_action_time).total_seconds()
            if elapsed < self.min_action_interval:
                wait_seconds = self.min_action_interval - elapsed + random.uniform(1, 5)
                await asyncio.sleep(wait_seconds)
        self.last_action_time = datetime.now()
        self._action_window.append(time.monotonic())

    @staticmethod
    def _parse_number(text: str) -> float | None:
        cleaned = re.sub(r"[^0-9.\-]", "", text)
        if cleaned in {"", ".", "-", "-."}:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None

    async def _take_screenshot(self, prefix: str) -> Path:
        if self.page is None:
            raise RuntimeError("Browser not started. Call start() first.")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        screenshot_path = self.screenshot_dir / f"{prefix}_{timestamp}.png"
        await self.page.screenshot(path=str(screenshot_path), full_page=True)
        return screenshot_path

    def _append_execution_log(self, record: dict[str, Any]) -> None:
        self._rotate_log_if_needed(self.execution_log_path)
        with self.execution_log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(self._sanitize_record(record), default=str) + "\n")

    def send_notification(self, message: str, level: str = "info") -> None:
        level_upper = level.upper()
        try:
            logger.log(level_upper, message)
        except ValueError:
            logger.info(message)

    def _is_login_redirect(self) -> bool:
        return self.page is not None and "/login" in self.page.url

    @staticmethod
    def _rotate_log_if_needed(path: Path) -> None:
        if not path.exists() or path.stat().st_size < MAX_LOCAL_LOG_BYTES:
            return

        archive_path = path.with_name(f"{path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{path.suffix}")
        path.replace(archive_path)
        archived_logs = sorted(
            path.parent.glob(f"{path.stem}_*{path.suffix}"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        for stale_path in archived_logs[5:]:
            stale_path.unlink(missing_ok=True)

    @staticmethod
    def _redact_text(text: str) -> str:
        redacted = re.sub(r"https?://\S+", "[redacted-url]", text)
        redacted = re.sub(r"[A-Za-z]:\\[^\s|]+", "[redacted-path]", redacted)
        redacted = re.sub(r"(?i)(username|password|token|secret|key)=\S+", r"\1=[redacted]", redacted)
        return redacted[:300]

    def _sanitize_record(self, value: Any) -> Any:
        if isinstance(value, dict):
            sanitized: dict[str, Any] = {}
            for key, item in value.items():
                if key == "screenshot" and isinstance(item, str):
                    sanitized[key] = Path(item).name
                else:
                    sanitized[key] = self._sanitize_record(item)
            return sanitized
        if isinstance(value, list):
            return [self._sanitize_record(item) for item in value]
        if isinstance(value, str):
            return self._redact_text(value)
        return value

    async def get_current_price(self, ticker: str) -> float | None:
        if self.page is None:
            raise RuntimeError("Browser not started. Call start() first.")

        try:
            base_url = self._require_base_url()
            await self._rate_limit()
            await self.page.goto(f"{base_url}/asset/{ticker}/live", wait_until="domcontentloaded")
            await self._human_delay(1.0, 2.0)
            if self._is_login_redirect():
                self.is_connected = False
                await self._take_screenshot(f"price_login_required_{ticker}")
                logger.warning("Redirected to login while fetching price for {}", ticker)
                return None

            await self.page.locator(PRICE_DISPLAY).wait_for(timeout=10_000)
            price_text = await self.page.locator(PRICE_DISPLAY).inner_text()
            await self._take_screenshot(f"price_{ticker}")
            return self._parse_number(price_text)
        except TimeoutError:
            await self._take_screenshot(f"price_error_{ticker}")
            logger.error("Price display not available for {}", ticker)
            return None
        except Exception as exc:
            await self._take_screenshot(f"price_error_{ticker}")
            logger.error("Failed to get current price for {}: {}", ticker, exc.__class__.__name__)
            return None

    async def execute_trade(self, ticker: str, direction: str, amount: int) -> dict[str, Any]:
        return await self._execute_trade_attempt(ticker, direction, amount, allow_retry=True)

    async def _execute_trade_attempt(
        self,
        ticker: str,
        direction: str,
        amount: int,
        allow_retry: bool,
    ) -> dict[str, Any]:
        if self.page is None:
            raise RuntimeError("Browser not started. Call start() first.")

        timestamp = datetime.now().isoformat()
        try:
            base_url = self._require_base_url()
            await self._rate_limit()
            if not await self.check_login():
                result = {"success": False, "error": "not_logged_in", "ticker": ticker, "timestamp": timestamp}
                self._append_execution_log(result)
                return result

            await self.page.goto(f"{base_url}/asset/{ticker}/live", wait_until="domcontentloaded")
            await self._human_delay(2, 4)
            await self._take_screenshot(f"pre_trade_{ticker}")

            if direction == "long":
                await self.page.locator(BUY_BUTTON).click()
            elif direction == "short":
                await self.page.locator(SELL_BUTTON).click()
            else:
                raise ValueError("Direction must be 'long' or 'short'")

            await self.page.locator(ORDER_MODAL).wait_for(state="visible", timeout=10_000)
            await self._human_delay(1, 2)

            amount_input = self.page.locator(AMOUNT_INPUT)
            await amount_input.click()
            await amount_input.fill("")
            await amount_input.type(str(int(amount)), delay=100)
            await self._human_delay(0.5, 1.0)

            await self.page.locator(REVIEW_ORDER_BUTTON).click()
            await self._human_delay(1, 2)

            submit_locator = self.page.locator(SUBMIT_ORDER_BUTTON)
            if await submit_locator.count() > 0:
                await submit_locator.first.click()

            await self._human_delay(2, 3)
            await self._take_screenshot(f"post_trade_{ticker}")

            result = {
                "success": True,
                "ticker": ticker,
                "direction": direction,
                "amount": int(amount),
                "timestamp": datetime.now().isoformat(),
            }
            self._append_execution_log(result)
            logger.info("EXECUTED: {} {} | Amount: {} shares", direction, ticker, amount)
            return result
        except TimeoutError as exc:
            await self._take_screenshot(f"timeout_{ticker}")
            if allow_retry:
                await asyncio.sleep(10)
                return await self._execute_trade_attempt(ticker, direction, amount, allow_retry=False)
            result = {"success": False, "error": exc.__class__.__name__, "ticker": ticker, "timestamp": timestamp}
            self._append_execution_log(result)
            logger.error("Trade timeout for {}: {}", ticker, exc.__class__.__name__)
            return result
        except Exception as exc:
            await self._take_screenshot(f"trade_error_{ticker}")
            if "not found" in str(exc).lower():
                await self.check_login()
            result = {"success": False, "error": exc.__class__.__name__, "ticker": ticker, "timestamp": timestamp}
            self._append_execution_log(result)
            logger.error("Trade execution failed for {}: {}", ticker, exc.__class__.__name__)
            return result

    async def close_position(self, ticker: str) -> dict[str, Any]:
        if self.page is None:
            raise RuntimeError("Browser not started. Call start() first.")

        timestamp = datetime.now().isoformat()
        try:
            base_url = self._require_base_url()
            await self._rate_limit()
            if not await self.check_login():
                return {"success": False, "error": "not_logged_in", "ticker": ticker, "timestamp": timestamp}

            await self.page.goto(f"{base_url}/trader/portfolio", wait_until="domcontentloaded")
            await self._human_delay(1.5, 2.5)
            position_container = self.page.locator(
                f"xpath=//*[contains(normalize-space(), '{ticker}')]/ancestor::*[self::tr or self::div or self::section][1]"
            ).first
            await position_container.wait_for(timeout=10_000)

            close_button = position_container.locator(
                "button:has-text('Close'), button:has-text('Sell'), button:has-text('Exit')"
            ).first
            if await close_button.count() == 0:
                raise ValueError(f"Close button not found for {ticker}")

            await close_button.click()
            await self._human_delay(1, 2)
            submit_locator = self.page.locator(SUBMIT_ORDER_BUTTON)
            if await submit_locator.count() > 0:
                await submit_locator.first.click()

            await self._human_delay(2, 3)
            screenshot = await self._take_screenshot(f"close_position_{ticker}")
            result = {
                "success": True,
                "ticker": ticker,
                "timestamp": datetime.now().isoformat(),
                "screenshot": screenshot.name,
            }
            self._append_execution_log(result)
            return result
        except Exception as exc:
            screenshot = await self._take_screenshot(f"close_error_{ticker}")
            result = {
                "success": False,
                "ticker": ticker,
                "error": exc.__class__.__name__,
                "timestamp": timestamp,
                "screenshot": screenshot.name,
            }
            self._append_execution_log(result)
            logger.error("Failed to close position for {}: {}", ticker, exc.__class__.__name__)
            return result

    async def get_portfolio(self) -> dict[str, Any]:
        if self.page is None:
            raise RuntimeError("Browser not started. Call start() first.")

        try:
            base_url = self._require_base_url()
            await self._rate_limit()
            if not await self.check_login():
                return {"success": False, "error": "not_logged_in", "balance": None, "positions": []}

            await self.page.goto(f"{base_url}/trader/portfolio", wait_until="domcontentloaded")
            await self._human_delay(1.5, 2.5)

            balance_text = await self.page.locator(BALANCE_DISPLAY).first.inner_text() if await self.page.locator(BALANCE_DISPLAY).count() > 0 else ""
            balance = self._parse_number(balance_text)

            positions: list[dict[str, Any]] = []
            page_text = await self.page.locator("body").inner_text()
            for ticker in TICKER_TICKERS:
                if ticker not in page_text:
                    continue

                container = self.page.locator(
                    f"xpath=//*[contains(normalize-space(), '{ticker}')]/ancestor::*[self::tr or self::div or self::section][1]"
                ).first
                if await container.count() == 0:
                    continue

                container_text = await container.inner_text()
                pnl_match = re.search(r"([+-]?\$?\d[\d,]*\.?\d*)", container_text)
                positions.append(
                    {
                        "ticker": ticker,
                        "direction": "short" if "short" in container_text.lower() else "long" if "long" in container_text.lower() else "unknown",
                        "size": self._parse_number(container_text),
                        "unrealized_pnl": self._parse_number(pnl_match.group(1)) if pnl_match else None,
                    }
                )

            await self._take_screenshot("portfolio")
            return {"success": True, "balance": balance, "positions": positions}
        except Exception as exc:
            screenshot = await self._take_screenshot("portfolio_error")
            logger.error("Failed to get portfolio: {}", exc.__class__.__name__)
            return {
                "success": False,
                "error": exc.__class__.__name__,
                "balance": None,
                "positions": [],
                "screenshot": screenshot.name,
            }

    async def get_daily_pnl(self) -> float | None:
        portfolio = await self.get_portfolio()
        if not portfolio.get("success"):
            return None

        positions = portfolio.get("positions", [])
        if not positions:
            return 0.0

        total_unrealized = 0.0
        for position in positions:
            pnl_value = position.get("unrealized_pnl")
            if isinstance(pnl_value, (int, float)):
                total_unrealized += float(pnl_value)

        return total_unrealized

    async def close(self) -> None:
        if self.browser is not None:
            await self.browser.close()
            self.browser = None
        if self.playwright is not None:
            await self.playwright.stop()
            self.playwright = None
        self.page = None
        self.is_connected = False


TICKER_TICKERS = (
    "BTCUSD",
    "EURUSD",
    "EWG",
    "EWJ",
    "GBPUSD",
    "GOLD",
    "OIL",
    "QQQ",
    "SILVER",
    "SPY",
    "USD",
    "USDJPY",
)


async def _main() -> None:
    broker = PlaywrightBroker(headless=False)
    try:
        await broker.start()
        logged_in = await broker.check_login()
        print(f"Logged in: {logged_in}")
        price = await broker.get_current_price("BTCUSD") if logged_in else None
        print(f"BTCUSD price: {price}")
    finally:
        await broker.close()


if __name__ == "__main__":
    asyncio.run(_main())