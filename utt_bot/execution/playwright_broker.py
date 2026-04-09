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
    ALL_TICKERS,
    BROKER_BASE_URL,
    BROKER_MAX_ACTIONS_PER_15M,
    BROKER_MIN_ACTION_INTERVAL_SECONDS,
    MAX_LOCAL_LOG_BYTES,
    PLAYWRIGHT_PASSWORD,
    PLAYWRIGHT_USERNAME,
    PROJECT_ROOT,
)

BUY_BUTTON = "div.pointer-events-auto button:has-text('Buy')"
SELL_BUTTON = "div.pointer-events-auto button:has-text('Sell')"
PRICE_DISPLAY = "div:has(> p:has-text('Latest Price')) p.text-base.font-semibold"
OWNED_SHARES = "div:has(> p:has-text('Owned Shares')) p.text-sm.font-semibold"
CASH_BALANCE_ASSET = "div:has(> p:has-text('Cash Balance')) p.text-sm.font-semibold"
AVAILABLE_SHARES = "div:has(> p:has-text('Available Shares')) p.text-sm.font-semibold"
AVERAGE_ENTRY = "div:has(> p:has-text('Average Entry')) p.text-sm.font-semibold"
LOGIN_INDICATOR = "button:has-text('Logout')"
PORTFOLIO_LINK = "a[href='/trader/portfolio']"

ORDER_MODAL = "section[role='dialog']"
ORDER_MODAL_TITLE = "section[role='dialog'] h2"
AMOUNT_INPUT = "section[role='dialog'] input[type='number']"
QTY_DECREASE = "section[role='dialog'] button[aria-label='Decrease quantity']"
QTY_INCREASE = "section[role='dialog'] button[aria-label='Increase quantity']"
REVIEW_ORDER_BUTTON = "section[role='dialog'] button:has-text('Review order')"
SEND_BUY_ORDER = "button:has-text('Send buy order')"
SEND_SELL_ORDER = "button:has-text('Send sell order')"
CONFIRM_BACK = "button:has-text('Back')"
MODAL_CLOSE = "section[role='dialog'] button[aria-label='Close order entry']"
MODAL_CASH_DISPLAY = "section[role='dialog'] div:has-text('AVAILABLE CASH BALANCE')"
PORTFOLIO_TOTAL_VALUE = "div:has(> p:has-text('Total Value')) p.text-lg.font-semibold"
PORTFOLIO_CASH = "div:has(p:has-text('CASH')) p.text-sm.font-semibold"
MARKET_CLOSED_LABEL = "text=MARKET CLOSED"


class PlaywrightBroker:
    def __init__(self, headless: bool = True, user_data_dir: str = "./browser_data") -> None:
        self.headless = headless
        self.is_simulated = False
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

    async def _ensure_page(self) -> Page:
        if self.browser is None:
            raise RuntimeError("Browser not started. Call start() first.")

        if self.page is not None and not self.page.is_closed():
            return self.page

        existing_pages = [page for page in self.browser.pages if not page.is_closed()]
        self.page = existing_pages[0] if existing_pages else await self.browser.new_page()
        return self.page

    async def check_login(self) -> bool:
        page = await self._ensure_page()

        base_url = self._require_base_url()
        logger.info("BROKER REQUEST: check_login -> {}", base_url)
        await self._rate_limit()
        await page.goto(base_url, wait_until="domcontentloaded")
        await self._human_delay(1.0, 2.0)

        if await page.locator(LOGIN_INDICATOR).count() == 0:
            # Session expired — attempt auto-login if credentials are set
            if PLAYWRIGHT_USERNAME and PLAYWRIGHT_PASSWORD:
                logger.info("Session expired, attempting auto-login...")
                if await self._perform_login(page):
                    self.is_connected = True
                    return True
            await self._take_screenshot("login_required")
            logger.warning("Broker session requires manual login")
            self.is_connected = False
            return False

        self.is_connected = True
        return True

    async def _perform_login(self, page: Page) -> bool:
        """Fill in the login form and submit credentials."""
        try:
            base_url = self._require_base_url()
            # Navigate to the login page if not already there
            if "/login" not in page.url:
                await page.goto(f"{base_url}/login", wait_until="domcontentloaded")
                await self._human_delay(1.0, 2.0)

            # Fill identifier (username/email) field
            identifier_input = page.locator("input[name='identifier'], input[placeholder*='username'], input[placeholder*='email']")
            if await identifier_input.count() == 0:
                logger.warning("Auto-login failed: cannot find identifier input field")
                await self._take_screenshot("autologin_no_identifier")
                return False

            await identifier_input.first.click()
            await self._human_delay(0.3, 0.6)
            await identifier_input.first.fill(PLAYWRIGHT_USERNAME)
            await self._human_delay(0.3, 0.6)

            # Fill password field
            password_input = page.locator("input[type='password']")
            if await password_input.count() == 0:
                logger.warning("Auto-login failed: cannot find password input field")
                await self._take_screenshot("autologin_no_password")
                return False

            await password_input.first.click()
            await self._human_delay(0.3, 0.6)
            await password_input.first.fill(PLAYWRIGHT_PASSWORD)
            await self._human_delay(0.5, 1.0)

            # Click sign-in button
            sign_in_button = page.locator("button:has-text('Sign in'), button:has-text('Login'), button[type='submit']")
            if await sign_in_button.count() == 0:
                logger.warning("Auto-login failed: cannot find sign-in button")
                await self._take_screenshot("autologin_no_button")
                return False

            await sign_in_button.first.click()
            await self._human_delay(2.0, 4.0)

            # Verify login succeeded
            if await page.locator(LOGIN_INDICATOR).count() > 0:
                logger.info("Auto-login successful")
                await self._take_screenshot("autologin_success")
                return True

            logger.warning("Auto-login failed: Logout button not found after login attempt")
            await self._take_screenshot("autologin_failed")
            return False

        except Exception as exc:
            logger.error("Auto-login error: {}", exc)
            await self._take_screenshot("autologin_error")
            return False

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

    async def _take_screenshot(self, prefix: str) -> Path | None:
        if self.page is None or self.page.is_closed():
            logger.warning("Skipping screenshot {} because the Playwright page is unavailable", prefix)
            return None

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        screenshot_path = self.screenshot_dir / f"{prefix}_{timestamp}.png"
        try:
            await self.page.screenshot(path=str(screenshot_path), full_page=True)
        except Exception as exc:
            logger.warning("Screenshot {} failed: {}", prefix, exc.__class__.__name__)
            return None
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

    async def _is_market_closed(self) -> bool:
        page = await self._ensure_page()
        return await page.locator(MARKET_CLOSED_LABEL).count() > 0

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
        page = await self._ensure_page()

        try:
            base_url = self._require_base_url()
            logger.info("BROKER REQUEST: current_price {} -> {}/asset/{}/live", ticker, base_url, ticker)
            await self._rate_limit()
            await page.goto(f"{base_url}/asset/{ticker}/live", wait_until="domcontentloaded")
            await self._human_delay(1.0, 2.0)
            if self._is_login_redirect():
                self.is_connected = False
                await self._take_screenshot(f"price_login_required_{ticker}")
                logger.warning("Redirected to login while fetching price for {}", ticker)
                return None

            await page.locator(PRICE_DISPLAY).wait_for(timeout=10_000)
            price_text = await page.locator(PRICE_DISPLAY).inner_text()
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

    async def get_position_info(self, ticker: str) -> dict[str, Any]:
        page = await self._ensure_page()

        try:
            base_url = self._require_base_url()
            current_url = page.url
            target_url = f"{base_url}/asset/{ticker}/live"
            logger.info("BROKER REQUEST: position_info {} -> {}", ticker, target_url)
            if f"/asset/{ticker}/live" not in current_url:
                await page.goto(target_url, wait_until="domcontentloaded")
                await self._human_delay(1.5, 2.5)

            result = {
                "ticker": ticker,
                "owned_shares": 0,
                "available_shares": 0,
                "avg_entry": 0.0,
                "cash_balance": 0.0,
            }

            owned_el = page.locator(OWNED_SHARES)
            if await owned_el.count() > 0:
                value = self._parse_number(await owned_el.first.inner_text())
                result["owned_shares"] = int(value) if value is not None else 0

            available_el = page.locator(AVAILABLE_SHARES)
            if await available_el.count() > 0:
                value = self._parse_number(await available_el.first.inner_text())
                result["available_shares"] = int(value) if value is not None else 0

            average_entry_el = page.locator(AVERAGE_ENTRY)
            if await average_entry_el.count() > 0:
                value = self._parse_number(await average_entry_el.first.inner_text())
                result["avg_entry"] = float(value) if value is not None else 0.0

            cash_el = page.locator(CASH_BALANCE_ASSET)
            if await cash_el.count() > 0:
                value = self._parse_number(await cash_el.first.inner_text())
                result["cash_balance"] = float(value) if value is not None else 0.0

            return result
        except Exception as exc:
            logger.exception("Failed to get position info for {}: {}", ticker, exc)
            await self._take_screenshot(f"position_error_{ticker}")
            return {
                "ticker": ticker,
                "owned_shares": 0,
                "available_shares": 0,
                "avg_entry": 0.0,
                "cash_balance": 0.0,
            }

    async def execute_buy(self, ticker: str, num_shares: int) -> dict[str, Any]:
        page = await self._ensure_page()

        timestamp = datetime.now().isoformat()
        try:
            base_url = self._require_base_url()
            logger.info("BROKER ORDER REQUEST: buy {} x{}", ticker, num_shares)
            await self._rate_limit()
            if not await self.check_login():
                result = {"success": False, "error": "not_logged_in", "ticker": ticker, "timestamp": timestamp}
                self._append_execution_log(result)
                return result

            await page.goto(f"{base_url}/asset/{ticker}/live", wait_until="domcontentloaded")
            await self._human_delay(2, 4)
            if await self._is_market_closed():
                result = {"success": False, "error": "market_closed", "ticker": ticker, "timestamp": timestamp}
                self._append_execution_log(result)
                return result

            # Check if the asset has been removed from the platform catalog
            if await page.locator("text=Asset Unavailable").count() > 0:
                logger.warning("Asset {} is unavailable on platform — removed from catalog", ticker)
                result = {"success": False, "error": "asset_unavailable", "ticker": ticker, "timestamp": timestamp}
                self._append_execution_log(result)
                return result

            position_before = await self.get_position_info(ticker)
            await self._take_screenshot(f"pre_buy_{ticker}")

            buy_btn = page.locator(BUY_BUTTON)
            await buy_btn.click()

            await page.locator(ORDER_MODAL).wait_for(state="visible", timeout=10_000)
            await self._human_delay(1, 2)

            title = await page.locator(ORDER_MODAL_TITLE).inner_text()
            if "Buy" not in title:
                raise ValueError(f"Expected Buy modal, got: {title}")

            amount_input = page.locator(AMOUNT_INPUT)
            await amount_input.click()
            await amount_input.fill("")
            await amount_input.type(str(num_shares), delay=120)
            await self._human_delay(0.5, 1.0)

            review_btn = page.locator(REVIEW_ORDER_BUTTON)
            await review_btn.click()
            await self._human_delay(1.5, 2.5)

            send_btn = page.locator(SEND_BUY_ORDER)
            await send_btn.wait_for(state="visible", timeout=10_000)
            await self._take_screenshot(f"confirm_buy_{ticker}")
            await send_btn.click()

            await self._human_delay(2, 3)
            await self._take_screenshot(f"post_buy_{ticker}")

            await self._human_delay(1, 2)
            position = await self.get_position_info(ticker)
            shares_bought_confirmed = int(position["owned_shares"]) - int(position_before["owned_shares"])
            verified = shares_bought_confirmed == num_shares

            result = {
                "success": verified,
                "action": "buy",
                "ticker": ticker,
                "shares": num_shares,
                "shares_bought_confirmed": shares_bought_confirmed,
                "owned_before": position_before["owned_shares"],
                "owned_after": position["owned_shares"],
                "verified_owned": position["owned_shares"],
                "avg_entry": position["avg_entry"],
                "cash_after": position["cash_balance"],
                "timestamp": datetime.now().isoformat(),
            }
            if not verified:
                result["error"] = "partial_fill" if shares_bought_confirmed > 0 else "unverified_fill"
            self._append_execution_log(result)
            if verified:
                logger.info(
                    "BUY EXECUTED: {} x{} shares | Verified owned: {} | Cash: ${:.2f}",
                    ticker,
                    num_shares,
                    position["owned_shares"],
                    position["cash_balance"],
                )
            else:
                logger.warning(
                    "BUY VERIFICATION FAILED: {} requested {} but confirmed {} shares",
                    ticker,
                    num_shares,
                    shares_bought_confirmed,
                )
            return result
        except Exception as exc:
            await self._take_screenshot(f"buy_error_{ticker}")
            logger.exception("Buy failed for {}: {}", ticker, exc)
            result = {"success": False, "error": str(exc), "ticker": ticker, "timestamp": timestamp}
            self._append_execution_log(result)
            return result

    async def execute_sell(self, ticker: str, num_shares: int) -> dict[str, Any]:
        page = await self._ensure_page()

        timestamp = datetime.now().isoformat()
        try:
            base_url = self._require_base_url()
            logger.info("BROKER ORDER REQUEST: sell {} x{}", ticker, num_shares)
            await self._rate_limit()
            if not await self.check_login():
                result = {"success": False, "error": "not_logged_in", "ticker": ticker, "timestamp": timestamp}
                self._append_execution_log(result)
                return result

            await page.goto(f"{base_url}/asset/{ticker}/live", wait_until="domcontentloaded")
            await self._human_delay(2, 4)
            if await self._is_market_closed():
                result = {"success": False, "error": "market_closed", "ticker": ticker, "timestamp": timestamp}
                self._append_execution_log(result)
                return result

            position_before = await self.get_position_info(ticker)
            if int(position_before["available_shares"]) < num_shares:
                logger.warning(
                    "Cannot sell {} shares of {} — only {} available",
                    num_shares,
                    ticker,
                    position_before["available_shares"],
                )
                result = {
                    "success": False,
                    "error": f"insufficient_shares: have {position_before['available_shares']}, need {num_shares}",
                    "ticker": ticker,
                    "timestamp": timestamp,
                }
                self._append_execution_log(result)
                return result

            await self._take_screenshot(f"pre_sell_{ticker}")

            sell_btn = page.locator(SELL_BUTTON)
            await sell_btn.click()

            await page.locator(ORDER_MODAL).wait_for(state="visible", timeout=10_000)
            await self._human_delay(1, 2)

            title = await page.locator(ORDER_MODAL_TITLE).inner_text()
            if "Sell" not in title:
                raise ValueError(f"Expected Sell modal, got: {title}")

            amount_input = page.locator(AMOUNT_INPUT)
            await amount_input.click()
            await amount_input.fill("")
            await amount_input.type(str(num_shares), delay=120)
            await self._human_delay(0.5, 1.0)

            review_btn = page.locator(REVIEW_ORDER_BUTTON)
            await review_btn.click()
            await self._human_delay(1.5, 2.5)

            send_btn = page.locator(SEND_SELL_ORDER)
            await send_btn.wait_for(state="visible", timeout=10_000)
            await self._take_screenshot(f"confirm_sell_{ticker}")
            await send_btn.click()

            await self._human_delay(2, 3)
            await self._take_screenshot(f"post_sell_{ticker}")

            await self._human_delay(1, 2)
            position_after = await self.get_position_info(ticker)
            shares_sold_confirmed = int(position_before["owned_shares"]) - int(position_after["owned_shares"])

            result = {
                "success": shares_sold_confirmed == num_shares,
                "action": "sell",
                "ticker": ticker,
                "shares_requested": num_shares,
                "shares_sold_confirmed": shares_sold_confirmed,
                "owned_before": position_before["owned_shares"],
                "owned_after": position_after["owned_shares"],
                "avg_entry": position_before["avg_entry"],
                "cash_after": position_after["cash_balance"],
                "timestamp": datetime.now().isoformat(),
            }
            if shares_sold_confirmed != num_shares:
                result["error"] = "partial_fill"
            self._append_execution_log(result)

            if shares_sold_confirmed != num_shares:
                logger.warning(
                    "SELL MISMATCH: requested {} but confirmed {} sold for {}",
                    num_shares,
                    shares_sold_confirmed,
                    ticker,
                )
            else:
                logger.info(
                    "SELL EXECUTED: {} x{} shares | Remaining: {} | Cash: ${:.2f}",
                    ticker,
                    num_shares,
                    position_after["owned_shares"],
                    position_after["cash_balance"],
                )
            return result
        except Exception as exc:
            await self._take_screenshot(f"sell_error_{ticker}")
            logger.exception("Sell failed for {}: {}", ticker, exc)
            result = {"success": False, "error": str(exc), "ticker": ticker, "timestamp": timestamp}
            self._append_execution_log(result)
            return result

    async def get_portfolio_summary(self) -> dict[str, Any]:
        page = await self._ensure_page()

        try:
            base_url = self._require_base_url()
            logger.info("BROKER REQUEST: portfolio_summary -> {}/trader/portfolio", base_url)
            await self._rate_limit()
            if not await self.check_login():
                return {"success": False, "error": "not_logged_in"}

            await page.goto(f"{base_url}/trader/portfolio", wait_until="domcontentloaded")
            await self._human_delay(2, 3)

            total_value = None
            total_el = page.locator(f"{PORTFOLIO_TOTAL_VALUE}, p:has-text('TOTAL VALUE') + p").first
            if await total_el.count() > 0:
                total_value = self._parse_number(await total_el.inner_text())

            has_open_orders = True
            no_orders = page.locator("p:has-text('No open orders')")
            if await no_orders.count() > 0:
                has_open_orders = False

            has_holdings = True
            no_holdings = page.locator("p:has-text('No asset holdings')")
            if await no_holdings.count() > 0:
                has_holdings = False

            await self._take_screenshot("portfolio_check")

            return {
                "success": True,
                "total_value": total_value,
                "has_holdings": has_holdings,
                "has_open_orders": has_open_orders,
                "timestamp": datetime.now().isoformat(),
            }
        except Exception as exc:
            logger.exception("Portfolio check failed: {}", exc)
            await self._take_screenshot("portfolio_error")
            return {"success": False, "error": str(exc)}

    async def verify_trade_completed(self, ticker: str, expected_shares: int, action: str) -> bool:
        try:
            await self._human_delay(2, 3)
            position = await self.get_position_info(ticker)

            if action == "buy":
                if int(position["owned_shares"]) >= expected_shares:
                    logger.info("Trade verification PASSED: {} owns {} shares", ticker, position["owned_shares"])
                    return True
                logger.warning(
                    "Trade verification FAILED: {} owns {} shares, expected >= {}",
                    ticker,
                    position["owned_shares"],
                    expected_shares,
                )
                return False

            if action == "sell":
                return True

            return False
        except Exception as exc:
            logger.exception("Trade verification failed for {}: {}", ticker, exc)
            return False

    async def get_portfolio(self) -> dict[str, Any]:
        return await self.get_portfolio_summary()

    async def get_daily_pnl(self) -> float | None:
        portfolio = await self.get_portfolio_summary()
        if not portfolio.get("success"):
            return None

        return None

    async def close(self) -> None:
        if self.browser is not None:
            await self.browser.close()
            self.browser = None
        if self.playwright is not None:
            await self.playwright.stop()
            self.playwright = None
        self.page = None
        self.is_connected = False

