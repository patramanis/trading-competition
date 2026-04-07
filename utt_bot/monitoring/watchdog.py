from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from loguru import logger

from config.settings import COMPETITION_DAYS, MIN_ACTIVE_DAYS, PROJECT_ROOT, SENTIMENT_LIVE_MULTIPLIER
from monitoring.dashboard import build_dashboard_markdown
from monitoring.reporting import build_performance_payload, write_performance_reports

STATUS_FILE = PROJECT_ROOT / "state" / "bot_status.json"
ERROR_LOG = PROJECT_ROOT / "state" / "error_history.json"
DASHBOARD_FILE = PROJECT_ROOT / "state" / "dashboard.md"


class Watchdog:
    def __init__(self, risk_manager: Any, broker: Any, data_fetcher: Any, sentiment_analyzer: Any) -> None:
        self.risk_manager = risk_manager
        self.broker = broker
        self.data_fetcher = data_fetcher
        self.sentiment = sentiment_analyzer
        self.error_history: list[dict[str, Any]] = []
        self.trade_log: list[dict[str, Any]] = []
        self.consecutive_errors = 0
        self.max_consecutive_errors = 5
        self.is_paused = False
        self.pause_reason = ""
        self.last_successful_cycle: datetime | None = None
        self.last_health_check: datetime | None = None
        self.last_status: dict[str, Any] | None = None
        self._load_error_history()

    def _load_error_history(self) -> None:
        if ERROR_LOG.exists():
            try:
                loaded = json.loads(ERROR_LOG.read_text(encoding="utf-8"))
                self.error_history = loaded if isinstance(loaded, list) else []
            except Exception:
                self.error_history = []

    def _save_error_history(self) -> None:
        ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        ERROR_LOG.write_text(json.dumps(self.error_history[-100:], indent=2, default=str), encoding="utf-8")

    def record_error(self, error_type: str, details: str, component: str) -> bool:
        entry = {
            "timestamp": datetime.now().isoformat(),
            "type": error_type,
            "details": details[:500],
            "component": component,
        }
        self.error_history.append(entry)
        self.consecutive_errors += 1
        self._save_error_history()

        logger.error(
            "WATCHDOG ERROR #{}: [{}] {} - {}",
            self.consecutive_errors,
            component,
            error_type,
            details,
        )

        if self.consecutive_errors >= self.max_consecutive_errors:
            self.pause_bot(f"Too many consecutive errors ({self.consecutive_errors})")

        return self.should_run_health_check()

    def record_success(self) -> None:
        self.consecutive_errors = 0
        self.last_successful_cycle = datetime.now()

    def record_trade_verification(self, summary: dict[str, Any]) -> None:
        enriched_summary = dict(summary)
        enriched_summary.setdefault("timestamp", datetime.now().isoformat())
        self.trade_log.append(enriched_summary)
        self.trade_log = self.trade_log[-50:]

    def pause_bot(self, reason: str) -> None:
        self.is_paused = True
        self.pause_reason = reason
        if hasattr(self.risk_manager, "pause_trading"):
            self.risk_manager.pause_trading(reason)
        else:
            self.risk_manager.is_trading_enabled = False
        logger.critical("BOT PAUSED: {}", reason)
        self.risk_manager.send_notification(f"BOT PAUSED: {reason}", level="critical")

    def resume_bot(self) -> None:
        self.is_paused = False
        self.pause_reason = ""
        self.consecutive_errors = 0
        if hasattr(self.risk_manager, "resume_trading"):
            self.risk_manager.resume_trading()
        else:
            self.risk_manager.is_trading_enabled = True
        logger.info("BOT RESUMED")

    def should_run_health_check(self) -> bool:
        if self.last_health_check is None:
            return True
        if datetime.now() - self.last_health_check > timedelta(minutes=60):
            return True
        if self.consecutive_errors > 0:
            return True
        return False

    def _build_risk_snapshot(self) -> dict[str, Any]:
        if hasattr(self.risk_manager, "get_monitoring_snapshot"):
            return self.risk_manager.get_monitoring_snapshot()
        return {
            "capital": self.risk_manager.capital,
            "daily_pnl": self.risk_manager.daily_pnl,
            "total_pnl": self.risk_manager.total_pnl,
            "total_points": self.risk_manager.total_points,
            "active_days": self.risk_manager.active_days,
            "day_number": self.risk_manager.day_number,
            "open_positions": len(self.risk_manager.open_positions),
            "is_trading_enabled": self.risk_manager.is_trading_enabled,
            "share_inventory": dict(getattr(self.risk_manager, "share_inventory", {})),
        }

    async def run_health_check(self, prices: dict[str, float] | None = None) -> dict[str, Any]:
        self.last_health_check = datetime.now()
        status: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(),
            "checks": {},
            "overall": "OK",
            "warnings": [],
            "errors": [],
        }

        try:
            logged_in = await self.broker.check_login()
            status["checks"]["broker_login"] = logged_in
            if not logged_in:
                status["errors"].append("Broker not logged in")
                status["overall"] = "CRITICAL"
        except Exception as exc:
            status["checks"]["broker_login"] = False
            status["errors"].append(f"Login check failed: {exc}")
            status["overall"] = "CRITICAL"

        try:
            test_price = self.data_fetcher.fetch_live_price("SPY", allow_closed=True)
            feed_ok = test_price is not None and float(test_price) > 0
            status["checks"]["data_feed"] = feed_ok
            if not feed_ok:
                status["warnings"].append("Data feed returned no price for SPY")
        except Exception as exc:
            status["checks"]["data_feed"] = False
            status["warnings"].append(f"Data feed error: {exc}")

        try:
            probe = self.sentiment.analyze_headline("Market conditions stable and liquidity normal")
            sentiment_ok = isinstance(probe, dict) and "sentiment" in probe and "confidence" in probe
            status["checks"]["sentiment_model"] = sentiment_ok
            if hasattr(self.sentiment, "get_cache_status"):
                status["checks"]["sentiment_cache"] = self.sentiment.get_cache_status()
            if not sentiment_ok:
                status["warnings"].append("Sentiment model returned no scores")
        except Exception as exc:
            status["checks"]["sentiment_model"] = False
            status["warnings"].append(f"Sentiment model error: {exc}")

        rm_snapshot = self._build_risk_snapshot()
        status["checks"]["risk_manager"] = rm_snapshot

        capital = float(rm_snapshot.get("capital", 0.0) or 0.0)
        if capital < 5000:
            status["warnings"].append(f"Capital dangerously low: ${capital:.2f}")
        if capital < 3000:
            status["errors"].append(f"Capital critical: ${capital:.2f}")
            status["overall"] = "CRITICAL"

        day_number = int(rm_snapshot.get("day_number", 0) or 0)
        active_days = int(rm_snapshot.get("active_days", 0) or 0)
        days_remaining = max(1, COMPETITION_DAYS - day_number)
        active_days_needed = max(0, MIN_ACTIVE_DAYS - active_days)
        if active_days_needed > days_remaining:
            status["errors"].append(
                f"Cannot reach {MIN_ACTIVE_DAYS} active days: need {active_days_needed} more in {days_remaining} days"
            )

        inventory = getattr(self.risk_manager, "share_inventory", {})
        if prices and inventory:
            inventory_value = sum(
                int(inv.get("shares", 0) or 0) * float(prices.get(ticker, 0.0) or 0.0)
                for ticker, inv in inventory.items()
            )
            status["checks"]["inventory_value"] = float(inventory_value)

        cutoff = datetime.now() - timedelta(hours=1)
        recent_errors = []
        for item in self.error_history:
            try:
                if datetime.fromisoformat(str(item["timestamp"])) > cutoff:
                    recent_errors.append(item)
            except Exception:
                continue

        status["checks"]["errors_last_hour"] = len(recent_errors)
        if len(recent_errors) > 10:
            status["warnings"].append(f"High error rate: {len(recent_errors)} errors in last hour")

        if self.last_successful_cycle is not None and datetime.now() - self.last_successful_cycle > timedelta(minutes=90):
            status["warnings"].append("No successful trading cycle in the last 90 minutes")

        status["checks"]["consecutive_errors"] = self.consecutive_errors
        status["checks"]["is_paused"] = self.is_paused
        status["checks"]["trade_verifications"] = len(self.trade_log)

        should_auto_resume = (
            self.is_paused
            and not status["errors"]
            and status["checks"].get("broker_login", False)
        )
        # Always auto-resume when the underlying issue (login, errors,
        # mismatch) has been resolved, regardless of pause reason.
        if should_auto_resume:
            logger.info("Auto-resuming bot (was paused: {})", self.pause_reason)
            self.resume_bot()
            status["checks"]["is_paused"] = self.is_paused
        elif self.is_paused:
            status["overall"] = "PAUSED"
            status["errors"].append(f"Bot is paused: {self.pause_reason}")

        if status["errors"] and status["overall"] != "PAUSED":
            status["overall"] = "CRITICAL"
        elif status["warnings"] and status["overall"] == "OK":
            status["overall"] = "WARNING"

        self.last_status = status
        self._save_status(status)
        self._update_dashboard(status, prices)
        self._update_performance_reports(status, prices, context="health_check")

        logger.info(
            "HEALTH CHECK: {} | Capital=${:.0f} | Points={} | Active={}/{} | Errors={}",
            status["overall"],
            capital,
            int(rm_snapshot.get("total_points", 0) or 0),
            active_days,
            MIN_ACTIVE_DAYS,
            self.consecutive_errors,
        )

        return status

    def _save_status(self, status: dict[str, Any]) -> None:
        STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATUS_FILE.write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")

    def _update_dashboard(self, status: dict[str, Any], prices: dict[str, float] | None = None) -> None:
        markdown = build_dashboard_markdown(
            status=status,
            risk_manager=self.risk_manager,
            prices=prices,
            consecutive_errors=self.consecutive_errors,
            is_paused=self.is_paused,
            pause_reason=self.pause_reason,
            trade_verifications=self.trade_log,
        )
        DASHBOARD_FILE.parent.mkdir(parents=True, exist_ok=True)
        DASHBOARD_FILE.write_text(markdown, encoding="utf-8")

    def _build_snapshot_status(self) -> dict[str, Any]:
        base_status = dict(self.last_status or {})
        base_status.setdefault("timestamp", datetime.now().isoformat())
        base_status.setdefault("checks", {})
        base_status.setdefault("warnings", [])
        base_status.setdefault("errors", [])

        if self.is_paused:
            base_status["overall"] = "PAUSED"
            if f"Bot is paused: {self.pause_reason}" not in base_status["errors"]:
                base_status["errors"].append(f"Bot is paused: {self.pause_reason}")
        elif self.consecutive_errors > 0:
            base_status.setdefault("overall", "WARNING")
            if base_status["overall"] == "OK":
                base_status["overall"] = "WARNING"
        else:
            base_status.setdefault("overall", "RUNNING")

        base_status["checks"]["consecutive_errors"] = self.consecutive_errors
        base_status["checks"]["is_paused"] = self.is_paused
        base_status["checks"]["trade_verifications"] = len(self.trade_log)
        base_status["checks"]["risk_manager"] = self._build_risk_snapshot()
        return base_status

    def _update_performance_reports(
        self,
        status: dict[str, Any] | None,
        prices: dict[str, float] | None,
        context: str,
    ) -> None:
        payload = build_performance_payload(
            risk_manager=self.risk_manager,
            status=status,
            prices=prices,
            consecutive_errors=self.consecutive_errors,
            is_paused=self.is_paused,
            pause_reason=self.pause_reason,
            trade_verifications=self.trade_log,
            error_history=self.error_history,
            last_successful_cycle=self.last_successful_cycle,
            context=context,
        )
        write_performance_reports(payload)

    def refresh_reports(self, prices: dict[str, float] | None = None, context: str = "snapshot") -> None:
        status = self._build_snapshot_status()
        self.last_status = status
        self._save_status(status)
        self._update_dashboard(status, prices)
        self._update_performance_reports(status, prices, context=context)

    def generate_gemini_report(self) -> str:
        context = self._build_report_context()
        ai_analysis = self._query_gemini(context)
        return f"{context}\n\n--- AI ANALYSIS ---\n{ai_analysis}"

    def _build_report_context(self) -> str:
        rm = self.risk_manager
        inventory = getattr(rm, "share_inventory", {})
        cutoff = datetime.now() - timedelta(hours=2)
        recent_errors = []
        for item in self.error_history:
            try:
                if datetime.fromisoformat(str(item["timestamp"])) > cutoff:
                    recent_errors.append(item)
            except Exception:
                continue

        report = (
            f"UTT Bot Status Report - {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
            f"COMPETITION: Day {rm.day_number}/{COMPETITION_DAYS} | Active days: {rm.active_days}/{MIN_ACTIVE_DAYS} | Points: {rm.total_points}\n"
            f"CAPITAL: ${rm.capital:.2f} (started $10,000) | Today P&L: ${rm.daily_pnl:.2f} | Total P&L: ${rm.total_pnl:.2f}\n"
            f"STATUS: Trading={'enabled' if rm.is_trading_enabled else 'DISABLED'} | Paused={self.is_paused}\n"
            f"LIVE CALIBRATION: sentiment_live_multiplier={SENTIMENT_LIVE_MULTIPLIER}\n\n"
            "HOLDINGS:\n"
        )
        if inventory:
            for ticker, inv in inventory.items():
                report += f"  {ticker}: {int(inv['shares'])} shares @ ${float(inv['avg_entry']):.2f}\n"
        else:
            report += "  None\n"

        report += f"\nOPEN POSITIONS: {len(rm.open_positions)}\n"
        report += f"ERRORS LAST 2H: {len(recent_errors)}\n"
        report += f"CONSECUTIVE ERRORS: {self.consecutive_errors}\n"
        report += f"TRADE VERIFICATIONS: {len(self.trade_log)}\n"

        if rm.daily_history:
            report += "\nLAST 5 DAYS:\n"
            for day in rm.daily_history[-5:]:
                report += (
                    f"  Day {day.get('day_number')}: P&L ${float(day.get('total_day_pnl', 0.0) or 0.0):+.2f} | "
                    f"Points {int(day.get('points', 0) or 0):+d}\n"
                )

        if recent_errors:
            report += "\nRECENT ERRORS:\n"
            for error in recent_errors[-5:]:
                report += f"  [{error['component']}] {error['type']}: {str(error['details'])[:80]}\n"

        return report

    @staticmethod
    def _query_gemini(context: str) -> str:
        import os

        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            return "(Gemini API key not configured — set GEMINI_API_KEY in .env)"

        try:
            import google.generativeai as genai

            genai.configure(api_key=api_key)
            model = genai.GenerativeModel("gemini-2.0-flash")
            prompt = (
                "You are a quantitative trading advisor reviewing an automated bot's status. "
                "Analyze the following report and provide: "
                "1) Risk assessment (is capital trajectory safe?), "
                "2) Active-days pace check, "
                "3) Error pattern diagnosis, "
                "4) Specific actionable strategy adjustments. "
                "Be concise and data-driven.\n\n"
                f"{context}"
            )
            response = model.generate_content(prompt)
            return response.text or "(Empty Gemini response)"
        except Exception as exc:
            logger.error("Gemini API call failed: {}", exc)
            return f"(Gemini API error: {exc})"


async def _run_manual_health_check(config_path: str, dry_run: bool, headless: bool) -> None:
    from execution.playwright_broker import PlaywrightBroker
    from main import MockBroker, TradingBot

    bot = TradingBot(config_path=config_path)
    bot.broker = MockBroker(headless=headless) if dry_run else PlaywrightBroker(headless=headless)
    bot._sync_watchdog_dependencies()
    await bot.initialize()
    await bot.health_check()
    await bot.broker.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one manual watchdog health check")
    parser.add_argument("--config", default="config/optimized_params.json")
    parser.add_argument("--dry-run", action="store_true", help="Use the mock broker")
    parser.add_argument("--headless", action="store_true", help="Run the live broker headless")
    args = parser.parse_args()
    asyncio.run(_run_manual_health_check(args.config, args.dry_run, args.headless))


if __name__ == "__main__":
    main()