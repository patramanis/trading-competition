from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, TypedDict
from uuid import uuid4

from cryptography.fernet import Fernet, InvalidToken
from loguru import logger

from config.settings import (
    ACTIVE_DAY_THRESHOLD,
    DAILY_STOP_LOSS,
    DAILY_TAKE_PROFIT,
    INITIAL_CAPITAL,
    MAX_POSITION_PCT,
    MAX_LOCAL_LOG_BYTES,
    NOTIFICATION_COOLDOWN_SECONDS,
    NOTIFICATION_MAX_PER_HOUR,
    PER_TRADE_STOP_LOSS,
    PER_TRADE_TAKE_PROFIT,
    PROJECT_ROOT,
    STATE_ENCRYPTION_KEY,
    STATE_KEY_PATH,
    TOTAL_TICKERS,
)

SCORING_TABLE: dict[int, int] = {
    -1000: -8310,
    -900: -5032,
    -800: -2872,
    -700: -1635,
    -600: -1100,
    -500: -1000,
    -400: 0,
    -300: 0,
    -200: 0,
    -100: 0,
    100: 0,
    200: 500,
    300: 889,
    400: 1177,
    500: 1390,
    600: 1548,
    700: 1665,
    800: 1752,
    900: 1816,
    1000: 1864,
    1100: 1899,
    1200: 1925,
    1300: 1945,
    1400: 1959,
    1500: 1970,
    1600: 1978,
    1700: 1983,
    1800: 1988,
    1900: 1991,
    2000: 1993,
}

SORTED_PNL_POINTS = sorted(SCORING_TABLE.items())
NOTIFICATION_LOG_PATH = PROJECT_ROOT / "logs" / "notifications.log"
DATETIME_FIELDS = {"entry_time", "exit_time", "date", "timestamp"}
STATE_FILE_VERSION = 2


@dataclass(slots=True)
class RiskDecision:
    allow_trade: bool
    reason: str
    max_notional: float
    trade_stop_loss: float
    trade_take_profit: float


class PositionRecord(TypedDict, total=False):
    id: str
    ticker: str
    direction: str
    size: float
    entry_price: float
    current_price: float
    entry_time: datetime
    exit_price: float
    exit_time: datetime
    stop_loss_price: float
    take_profit_price: float
    pnl: float
    reason: str
    status: str


class DailySummary(TypedDict):
    day_number: int
    date: datetime
    realized_pnl: float
    unrealized_pnl: float
    total_day_pnl: float
    points: int
    is_active: bool
    open_positions: int
    total_points: int


class CompetitionRiskManager:
    def __init__(
        self,
        initial_capital: float = 10_000,
        daily_stop_loss: float | None = None,
        daily_take_profit: float | None = None,
        per_trade_stop_loss: float | None = None,
        per_trade_take_profit: float | None = None,
        max_position_pct: float | None = None,
        max_open_trades: int | None = None,
        notifications_enabled: bool = True,
    ) -> None:
        self.capital = float(initial_capital)
        self.daily_pnl = 0.0
        self.total_pnl = 0.0
        self.total_points = 0
        self.active_days = 0
        self.day_number = 0
        self.open_positions: list[PositionRecord] = []
        self.trade_history: list[PositionRecord] = []
        self.daily_history: list[DailySummary] = []
        self.share_inventory: dict[str, dict[str, float | int]] = {}
        self.is_trading_enabled = True
        self.trading_disabled_reason = ""
        self._previous_day_unrealized = 0.0
        self._notification_last_sent: dict[str, datetime] = {}
        self._notification_window: deque[datetime] = deque()
        self.daily_stop_loss = float(DAILY_STOP_LOSS if daily_stop_loss is None else daily_stop_loss)
        self.daily_take_profit = float(DAILY_TAKE_PROFIT if daily_take_profit is None else daily_take_profit)
        self.per_trade_stop_loss = float(PER_TRADE_STOP_LOSS if per_trade_stop_loss is None else per_trade_stop_loss)
        self.per_trade_take_profit = float(PER_TRADE_TAKE_PROFIT if per_trade_take_profit is None else per_trade_take_profit)
        self.max_position_pct = float(MAX_POSITION_PCT if max_position_pct is None else max_position_pct)
        self.max_open_trades = max(1, int(TOTAL_TICKERS if max_open_trades is None else max_open_trades))
        self.notifications_enabled = bool(notifications_enabled)

    @staticmethod
    def _interpolate(x0: float, y0: float, x1: float, y1: float, x: float) -> float:
        if x1 == x0:
            return y0
        return y0 + ((y1 - y0) * ((x - x0) / (x1 - x0)))

    @staticmethod
    def _allocated_capital(open_positions: list[PositionRecord]) -> float:
        return float(sum(position["size"] for position in open_positions))

    @staticmethod
    def _position_pnl(position: PositionRecord, exit_price: float) -> float:
        if position["entry_price"] <= 0:
            return 0.0

        price_return = (exit_price - position["entry_price"]) / position["entry_price"]
        if position["direction"] == "short":
            price_return *= -1.0
        return float(position["size"] * price_return)

    @staticmethod
    def _serialize_value(value: Any) -> Any:
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, list):
            return [CompetitionRiskManager._serialize_value(item) for item in value]
        if isinstance(value, dict):
            return {key: CompetitionRiskManager._serialize_value(item) for key, item in value.items()}
        return value

    @staticmethod
    def _deserialize_value(value: Any, key: str | None = None) -> Any:
        if isinstance(value, list):
            return [CompetitionRiskManager._deserialize_value(item) for item in value]
        if isinstance(value, dict):
            return {inner_key: CompetitionRiskManager._deserialize_value(inner_value, inner_key) for inner_key, inner_value in value.items()}
        if isinstance(value, str) and key in DATETIME_FIELDS:
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return value
        return value

    @staticmethod
    def _sanitize_message(message: str) -> str:
        redacted = re.sub(r"https?://\S+", "[redacted-url]", message)
        redacted = re.sub(r"[A-Za-z]:\\[^\s|]+", "[redacted-path]", redacted)
        redacted = re.sub(r"(?i)(username|password|token|secret|key)=\S+", r"\1=[redacted]", redacted)
        return redacted[:300]

    @staticmethod
    def _rotate_log_file(path: Path) -> None:
        if not path.exists() or path.stat().st_size < MAX_LOCAL_LOG_BYTES:
            return

        archive_path = path.with_name(f"{path.stem}_{datetime.now(tz=timezone.utc).strftime('%Y%m%d_%H%M%S')}{path.suffix}")
        path.replace(archive_path)
        archived_logs = sorted(
            path.parent.glob(f"{path.stem}_*{path.suffix}"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        for stale_path in archived_logs[5:]:
            stale_path.unlink(missing_ok=True)

    @staticmethod
    def _set_private_permissions(path: Path) -> None:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    @staticmethod
    def _resolve_state_key() -> bytes:
        configured_key = STATE_ENCRYPTION_KEY.strip()
        if configured_key:
            return configured_key.encode("utf-8")

        STATE_KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
        if STATE_KEY_PATH.exists():
            key_bytes = STATE_KEY_PATH.read_text(encoding="utf-8").strip().encode("utf-8")
            CompetitionRiskManager._set_private_permissions(STATE_KEY_PATH)
            return key_bytes

        key_bytes = Fernet.generate_key()
        STATE_KEY_PATH.write_text(key_bytes.decode("utf-8"), encoding="utf-8")
        CompetitionRiskManager._set_private_permissions(STATE_KEY_PATH)
        return key_bytes

    @classmethod
    def _get_state_cipher(cls) -> Fernet:
        return Fernet(cls._resolve_state_key())

    def send_notification(self, message: str, level: str = "info") -> None:
        if not self.notifications_enabled:
            return

        sanitized_message = self._sanitize_message(message)
        level_upper = level.upper()
        now = datetime.now(tz=timezone.utc)
        fingerprint = hashlib.sha256(f"{level_upper}:{sanitized_message}".encode("utf-8")).hexdigest()
        last_sent = self._notification_last_sent.get(fingerprint)
        if last_sent is not None and (now - last_sent).total_seconds() < NOTIFICATION_COOLDOWN_SECONDS:
            logger.debug("Suppressed duplicate {} notification", level_upper)
            return

        while self._notification_window and (now - self._notification_window[0]).total_seconds() > 3600:
            self._notification_window.popleft()
        if len(self._notification_window) >= NOTIFICATION_MAX_PER_HOUR and level_upper not in {"ERROR", "CRITICAL"}:
            logger.warning("Notification rate limit reached; suppressed {} notification", level_upper)
            return

        try:
            logger.log(level_upper, sanitized_message)
        except ValueError:
            logger.info(sanitized_message)

        self._notification_last_sent[fingerprint] = now
        self._notification_window.append(now)
        if level_upper == "INFO":
            return

        NOTIFICATION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._rotate_log_file(NOTIFICATION_LOG_PATH)
        with NOTIFICATION_LOG_PATH.open("a", encoding="utf-8") as log_file:
            log_file.write(f"{now.isoformat()} | {level_upper} | {sanitized_message}\n")
        self._set_private_permissions(NOTIFICATION_LOG_PATH)

    def calculate_points(self, daily_pnl: float) -> int:
        pnl_value = float(daily_pnl)
        if -100 <= pnl_value <= 100:
            return 0
        if pnl_value > 2000:
            return 1993
        if pnl_value < -1000:
            x0, y0 = SORTED_PNL_POINTS[0]
            x1, y1 = SORTED_PNL_POINTS[1]
            return int(round(self._interpolate(x0, y0, x1, y1, pnl_value)))

        for pnl_level, points in SORTED_PNL_POINTS:
            if pnl_value == pnl_level:
                return int(points)

        for index in range(len(SORTED_PNL_POINTS) - 1):
            lower_pnl, lower_points = SORTED_PNL_POINTS[index]
            upper_pnl, upper_points = SORTED_PNL_POINTS[index + 1]
            if lower_pnl <= pnl_value <= upper_pnl:
                interpolated = self._interpolate(lower_pnl, lower_points, upper_pnl, upper_points, pnl_value)
                return int(round(interpolated))

        return 0

    def can_open_trade(self) -> tuple[bool, str]:
        if not self.is_trading_enabled:
            return False, self.trading_disabled_reason or "Trading disabled"
        if self.daily_pnl <= self.daily_stop_loss:
            return False, "Daily stop loss reached"
        if self.daily_pnl >= self.daily_take_profit:
            return False, "Daily take profit reached"

        remaining_allocatable = self.capital - self._allocated_capital(self.open_positions)
        if remaining_allocatable <= 0:
            return False, "No capital remaining"
        return True, "OK"

    def calculate_trade_size(self, ticker: str, garch_position_size: float) -> float:
        del ticker
        max_single_trade = self.capital * self.max_position_pct
        remaining_allocatable = self.capital - self._allocated_capital(self.open_positions)
        trade_size = min(float(garch_position_size), max_single_trade, remaining_allocatable)
        if trade_size < 10:
            return 0.0
        return float(trade_size)

    def pause_trading(self, reason: str) -> None:
        self.is_trading_enabled = False
        self.trading_disabled_reason = reason

    def resume_trading(self) -> None:
        self.is_trading_enabled = True
        self.trading_disabled_reason = ""

    def get_monitoring_snapshot(self) -> dict[str, Any]:
        return {
            "capital": self.capital,
            "daily_pnl": self.daily_pnl,
            "total_pnl": self.total_pnl,
            "total_points": self.total_points,
            "active_days": self.active_days,
            "day_number": self.day_number,
            "open_positions": len(self.open_positions),
            "is_trading_enabled": self.is_trading_enabled,
            "trading_disabled_reason": self.trading_disabled_reason,
            "share_inventory": dict(self.share_inventory),
        }

    def record_buy(self, ticker: str, shares: int, price_per_share: float) -> None:
        if ticker not in self.share_inventory:
            self.share_inventory[ticker] = {"shares": 0, "avg_entry": 0.0, "total_cost": 0.0}

        inventory = self.share_inventory[ticker]
        old_cost = float(inventory["total_cost"])
        new_cost = float(shares) * float(price_per_share)
        inventory["shares"] = int(inventory["shares"]) + int(shares)
        inventory["total_cost"] = old_cost + new_cost
        inventory["avg_entry"] = float(inventory["total_cost"]) / int(inventory["shares"]) if int(inventory["shares"]) > 0 else 0.0

        logger.info(
            "INVENTORY BUY: {} +{} shares @ ${:.4f} | Total: {} shares @ ${:.4f} avg",
            ticker,
            shares,
            price_per_share,
            int(inventory["shares"]),
            float(inventory["avg_entry"]),
        )

    def record_sell(self, ticker: str, shares: int, price_per_share: float) -> float:
        owned_shares = self.get_owned_shares(ticker)
        if owned_shares < shares:
            logger.error(
                "INVENTORY ERROR: Cannot sell {} shares of {} — only own {}",
                shares,
                ticker,
                owned_shares,
            )
            return 0.0

        inventory = self.share_inventory[ticker]
        realized_pnl = float(shares) * (float(price_per_share) - float(inventory["avg_entry"]))
        inventory["shares"] = int(inventory["shares"]) - int(shares)
        inventory["total_cost"] = int(inventory["shares"]) * float(inventory["avg_entry"])

        if int(inventory["shares"]) == 0:
            del self.share_inventory[ticker]

        logger.info(
            "INVENTORY SELL: {} -{} shares @ ${:.4f} | P&L: ${:.2f} | Remaining: {}",
            ticker,
            shares,
            price_per_share,
            realized_pnl,
            self.get_owned_shares(ticker),
        )
        return realized_pnl

    def get_owned_shares(self, ticker: str) -> int:
        return int(self.share_inventory.get(ticker, {}).get("shares", 0))

    def can_sell(self, ticker: str, shares: int = 1) -> bool:
        return self.get_owned_shares(ticker) >= shares

    def get_inventory_value(self, current_prices: dict[str, float]) -> float:
        total = 0.0
        for ticker, inventory in self.share_inventory.items():
            price = current_prices.get(ticker, float(inventory["avg_entry"]))
            total += int(inventory["shares"]) * float(price)
        return total

    def get_unrealized_pnl_by_ticker(self, current_prices: dict[str, float]) -> dict[str, float]:
        pnl: dict[str, float] = {}
        for ticker, inventory in self.share_inventory.items():
            price = current_prices.get(ticker, float(inventory["avg_entry"]))
            pnl[ticker] = int(inventory["shares"]) * (float(price) - float(inventory["avg_entry"]))
        return pnl

    def calculate_competition_points(self, realized_pnl_today: float, unrealized_pnl: float) -> dict[str, float | int | bool]:
        total_day_pnl = float(realized_pnl_today) + float(unrealized_pnl)
        points = self.calculate_points(total_day_pnl)
        is_active = abs(total_day_pnl) >= ACTIVE_DAY_THRESHOLD
        return {
            "total_day_pnl": total_day_pnl,
            "realized": float(realized_pnl_today),
            "unrealized": float(unrealized_pnl),
            "points": int(points),
            "is_active": is_active,
        }

    def open_position(
        self,
        ticker: str,
        direction: str,
        size: float,
        entry_price: float,
        stop_loss_pct: float | None = None,
        take_profit_pct: float | None = None,
        force: bool = False,
    ) -> PositionRecord:
        if not force:
            allowed, reason = self.can_open_trade()
            if not allowed:
                raise ValueError(f"Cannot open trade: {reason}")
        if direction not in {"long", "short"}:
            raise ValueError("Direction must be 'long' or 'short'")
        if size <= 0:
            raise ValueError("Position size must be positive")
        if entry_price <= 0:
            raise ValueError("Entry price must be positive")

        if stop_loss_pct is not None:
            stop_loss_price = entry_price * (1 + stop_loss_pct) if direction == "long" else entry_price * (1 - stop_loss_pct)
        else:
            stop_move = self.per_trade_stop_loss / size
            stop_loss_price = entry_price * (1 + stop_move) if direction == "long" else entry_price * (1 - stop_move)

        if take_profit_pct is not None:
            take_profit_price = (
                entry_price * (1 + take_profit_pct) if direction == "long" else entry_price * (1 - take_profit_pct)
            )
        else:
            take_profit_move = self.per_trade_take_profit / size
            take_profit_price = (
                entry_price * (1 + take_profit_move) if direction == "long" else entry_price * (1 - take_profit_move)
            )

        position: PositionRecord = {
            "id": str(uuid4()),
            "ticker": ticker,
            "direction": direction,
            "size": float(size),
            "entry_price": float(entry_price),
            "current_price": float(entry_price),
            "entry_time": datetime.now(tz=timezone.utc),
            "stop_loss_price": float(stop_loss_price),
            "take_profit_price": float(take_profit_price),
            "status": "open",
        }
        self.open_positions.append(position)
        logger.info("OPENED {} {} | Size: ${:.0f} | Entry: {:.4f}", direction, ticker, size, entry_price)
        return position

    def close_position(self, position_id: str, exit_price: float, reason: str) -> PositionRecord:
        matching_position = next((position for position in self.open_positions if position["id"] == position_id), None)
        if matching_position is None:
            raise ValueError(f"Open position not found: {position_id}")

        pnl = self._position_pnl(matching_position, float(exit_price))
        closed_position = dict(matching_position)
        closed_position["exit_price"] = float(exit_price)
        closed_position["exit_time"] = datetime.now(tz=timezone.utc)
        closed_position["current_price"] = float(exit_price)
        closed_position["pnl"] = float(pnl)
        closed_position["reason"] = reason
        closed_position["status"] = "closed"

        self.daily_pnl += pnl
        self.total_pnl += pnl
        self.capital += pnl
        self.open_positions = [position for position in self.open_positions if position["id"] != position_id]
        self.trade_history.append(closed_position)

        logger.info("CLOSED {} | P&L: ${:.2f} | Reason: {}", closed_position["ticker"], pnl, reason)
        limit_state = self.check_daily_limits()
        if limit_state != "OK":
            self.is_trading_enabled = False
            notification_message = "Daily stop hit" if limit_state == "DAILY_STOP_HIT" else "Daily target hit"
            self.send_notification(notification_message, level="critical")

        if reason in {"STOP_LOSS_HIT", "TAKE_PROFIT_HIT"}:
            self.send_notification(
                f"Position {reason.lower()} for {closed_position['ticker']} | P&L ${pnl:.2f}",
                level="critical",
            )

        return closed_position

    def check_position_stops(self, current_prices: dict[str, float]) -> list[dict[str, str | float]]:
        closures: list[dict[str, str | float]] = []

        for position in self.open_positions:
            current_price = current_prices.get(position["ticker"])
            if current_price is None:
                continue

            position["current_price"] = float(current_price)

            # --- Trailing stop: ratchet stop-loss when price moves in our favour ---
            entry_price = float(position["entry_price"])
            if position["direction"] == "long":
                # How far is current SL from entry as a fraction (negative number)
                sl_pct = (float(position["stop_loss_price"]) - entry_price) / entry_price if entry_price > 0 else -0.03
                # If price rose >2% above entry, move SL up to lock in some profit
                gain_pct = (current_price - entry_price) / entry_price if entry_price > 0 else 0.0
                if gain_pct > 0.02:
                    # Trail at 60% of the gain (keep 40% as buffer)
                    new_sl = entry_price * (1 + gain_pct * 0.6)
                    if new_sl > float(position["stop_loss_price"]):
                        position["stop_loss_price"] = float(new_sl)

                if current_price <= position["stop_loss_price"]:
                    closures.append({
                        "position_id": position["id"],
                        "ticker": position["ticker"],
                        "exit_price": current_price,
                        "reason": "STOP_LOSS_HIT",
                    })
                elif current_price >= position["take_profit_price"]:
                    closures.append({
                        "position_id": position["id"],
                        "ticker": position["ticker"],
                        "exit_price": current_price,
                        "reason": "TAKE_PROFIT_HIT",
                    })
            else:
                # Short trailing: if price fell >2% below entry, tighten SL
                loss_pct = (entry_price - current_price) / entry_price if entry_price > 0 else 0.0
                if loss_pct > 0.02:
                    new_sl = entry_price * (1 - loss_pct * 0.6)
                    if new_sl < float(position["stop_loss_price"]):
                        position["stop_loss_price"] = float(new_sl)

                if current_price >= position["stop_loss_price"]:
                    closures.append({
                        "position_id": position["id"],
                        "ticker": position["ticker"],
                        "exit_price": current_price,
                        "reason": "STOP_LOSS_HIT",
                    })
                elif current_price <= position["take_profit_price"]:
                    closures.append({
                        "position_id": position["id"],
                        "ticker": position["ticker"],
                        "exit_price": current_price,
                        "reason": "TAKE_PROFIT_HIT",
                    })

        return closures

    def check_daily_limits(self) -> str:
        if self.daily_pnl <= self.daily_stop_loss:
            return "DAILY_STOP_HIT"
        if self.daily_pnl >= self.daily_take_profit:
            return "DAILY_TARGET_HIT"
        return "OK"

    def end_of_day(self) -> DailySummary:
        unrealized_pnl = 0.0
        for position in self.open_positions:
            current_price = float(position.get("current_price", position["entry_price"]))
            unrealized_pnl += self._position_pnl(position, current_price)

        # Use daily CHANGE in unrealized (not total outstanding) for correct scoring.
        total_day_pnl = self.daily_pnl + (unrealized_pnl - self._previous_day_unrealized)
        is_active = abs(total_day_pnl) >= ACTIVE_DAY_THRESHOLD
        points = self.calculate_points(total_day_pnl)
        if is_active:
            self.active_days += 1
        self.total_points += points
        self.day_number += 1

        summary: DailySummary = {
            "day_number": self.day_number,
            "date": datetime.now(tz=timezone.utc),
            "realized_pnl": float(self.daily_pnl),
            "unrealized_pnl": float(unrealized_pnl),
            "total_day_pnl": float(total_day_pnl),
            "points": int(points),
            "is_active": is_active,
            "open_positions": len(self.open_positions),
            "total_points": int(self.total_points),
        }
        self.daily_history.append(summary)

        logger.info(
            "=== DAY {} COMPLETE | P&L: ${:.2f} | Points: {} | Active: {} | Total Points: {} ===",
            self.day_number,
            total_day_pnl,
            points,
            is_active,
            self.total_points,
        )

        self.daily_pnl = 0.0
        self.is_trading_enabled = True
        self.trading_disabled_reason = ""
        self._previous_day_unrealized = unrealized_pnl
        return summary

    def get_status(self) -> dict[str, float | int | bool]:
        return {
            "capital": self.capital,
            "daily_pnl": self.daily_pnl,
            "total_pnl": self.total_pnl,
            "total_points": self.total_points,
            "active_days": self.active_days,
            "day_number": self.day_number,
            "open_positions": len(self.open_positions),
            "is_trading_enabled": self.is_trading_enabled,
            "trading_disabled_reason": self.trading_disabled_reason,
            "remaining_to_target": self.daily_take_profit - self.daily_pnl,
            "distance_to_stop": self.daily_pnl - self.daily_stop_loss,
        }

    def get_optimal_daily_target(self) -> str:
        if self.active_days < 10 and self.day_number > 20:
            return "AGGRESSIVE — need active days"
        if self.total_points < 0:
            return "RECOVERY — minimize risk, target +$200"
        return "NORMAL — target +$300"

    def save_state(self, path: str | Path) -> None:
        state = {
            "version": STATE_FILE_VERSION,
            "capital": self.capital,
            "daily_pnl": self.daily_pnl,
            "total_pnl": self.total_pnl,
            "total_points": self.total_points,
            "active_days": self.active_days,
            "day_number": self.day_number,
            "previous_day_unrealized": self._previous_day_unrealized,
            "open_positions": self.open_positions,
            "trade_history": self.trade_history,
            "daily_history": self.daily_history,
            "share_inventory": self.share_inventory,
            "is_trading_enabled": self.is_trading_enabled,
            "trading_disabled_reason": self.trading_disabled_reason,
            "daily_stop_loss": self.daily_stop_loss,
            "daily_take_profit": self.daily_take_profit,
            "per_trade_stop_loss": self.per_trade_stop_loss,
            "per_trade_take_profit": self.per_trade_take_profit,
            "max_position_pct": self.max_position_pct,
            "max_open_trades": self.max_open_trades,
        }

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cipher = self._get_state_cipher()
        serialized_state = json.dumps(self._serialize_value(state), indent=2).encode("utf-8")
        envelope = {
            "version": STATE_FILE_VERSION,
            "encryption": "fernet",
            "payload": cipher.encrypt(serialized_state).decode("utf-8"),
        }
        output_path.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
        self._set_private_permissions(output_path)

    def load_state(self, path: str | Path) -> None:
        input_path = Path(path)
        raw_state = json.loads(input_path.read_text(encoding="utf-8"))
        if isinstance(raw_state, dict) and raw_state.get("encryption") == "fernet":
            try:
                decrypted = self._get_state_cipher().decrypt(str(raw_state["payload"]).encode("utf-8"))
            except InvalidToken as exc:
                raise ValueError("Unable to decrypt saved bot state") from exc
            state = json.loads(decrypted.decode("utf-8"))
        else:
            state = raw_state
        parsed_state = self._deserialize_value(state)

        self.capital = float(parsed_state["capital"])
        self.daily_pnl = float(parsed_state["daily_pnl"])
        self.total_pnl = float(parsed_state["total_pnl"])
        self.total_points = int(parsed_state["total_points"])
        self.active_days = int(parsed_state["active_days"])
        self.day_number = int(parsed_state["day_number"])
        self._previous_day_unrealized = float(parsed_state.get("previous_day_unrealized", 0.0))
        self.open_positions = list(parsed_state["open_positions"])
        self.trade_history = list(parsed_state["trade_history"])
        self.daily_history = list(parsed_state["daily_history"])
        self.share_inventory = dict(parsed_state.get("share_inventory", {}))
        self.is_trading_enabled = bool(parsed_state["is_trading_enabled"])
        self.trading_disabled_reason = str(parsed_state.get("trading_disabled_reason", ""))
        # Note: risk parameters (daily_stop_loss, daily_take_profit, per_trade_stop_loss,
        # per_trade_take_profit, max_position_pct, max_open_trades) are intentionally
        # NOT restored from saved state. They are always set by the config file passed
        # to the constructor so that config changes take effect on restart.


if __name__ == "__main__":
    manager = CompetitionRiskManager()

    scenarios = [
        ("GOLD", "long", 1000.0, 100.0, 120.0),
        ("SPY", "long", 1000.0, 100.0, 85.0),
        ("BTCUSD", "long", 1000.0, 100.0, 40.0),
        ("QQQ", "long", 1000.0, 100.0, 140.0),
        ("EURUSD", "long", 1000.0, 100.0, 105.0),
    ]

    for ticker, direction, size, entry_price, exit_price in scenarios:
        position = manager.open_position(ticker, direction, size, entry_price)
        manager.close_position(position["id"], exit_price, reason="SIMULATION")
        manager.end_of_day()

    print("Daily history:")
    for day in manager.daily_history:
        print(day)

    print(f"Total points: {manager.total_points}")